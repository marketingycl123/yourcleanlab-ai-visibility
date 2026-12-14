#!/usr/bin/env python3
"""
AI visibility runner (DataForSEO). Writes results.json for index.html.

SAFE BY DEFAULT: nothing is spent unless you pass --run.
  python run_tracker.py --estimate                    # cost table only, no API calls
  python run_tracker.py --run --sandbox               # free test against DataForSEO sandbox
  python run_tracker.py --run --max-budget 1.00       # real run, hard stop at $1.00
  python run_tracker.py --check-coverage              # is the Netherlands available for the market endpoints?
  python run_tracker.py --market --estimate           # add AI search demand + LLM Mentions to the cost table
  python run_tracker.py --only-market --run --max-budget 1.50
Options: --platforms ai_overview,ai_mode  --limit 3 (first N prompts)  --yes (skip confirm)
         --list-models (free, lists Perplexity model names)

Credentials: set env DATAFORSEO_LOGIN and DATAFORSEO_PASSWORD (API password). Never put them in files.
"""
import argparse, base64, json, os, sys, time, threading, datetime
import urllib.request, urllib.error, http.client
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

LIVE_BASE = "https://api.dataforseo.com/v3"
SANDBOX_BASE = "https://sandbox.dataforseo.com/v3"

# USD per call, from DataForSEO published pricing (checked Dec 2026).
# ai_overview = SERP base price + AI Overview add-on (add-on assumed = one extra base price; the pilot call verifies it).
RATES = {
    "ai_overview": {"standard": 0.0012, "priority": 0.0024, "live": 0.0040},
    "ai_mode":     {"standard": 0.0012, "priority": 0.0024, "live": 0.0040},
    "chatgpt":     {"standard": 0.0012, "priority": 0.0024, "live": 0.0040},
    "gemini":      {"standard": 0.0012, "priority": 0.0024, "live": 0.0040},
    "perplexity":  {"live": 0.0006},  # + LLM token charge (variable) -> est_llm_charge_per_call
    "claude":      {"live": 0.0006},  # LLM Responses, same pricing as Perplexity. OFF by default.
}
# Market modules (only with --market). Prices from DataForSEO pricing pages, Dec 2026.
KW_TASK, KW_ROW = 0.01, 0.0001      # AI Keyword Data: per request + per keyword
MEN_TASK, MEN_ROW = 0.10, 0.001     # LLM Mentions (all endpoints): per request + per returned row
LABELS = {"ai_overview": "Google AI Overview", "ai_mode": "Google AI Mode", "chatgpt": "ChatGPT (scraper)",
          "gemini": "Gemini (scraper)", "perplexity": "Perplexity (LLM Responses)", "claude": "Claude (LLM Responses)"}
PATHS = {
    "ai_overview": "serp/google/organic",
    "ai_mode": "serp/google/ai_mode",
    "chatgpt": "ai_optimization/chat_gpt/llm_scraper",
    "gemini": "ai_optimization/gemini/llm_scraper",
    "perplexity": "ai_optimization/perplexity/llm_responses",
    "claude": "ai_optimization/claude/llm_responses",
}
LLM_RESP = ("perplexity", "claude")


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_plan(cfg, platforms=None, limit=None):
    prompts = cfg["prompts"][:limit] if limit else cfg["prompts"]
    plan = []
    for plat, pc in cfg["platforms"].items():
        if not pc.get("enabled", True) or (platforms and plat not in platforms):
            continue
        mode = pc.get("mode", "standard")
        base = RATES[plat][mode]
        extra = pc.get("est_llm_charge_per_call", 0.0) if plat in LLM_RESP else 0.0
        for p in prompts:
            for r in range(1, pc.get("repeats", 1) + 1):
                plan.append({"platform": plat, "prompt": p, "run": r, "mode": mode,
                             "fixed": base, "variable_est": extra})
    return plan


def print_estimate(plan):
    agg = {}
    for c in plan:
        a = agg.setdefault(c["platform"], {"calls": 0, "mode": c["mode"], "fixed": c["fixed"], "var": c["variable_est"]})
        a["calls"] += 1
    print(f"\n{'Platform':30} {'Mode':9} {'Calls':>6} {'$/call':>9} {'Subtotal':>10}")
    print("-" * 70)
    total_fixed = total_est = 0.0
    for plat, a in agg.items():
        per = a["fixed"] + a["var"]
        sub = a["calls"] * per
        total_fixed += a["calls"] * a["fixed"]
        total_est += sub
        tag = f"  (fixed {a['fixed']:.4f} + ~{a['var']:.4f} LLM charge, estimated)" if a["var"] else ""
        print(f"{LABELS[plat]:30} {a['mode']:9} {a['calls']:>6} {per:>9.4f} {sub:>10.4f}{tag}")
    print("-" * 70)
    print(f"{'Fixed-price part':30} {'':9} {len(plan):>6} {'':>9} {total_fixed:>10.4f}")
    print(f"{'TOTAL (incl. estimates)':30} {'':9} {len(plan):>6} {'':>9} {total_est:>10.4f}\n")
    return total_est


# ---------------- HTTP ----------------
def api(base, login, pw, method, path, body=None):
    """HTTP call. Network drops never raise: GETs are retried, POSTs are not (a retry could be charged twice)."""
    url = f"{base}/{path}"
    data = json.dumps(body).encode() if body is not None else None
    attempts = 5 if method == "GET" else 1
    for i in range(attempts):
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", "Basic " + base64.b64encode(f"{login}:{pw}".encode()).decode())
        req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            return {"status_code": e.code, "status_message": e.read().decode()[:300], "tasks": []}
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as e:
            if i == attempts - 1:
                return {"status_code": 0, "status_message": f"network error: {type(e).__name__}", "tasks": []}
            time.sleep(3 * (i + 1))


# ---------------- checkpoint (so a crash never loses paid work or re-pays) ----------------
CACHE_FILE = "run_cache.json"
CACHE = {"_started": None, "calls": {}}
_clock = threading.Lock()


def load_cache(fresh=False):
    global CACHE
    CACHE = {"_started": datetime.datetime.now(datetime.timezone.utc).isoformat(), "calls": {}}
    if fresh or not os.path.exists(CACHE_FILE):
        return 0
    try:
        old = json.load(open(CACHE_FILE, encoding="utf-8"))
        age = datetime.datetime.now(datetime.timezone.utc) - datetime.datetime.fromisoformat(old["_started"])
        if age.total_seconds() < 24 * 3600:
            CACHE = old
            return len(old.get("calls", {}))
    except Exception:
        pass
    return 0


def cache_set(key, **kw):
    with _clock:
        CACHE["calls"].setdefault(key, {}).update(kw)
        tmp = CACHE_FILE + ".tmp"
        json.dump(CACHE, open(tmp, "w", encoding="utf-8"))
        os.replace(tmp, CACHE_FILE)


def cache_top(**kw):
    with _clock:
        CACHE.update(kw)
        tmp = CACHE_FILE + ".tmp"
        json.dump(CACHE, open(tmp, "w", encoding="utf-8"))
        os.replace(tmp, CACHE_FILE)


def payload(cfg, plat, prompt):
    pc = cfg["platforms"][plat]
    lang = cfg.get("language_code", "en")
    if plat == "ai_overview":
        return {"keyword": prompt, "location_name": pc["location_name"], "language_code": lang,
                "device": pc.get("device", "mobile"), "load_async_ai_overview": True}
    if plat == "ai_mode":
        return {"keyword": prompt, "location_name": pc["location_name"], "language_code": lang,
                "device": pc.get("device", "mobile")}
    if plat == "chatgpt":
        return {"keyword": prompt, "location_name": pc["location_name"], "language_code": lang, "force_web_search": True}
    if plat == "gemini":
        return {"keyword": prompt, "location_name": pc["location_name"], "language_code": lang}
    return {"user_prompt": prompt, "model_name": pc["model_name"], "web_search": True,
            "max_output_tokens": pc.get("max_output_tokens", 600),
            "web_search_country_iso_code": cfg.get("country_iso", "NL")}


def execute(cfg, call, base, login, pw):
    plat, mode = call["platform"], call["mode"]
    ck = f"{plat}|{call['prompt']['id']}|{call['run']}"
    body = [payload(cfg, plat, call["prompt"]["text"])]
    path = PATHS[plat]
    if mode == "live":
        suffix = "live" if plat in LLM_RESP else "live/advanced"
        resp = api(base, login, pw, "POST", f"{path}/{suffix}", body)
        task = (resp.get("tasks") or [{}])[0]
        if not task:
            task = {"status_code": resp.get("status_code", 0), "status_message": resp.get("status_message", "no task")}
        return task, float(task.get("cost") or 0)
    ent = CACHE["calls"].get(ck, {})
    tid, cost = ent.get("task_id"), float(ent.get("cost") or 0)
    resumed = bool(tid)  # posted and paid in an earlier run: do not count its cost again
    if not tid:  # not posted yet
        body[0]["priority"] = 2 if mode == "priority" else 1
        resp = api(base, login, pw, "POST", f"{path}/task_post", body)
        task = (resp.get("tasks") or [{}])[0]
        if not task:
            task = {"status_code": resp.get("status_code", 0), "status_message": resp.get("status_message", "no task")}
        cost = float(task.get("cost") or 0)  # charged when the task is set
        tid = task.get("id")
        if not tid:
            return task, cost
        cache_set(ck, task_id=tid, cost=cost)
    for _ in range(180):  # up to ~60 min
        time.sleep(20)
        got = api(base, login, pw, "GET", f"{path}/task_get/advanced/{tid}")
        t = (got.get("tasks") or [{}])[0]
        if t.get("status_code") == 20000:
            return t, (0.0 if resumed else cost)
        if t.get("status_code") not in (20100, 40601, 40602, None, 0):
            return t, (0.0 if resumed else cost)
    return {"status_code": 0, "status_message": "timeout"}, (0.0 if resumed else cost)


# ---------------- parsing ----------------
def host(u):
    h = urlparse(u).netloc.lower()
    return h[4:] if h.startswith("www.") else h


def walk(o):
    if isinstance(o, dict):
        yield o
        for v in o.values():
            yield from walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from walk(v)


def parse(cfg, plat, task):
    """Generic parser: gathers answer text and cited URLs. Check against a sandbox/real response once."""
    res = ((task.get("result") or [{}])[0]) or {}
    items = res.get("items") or []
    if plat == "ai_overview":
        items = [i for i in items if i.get("type") == "ai_overview"]
    elif plat in ("chatgpt", "gemini"):
        items = [i for i in items if "search_result" not in str(i.get("type", ""))]
    scope = items if (items or plat == "ai_overview") else [res]
    texts, sources = [], {}
    for d in walk(scope):
        for k in ("text", "markdown"):
            if isinstance(d.get(k), str) and d[k].strip():
                texts.append(d[k].strip())
        u = d.get("url")
        if isinstance(u, str) and u.startswith("http"):
            sources.setdefault(u, d.get("domain") or host(u))
    answer = " ".join(dict.fromkeys(texts))
    low = answer.lower()
    bdom = cfg["brand"]["domain"]
    cited = any(s.endswith(bdom) for s in sources.values())
    first = {}
    for name in [cfg["brand"]["name"]] + [c["name"] for c in cfg["competitors"]]:
        keys = cfg["brand"]["aliases"] if name == cfg["brand"]["name"] else [name] + next((c.get("aliases", []) for c in cfg["competitors"] if c["name"] == name), [])
        idx = [low.find(k.lower()) for k in keys if low.find(k.lower()) >= 0]
        if idx:
            first[name] = min(idx)
    for c in cfg["competitors"]:  # cited competitor counts as present
        if c["name"] not in first and any(s.endswith(c["domain"]) for s in sources.values()):
            first[c["name"]] = 10 ** 9
    brand_present = cfg["brand"]["name"] in first
    own_urls = [u for u, d in sources.items() if d.endswith(bdom)]
    ctx = ""
    for k in cfg["brand"]["aliases"]:
        i = low.find(k.lower())
        if i >= 0:
            ctx = answer[max(0, i - 160):i + 260]
            break
    comp_mentions = []
    for c in cfg["competitors"]:
        urls = [u for u, d in sources.items() if d.endswith(c["domain"])]
        _ix = [low.find(n.lower()) for n in [c["name"]] + c.get("aliases", []) if low.find(n.lower()) >= 0]
        i = min(_ix) if _ix else -1
        if i >= 0 or urls:
            comp_mentions.append({"name": c["name"], "cited": bool(urls), "urls": urls,
                                  "context": answer[max(0, i - 160):i + 260] if i >= 0 else ""})
    order = sorted(first, key=first.get)
    return {
        "mentioned": brand_present or cited,
        "cited": cited,
        "position": (order.index(cfg["brand"]["name"]) + 1) if brand_present else None,
        "brands": [b for b in order if b != cfg["brand"]["name"]],
        "sources": [{"url": u, "domain": d} for u, d in sources.items()],
        "answer_excerpt": answer[:420],
        "answer": answer[:3000],
        "own_urls": own_urls,
        "competitor_mentions": comp_mentions,
        "mention_context": ctx,
    }

# ---------------- market modules (opt-in: --market) ----------------
def flat(d, pre="", depth=0):
    """Flatten nested dicts to scalar fields so the dashboard can show any response shape."""
    out = {}
    for k, v in (d or {}).items():
        key = f"{pre}{k}"
        if isinstance(v, dict) and depth < 3:
            out.update(flat(v, key + ".", depth + 1))
        elif isinstance(v, (str, int, float, bool)) or v is None:
            out[key] = v
    return out


def market_requests(cfg, prompts):
    """Build the list of market requests with their cost estimates."""
    m = cfg.get("market", {})
    reqs = []
    kv = m.get("ai_keyword_volume", {})
    if kv.get("enabled"):
        kws = list(dict.fromkeys(([p["text"] for p in prompts] if kv.get("include_prompts", True) else []) + kv.get("extra_keywords", [])))
        reqs.append({"kind": "keyword_volume", "label": f"AI Keyword Data ({len(kws)} keywords)", "keywords": kws,
                     "est": KW_TASK + KW_ROW * len(kws)})
    lm = m.get("llm_mentions", {})
    if lm.get("enabled"):
        ncomp = len(cfg["competitors"]) + 1
        for plat in lm.get("platforms", ["chat_gpt"]):
            for kind, rows, lab in (("cross", ncomp, "brand vs competitors"), ("top_domains", lm.get("top_rows", 10), "top cited domains"),
                                    ("top_pages", lm.get("top_rows", 10), "top cited pages"), ("gap", lm.get("gap_rows", 30), "questions where competitors appear, you do not")):
                reqs.append({"kind": "mentions_" + kind, "platform": plat, "label": f"LLM Mentions {plat}: {lab}",
                             "est": MEN_TASK + MEN_ROW * rows})
    return reqs


def market_body(cfg, r):
    lm = cfg["market"]["llm_mentions"]
    loc = {"location_name": lm.get("location_name", "Netherlands"), "language_code": lm.get("language_code", "nl")}
    bd = cfg["brand"]["domain"]
    if r["kind"] == "keyword_volume":
        kv = cfg["market"]["ai_keyword_volume"]
        return "ai_optimization/ai_keyword_data/keywords_search_volume/live", [
            {"keywords": r["keywords"], "location_name": kv.get("location_name", "Netherlands"), "language_code": kv.get("language_code", "nl")}]
    plat = r["platform"]
    kws = [{"keyword": k, "match_type": "partial_match", "search_scope": ["question"]} for k in lm.get("category_keywords", [])]
    if r["kind"] == "mentions_cross":
        targets = [{"aggregation_key": cfg["brand"]["name"], "target": [{"domain": bd, "search_scope": ["sources"]}]}]
        for c in cfg["competitors"]:
            targets.append({"aggregation_key": c["name"], "target": [{"domain": c["domain"], "search_scope": ["sources"]}]})
        return "ai_optimization/llm_mentions/cross_aggregated_metrics/live", [dict(platform=plat, targets=targets[:10], **loc)]
    if r["kind"] in ("mentions_top_domains", "mentions_top_pages"):
        ep = "top_mentioned_domains" if r["kind"].endswith("domains") else "top_mentioned_pages"  # new paths; top_domains/top_pages are legacy
        return f"ai_optimization/llm_mentions/{ep}/live", [dict(platform=plat, target=kws, links_scope="sources",
                                                               items_list_limit=lm.get("top_rows", 10), **loc)]
    # gap: questions where a competitor domain is a cited source and ours is not
    tg = [{"domain": c["domain"], "search_scope": ["sources"]} for c in cfg["competitors"]]
    tg.append({"domain": bd, "search_scope": ["sources"], "search_filter": "exclude"})
    return "ai_optimization/llm_mentions/search_mentions/live", [dict(platform=plat, target=tg, order_by=["ai_search_volume,desc"],
                                                            limit=lm.get("gap_rows", 30), **loc)]


def market_parse(r, task):
    res = ((task.get("result") or [{}])[0]) or {}
    items = res.get("items") or []
    k = r["kind"]
    if k == "keyword_volume":
        return [{"keyword": i.get("keyword"), "ai_search_volume": i.get("ai_search_volume"),
                 "monthly": [m.get("search_volume") for m in (i.get("ai_monthly_searches") or [])][::-1]} for i in items]
    if k == "mentions_gap":
        out = []
        for i in items:
            srcs = [{"url": s.get("url"), "domain": s.get("domain")} for s in (i.get("sources") or []) if isinstance(s, dict)]
            ans = i.get("answer") or ""
            out.append({"question": i.get("question"), "ai_search_volume": i.get("ai_search_volume"),
                        "answer": ans[:500] if isinstance(ans, str) else "", "sources": srcs[:8]})
        return out
    return [flat(i) for i in items]


def run_market(cfg, prompts, base, login, pw, spent, lock, max_budget):
    out = {"keyword_volume": [], "mentions": {}, "log": []}
    for r in market_requests(cfg, prompts):
        with lock:
            if spent["v"] >= max_budget:
                print("  budget reached, skipping", r["label"]); continue
        path, body = market_body(cfg, r)
        resp = api(base, login, pw, "POST", path, body)
        task = (resp.get("tasks") or [{}])[0]
        cost = float(task.get("cost") or 0)
        with lock:
            spent["v"] += cost
        print(f"  market {r['label']}: actual ${cost:.4f} vs expected ${r['est']:.4f} (status {task.get('status_code')})")
        out["log"].append({"label": r["label"], "cost_usd": round(cost, 5), "status": task.get("status_code")})
        if task.get("status_code") != 20000:
            print("    !", task.get("status_message")); continue
        rows = market_parse(r, task)
        if r["kind"] == "keyword_volume":
            out["keyword_volume"] = rows
        else:
            out["mentions"].setdefault(r["platform"], {})[r["kind"].replace("mentions_", "")] = rows
    return out


def check_coverage(cfg, login, pw):
    """Free utility lookups: is the Netherlands / your language available for each market endpoint?"""
    for name, path, want in (("AI Keyword Data", "ai_optimization/ai_keyword_data/locations_and_languages", cfg["market"]["ai_keyword_volume"]),
                             ("LLM Mentions", "ai_optimization/llm_mentions/locations_and_languages", cfg["market"]["llm_mentions"])):
        r = api(LIVE_BASE, login, pw, "GET", path)
        t = (r.get("tasks") or [{}])[0]
        res = t.get("result") or []
        loc = want.get("location_name", "Netherlands")
        text = json.dumps(res)
        print(f"{name}: location '{loc}' {'FOUND' if loc in text else 'NOT FOUND'} in {len(res)} entries (cost field: {t.get('cost')})")
        hits = [x for x in walk(res) if x.get("location_name") == loc or (isinstance(x.get("location_name"), str) and "Netherlands" in x["location_name"])]
        if hits:
            print("   ", json.dumps(hits[0])[:400])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--sandbox", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--max-budget", type=float, default=1.0)
    ap.add_argument("--platforms")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--model-platform", default="perplexity", choices=["perplexity", "claude"])
    ap.add_argument("--fresh", action="store_true", help="ignore any saved progress from an earlier run")
    ap.add_argument("--market", action="store_true", help="also run market modules (AI search demand + LLM Mentions)")
    ap.add_argument("--only-market", action="store_true", help="run only the market modules, skip the prompt calls")
    ap.add_argument("--check-coverage", action="store_true", help="check Netherlands coverage for the market endpoints, then exit")
    a = ap.parse_args()

    cfg = load_config(a.config)
    plats = a.platforms.split(",") if a.platforms else None
    plan = [] if a.only_market else build_plan(cfg, plats, a.limit)
    a.market = a.market or a.only_market
    login, pw = os.getenv("DATAFORSEO_LOGIN"), os.getenv("DATAFORSEO_PASSWORD")
    base = SANDBOX_BASE if a.sandbox else LIVE_BASE

    if a.list_models:
        if not (login and pw):
            sys.exit("Set DATAFORSEO_LOGIN / DATAFORSEO_PASSWORD first.")
        r = api(LIVE_BASE, login, pw, "GET", f"ai_optimization/{a.model_platform}/llm_responses/models")
        print(json.dumps(r.get("tasks", [{}])[0].get("result"), indent=1)[:3000])
        return

    if a.check_coverage:
        if not (login and pw):
            sys.exit("Set DATAFORSEO_LOGIN / DATAFORSEO_PASSWORD first.")
        return check_coverage(cfg, login, pw)

    est = print_estimate(plan) if plan else 0.0
    mreqs = market_requests(cfg, cfg["prompts"]) if a.market else []
    if mreqs:
        print(f"{'Market module':62} {'Est. $':>8}\n" + "-" * 71)
        for r in mreqs:
            print(f"{r['label']:62} {r['est']:>8.4f}")
        msum = sum(r["est"] for r in mreqs)
        print("-" * 71 + f"\n{'Market total (rows are estimates, max)':62} {msum:>8.4f}")
        est += msum
        print(f"\nGRAND TOTAL: ${est:.4f}\n")
    elif not a.market and cfg.get("market"):
        print("(Market modules are off. Add --market to include AI search demand + LLM Mentions.)\n")
    if not a.run:
        print("Estimate only. No API calls were made. Add --run to execute (use --sandbox first, it is free).")
        return
    if not (login and pw):
        sys.exit("Set DATAFORSEO_LOGIN / DATAFORSEO_PASSWORD first.")
    if est > a.max_budget:
        sys.exit(f"Estimated ${est:.4f} exceeds --max-budget ${a.max_budget:.2f}. Raise the cap or reduce the plan.")
    if not a.yes and input(f"Spend up to ~${est:.4f} ({'SANDBOX, free' if a.sandbox else 'REAL'}). Type 'yes' to continue: ").strip() != "yes":
        sys.exit("Cancelled.")

    resumed = load_cache(a.fresh)
    if resumed:
        print(f"Resuming: found {resumed} calls from an earlier run in the last 24h (already-paid work is reused, not charged again).")
    spent = {"v": 0.0}
    lock = threading.Lock()
    results, seen_plat = [], set()

    def job(c):
        ck = f"{c['platform']}|{c['prompt']['id']}|{c['run']}"
        done = CACHE["calls"].get(ck, {}).get("row")
        if done:
            return done
        try:
            with lock:
                if spent["v"] >= a.max_budget:
                    return None
            task, cost = execute(cfg, c, base, login, pw)
            with lock:
                spent["v"] += cost
                first = c["platform"] not in seen_plat
                seen_plat.add(c["platform"])
            if first:
                exp = c["fixed"] + c["variable_est"]
                print(f"  pilot {LABELS[c['platform']]}: actual ${cost:.4f} vs expected ${exp:.4f}")
            if task.get("status_code") != 20000:
                print(f"  ! {c['platform']} '{c['prompt']['text']}': {task.get('status_code')} {task.get('status_message')}")
                return None
            row = parse(cfg, c["platform"], task)
            row.update({"prompt_id": c["prompt"]["id"], "platform": c["platform"], "run": c["run"],
                        "cost_usd": round(float(CACHE["calls"].get(ck, {}).get("cost") or cost), 6)})
            cache_set(ck, row=row)
            return row
        except Exception as e:  # one bad call must never kill the run
            print(f"  ! {c['platform']} '{c['prompt']['text']}': {type(e).__name__}: {e}")
            return None

    with ThreadPoolExecutor(max_workers=20) as ex:
        for row in ex.map(job, plan):
            if row:
                results.append(row)
    market = None
    if mreqs:
        if CACHE.get("_market"):
            market = CACHE["_market"]
            print("Market data reused from the earlier run (not charged again).")
        else:
            market = run_market(cfg, cfg["prompts"], base, login, pw, spent, lock, a.max_budget)
            cache_top(_market=market)

    out = {
        "meta": {"brand": cfg["brand"]["name"], "domain": cfg["brand"]["domain"], "run_at": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
                 "location": "Amsterdam, Netherlands", "sample": bool(a.sandbox),
                 "competitors": cfg["competitors"], "estimated_cost_usd": round(est, 4),
                 "total_cost_usd": round(spent["v"], 4), "calls": len(plan)},
        "prompts": cfg["prompts"], "results": results,
    }
    if market:
        out["market"] = market
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"\nDone. {len(results)}/{len(plan)} calls parsed. Cost this session ${spent['v']:.4f}. Wrote {a.out}")
    if len(results) == len(plan):
        try:
            os.remove(CACHE_FILE)
        except OSError:
            pass
    else:
        print(f"{len(plan) - len(results)} calls did not finish. Run the SAME command again: finished work is reused and you are not charged twice.")


if __name__ == "__main__":
    main()

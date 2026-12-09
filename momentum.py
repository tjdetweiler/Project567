"""Momentum watch. Finds US stocks whose volume and price are starting to run, while they are running.

It does not need short interest. It looks at relative volume, float turnover, size of the move and float size, scores each
stock 0-100, and remembers when each stock was first flagged today and at what price. Later it checks what happened after
each flag, so the page can show which kinds of early signals continued and which faded.

python momentum.py gate       decides whether to run (US pre-market, regular and after-hours; standard library only)
python momentum.py            scans now, writes momentum.json to the private repo, sends alerts
python momentum.py outcomes   fills in what happened after earlier flags and updates the statistics

Everything is written to the private repo folder (DATA_DIR, default "data"). The weights below are my starting guesses, so
the statistics are the real test, not the score."""
import datetime as dt, json, math, os, sys
from zoneinfo import ZoneInfo

DATA = os.environ.get("DATA_DIR", "data")
ET = ZoneInfo("America/New_York")
M_MIN_PRICE, M_MAX_PRICE = 0.05, 10.0   # a little wider than the squeeze screener, since a stock can run before it is flagged
MIN_RVOL = 3.0                          # relative volume (today's volume against its 10-day normal) needed to be flagged
MIN_DOLLAR = 100_000                    # dollars traded so far today (50,000 in pre-market and after-hours)
ALERT_SCORE = 55                        # push alert when a stock first reaches this score today
KEEP_EVENTS = 3000
CONT_PCT = 20.0                         # "continued": the stock traded 20% above the price where it was first flagged (rest of day or next day)
FADE_PCT = -10.0                        # "faded": next day close is 10% or more below the flag price
TOP = 40


def load(path, default):
    try:
        return json.load(open(path))
    except Exception:
        return default


def save(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    json.dump(obj, open(path, "w"), separators=(",", ":"))


def session(now=None):
    n = (now or dt.datetime.now(dt.timezone.utc)).astimezone(ET)
    if n.weekday() >= 5:
        return "closed"
    t = n.time()
    if dt.time(4, 0) <= t < dt.time(9, 30):
        return "pre"
    if dt.time(9, 30) <= t < dt.time(16, 0):
        return "regular"
    if dt.time(16, 0) <= t < dt.time(20, 0):
        return "post"
    return "closed"


def gate():
    forced = os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch" and os.environ.get("RUN_SOURCE") != "external"
    run = session() != "closed" or forced
    line = f"run={'true' if run else 'false'}"
    if os.environ.get("GITHUB_OUTPUT"):
        open(os.environ["GITHUB_OUTPUT"], "a").write(line + "\n")
    print(line, "| session:", session(), "| manual run:", forced)


# ---------- scoring ----------
def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def stage_of(chg, rvol):
    """Where the move is. Building = volume is waking up but the price has barely moved (the earliest sign)."""
    if chg >= 150:
        return "Extended"
    if chg >= 40:
        return "Running"
    if chg >= 5:
        return "Early"
    if chg >= -2 and rvol >= 5:
        return "Building"
    return None


def score_row(chg, rvol, turn, flt, dollar):
    """Returns (score 0-100, stage) or (None, None). turn = volume as % of float."""
    st = stage_of(chg, rvol)
    if st is None:
        return None, None
    s = clamp(math.log10(max(rvol, 2) / 2) / math.log10(50)) * 35                 # relative volume: 2x gives 0, 100x gives 35
    s += clamp(math.log10(max(turn or 0, 5) / 5) / math.log10(200)) * 25          # float turnover: 5% gives 0, 1000% gives 25
    s += 15 if flt and flt <= 5e6 else 10 if flt and flt <= 20e6 else 5 if flt and flt <= 50e6 else 0   # small float moves faster
    s += {"Early": 20, "Building": 10, "Running": 12, "Extended": 0}[st]
    if st == "Running" and chg >= 100:
        s -= 6
    s += 5 if dollar >= 1_000_000 else 3 if dollar >= 300_000 else 0
    if st == "Extended":
        s = min(s, 50)                                                           # already up 150%+: chasing it is the riskiest case, so it never ranks at the top
    return round(clamp(s, 0, 100)), st


# ---------- data ----------
def fetch_universe(sess):
    import requests
    cols = ["name", "close", "change", "volume", "relative_volume_10d_calc", "average_volume_10d_calc", "float_shares_outstanding",
            "market_cap_basic", "premarket_change", "premarket_volume", "postmarket_change", "postmarket_volume"]
    body = {"markets": ["america"], "symbols": {"query": {"types": []}, "tickers": []}, "options": {"lang": "en"}, "columns": cols,
            "filter": [{"left": "close", "operation": "in_range", "right": [M_MIN_PRICE, M_MAX_PRICE]},
                       {"left": "exchange", "operation": "in_range", "right": ["NASDAQ", "NYSE", "AMEX"]}],
            "sort": {"sortBy": "relative_volume_10d_calc", "sortOrder": "desc"}, "range": [0, 400]}
    r = requests.post("https://scanner.tradingview.com/america/scan", json=body, timeout=60,
                      headers={"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"})
    r.raise_for_status()
    rows = []
    for x in r.json().get("data", []):
        d = dict(zip(cols, x["d"]))
        t = str(d["name"])
        if not t.isalpha() or d["close"] is None:
            continue
        chg, vol = d.get("change"), d.get("volume")
        if sess == "pre" and d.get("premarket_change") is not None:
            chg, vol = d["premarket_change"], d.get("premarket_volume") or vol
        elif sess == "post" and d.get("postmarket_change") is not None:
            chg, vol = d["postmarket_change"], d.get("postmarket_volume") or vol
        avg = d.get("average_volume_10d_calc")
        rvol = d.get("relative_volume_10d_calc")
        if sess in ("pre", "post") and avg:       # the scanner's relative volume is for the regular session, so work it out from this session's volume
            rvol = (vol or 0) / avg
        rows.append({"t": t, "p": float(d["close"]), "chg": float(chg or 0), "vol": float(vol or 0), "rvol": float(rvol or 0),
                     "flt": d.get("float_shares_outstanding"), "mc": d.get("market_cap_basic"), "avg": avg})
    return rows


def evaluate(rows, sess):
    out = []
    need = MIN_DOLLAR / 2 if sess in ("pre", "post") else MIN_DOLLAR
    for r in rows:
        dollar = r["vol"] * r["p"]
        if r["rvol"] < MIN_RVOL or dollar < need:
            continue
        turn = r["vol"] / r["flt"] * 100 if r.get("flt") else None
        sc, st = score_row(r["chg"], r["rvol"], turn, r.get("flt"), dollar)
        if sc is None:
            continue
        out.append({"t": r["t"], "p": round(r["p"], 4), "chg": round(r["chg"], 1), "rvol": round(r["rvol"], 1), "vol": int(r["vol"]),
                    "dollar": int(dollar), "flt": r.get("flt"), "turn": round(turn, 0) if turn is not None else None, "mc": r.get("mc"),
                    "score": sc, "stage": st})
    out.sort(key=lambda x: -x["score"])
    return out


# ---------- memory of the day, alerts, statistics ----------
def roll_day(state, today):
    """At the start of a new day, move yesterday's first flags into the long log (outcomes are filled in later)."""
    if state.get("day") == today:
        return state
    log = load(os.path.join(DATA, "momentum_log.json"), [])
    for t, s in (state.get("seen") or {}).items():
        log.append({"t": t, "day": state["day"], "ts": s["ts"], "p": s["p"], "chg": s["chg"], "rvol": s["rvol"], "turn": s.get("turn"),
                    "flt": s.get("flt"), "stage": s["stage"], "score": s["score"], "sess": s.get("sess")})
    save(os.path.join(DATA, "momentum_log.json"), log[-KEEP_EVENTS:])
    return {"day": today, "seen": {}}


def send_alerts(alerts):
    if not alerts:
        return
    try:
        import monitor
    except Exception as e:
        print("push skipped:", e)
        return
    monitor.LABEL["momentum"] = "Momentum"
    subs = load(os.path.join(DATA, "push.json"), {}).get("subs", [])
    for a in alerts:
        subs = monitor.send_push(subs, a)
    if subs is not None:
        save(os.path.join(DATA, "push.json"), {"subs": subs})


def summarize(log):
    """Win rates by stage and by relative volume, from events that already have an outcome."""
    done = [e for e in log if e.get("out")]
    def grp(keyf):
        g = {}
        for e in done:
            g.setdefault(keyf(e), []).append(e)
        res = []
        for k, v in g.items():
            rets = sorted(x["out"]["close0"] for x in v if x["out"].get("close0") is not None)
            res.append({"k": k, "n": len(v), "cont": round(100 * sum(1 for x in v if x["out"]["cont"]) / len(v)),
                        "fade": round(100 * sum(1 for x in v if x["out"]["fade"]) / len(v)),
                        "med0": round(rets[len(rets) // 2], 1) if rets else None})
        return sorted(res, key=lambda x: str(x["k"]))
    rb = lambda e: "3-10x" if e["rvol"] < 10 else "10-30x" if e["rvol"] < 30 else "30x+"
    return {"n": len(done), "pending": len(log) - len(done), "by_stage": grp(lambda e: e["stage"]), "by_rvol": grp(rb),
            "by_session": grp(lambda e: e.get("sess") or "regular")}


# ---------- main ----------
def main():
    sess = session()
    now = dt.datetime.now(dt.timezone.utc)
    today = now.astimezone(ET).date().isoformat()
    forced = os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch" and os.environ.get("RUN_SOURCE") != "external"
    if sess == "closed" and forced:
        sess = "regular"
    rows = evaluate(fetch_universe(sess), sess)
    state = roll_day(load(os.path.join(DATA, "momentum_state.json"), {}), today)
    sq = (load(os.path.join(DATA, "squeeze_list.json"), {}) or {}).get("stocks", {})
    seen = state.setdefault("seen", {})
    alerts = []
    for r in rows:
        s = seen.get(r["t"])
        if s is None:
            seen[r["t"]] = {"ts": now.isoformat(), "p": r["p"], "chg": r["chg"], "rvol": r["rvol"], "turn": r["turn"], "flt": r["flt"],
                            "stage": r["stage"], "score": r["score"], "sess": sess, "alerted": False}
            s = seen[r["t"]]
        r["first"], r["first_p"], r["first_stage"] = s["ts"], s["p"], s["stage"]
        r["since"] = round((r["p"] / s["p"] - 1) * 100, 1) if s["p"] else None
        on_sq = sq.get(r["t"]) if sq.get(r["t"], {}).get("decision") in ("Qualified entry", "Watchlist") else None
        if on_sq:
            r["sq"] = on_sq
        if not s["alerted"] and r["score"] >= (40 if on_sq else ALERT_SCORE) and r["stage"] != "Extended":
            s["alerted"] = True
            alerts.append({"id": f"mom-{r['t']}-{today}", "t": r["t"], "kind": "momentum",
                           "msg": (f"Also on the squeeze list ({on_sq['decision']}, score {on_sq['score']}). " if on_sq else "") +
                                  f"{r['stage']}: {r['chg']:+.0f}% on {r['rvol']:.0f}x volume at ${r['p']:.2f}. Score {r['score']}."})
    log = load(os.path.join(DATA, "momentum_log.json"), [])
    flags = {r["t"]: {"stage": r["stage"], "score": r["score"], "chg": r["chg"], "rvol": r["rvol"], "since": r["since"]} for r in rows}
    out = {"asof": now.isoformat(), "session": sess, "rows": rows[:TOP], "flags": flags, "count": len(rows), "stats": summarize(log)}
    save(os.path.join(DATA, "momentum.json"), out)
    save(os.path.join(DATA, "momentum_state.json"), state)
    send_alerts(alerts)
    print(f"flagged {len(rows)} | new alerts {len(alerts)} | session {sess} | top:", [(r['t'], r['score'], r['stage']) for r in rows[:5]])


def fill_outcomes():
    """For each flag from an earlier day: what happened afterwards (needs yfinance)."""
    import yfinance as yf
    path = os.path.join(DATA, "momentum_log.json")
    log = load(path, [])
    today = dt.datetime.now(ET).date()
    n = 0
    for e in log:
        if e.get("out") or dt.date.fromisoformat(e["day"]) >= today - dt.timedelta(days=1) or n >= 60:
            continue
        try:
            d0 = dt.date.fromisoformat(e["day"])
            h = yf.Ticker(e["t"]).history(start=d0.isoformat(), end=(d0 + dt.timedelta(days=8)).isoformat(), interval="1d", auto_adjust=False)
            h = h[h.index.map(lambda x: x.date()) >= d0]
            if len(h) < 2:
                continue
            p = e["p"]
            hi_rest = max(float(h["High"].iloc[0]), float(h["High"].iloc[1]))
            close0, close1 = float(h["Close"].iloc[0]), float(h["Close"].iloc[1])
            r = lambda x: round((x / p - 1) * 100, 1)
            e["out"] = {"close0": r(close0), "close1": r(close1), "high": r(hi_rest), "cont": r(hi_rest) >= CONT_PCT, "fade": r(close1) <= FADE_PCT}
            n += 1
        except Exception as ex:
            print("outcome failed", e["t"], ex)
    save(path, log)
    cur = load(os.path.join(DATA, "momentum.json"), {})
    cur["stats"] = summarize(log)
    save(os.path.join(DATA, "momentum.json"), cur)
    print("outcomes filled:", n, "| total with outcome:", cur["stats"]["n"])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"gate": gate, "outcomes": fill_outcomes}.get(cmd, main)()

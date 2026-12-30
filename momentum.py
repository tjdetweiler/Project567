"""Momentum watch. Finds US stocks whose volume and price are starting to run, while they are running.

It does not need short interest. It looks at relative volume, float turnover, size of the move and float size, scores each
stock 0-100, and remembers when each stock was first flagged today and at what price. Later it checks what happened after
each flag, so the page can show which kinds of early signals continued and which faded.

python momentum.py gate       decides whether to run (US pre-market, regular and after-hours; standard library only)
python momentum.py            scans now, writes momentum.json to the private repo, sends alerts
python momentum.py outcomes   fills in what happened after earlier flags and updates the statistics
python momentum.py base       once a day after the close: finds stocks in a quiet base (flat price, rising volume) and logs them

Everything is written to the private repo folder (DATA_DIR, default "data"). The weights below are my starting guesses, so
the statistics are the real test, not the score."""
import datetime as dt, json, math, os, sys
from zoneinfo import ZoneInfo

try:
    import momentum_v2 as v2                     # the pre-breakout layer; the original watch keeps working if it fails to load
except Exception as _ex:
    v2 = None
    print("V2 layer not loaded:", _ex)

DATA = os.environ.get("DATA_DIR", "data")
ET = ZoneInfo("America/New_York")
M_MIN_PRICE, M_MAX_PRICE = 0.05, 10.0   # a little wider than the squeeze screener, since a stock can run before it is flagged
MIN_RVOL = 3.0                          # relative volume (today's volume against its 10-day normal) needed to be flagged
MIN_DOLLAR = 100_000                    # dollars traded so far today (50,000 in pre-market and after-hours)
ALERT_SCORE = 55                        # push alert when a stock first reaches this score today
KEEP_EVENTS = 3000
COST_PCT = 2.0                          # assumed spread and slippage per trade when the track record shows an average trade
CAND_UP = 50                            # candidate rule being paper-tested: regular session and learned up odds of 50 or more. Fixed on Dec 28 2026; judge it around mid-January, do not tune it.
CONT_PCT = 20.0                         # "continued": the stock traded 20% above the price where it was first flagged (rest of day or next day)
FADE_PCT = -10.0                        # "faded": next day close is 10% or more below the flag price
TOP = 40
DUMP_PEAK, DUMP_OFF, DUMP_SCORE_CAP = 40.0, 25.0, 30   # "rallied then dumped": peak +40% or more today and now 25% or more below the day's high; such a stock is not ranked as a live mover


def load(path, default):
    try:
        return json.load(open(path))
    except Exception:
        return default


def clean(o):
    """NaN / Infinity are not valid JSON (the pages cannot read them): store them as null."""
    if isinstance(o, float):
        return o if o == o and o not in (float("inf"), float("-inf")) else None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


def save(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    json.dump(clean(obj), open(path, "w"), separators=(",", ":"))


def pre_loop_active(minutes=20):
    """True while the pre-breakout loop (prebreakout.py) is alive: it saves prebreakout.json every minute or two. Then this script leaves V2 to it."""
    try:
        a = json.load(open(os.path.join(DATA, "prebreakout.json"))).get("asof")
        return (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(a)).total_seconds() < minutes * 60
    except Exception:
        return False


def out_ok(e):
    """True when a flag has a complete outcome (both closes known)."""
    o = e.get("out")
    return bool(o) and o.get("close1") is not None and o.get("close1") == o.get("close1") and o.get("high") is not None


# NYSE calendar (the US stock market is shut on these weekdays, and closes at 1:00 PM Eastern on the early-close days).
# Extend this list each December. Without it the scanner logs stale data on holidays.
NYSE_HOLIDAYS = {dt.date.fromisoformat(x) for x in (
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24")}
NYSE_EARLY_CLOSE = {dt.date.fromisoformat(x) for x in ("2026-11-27", "2026-12-24", "2027-11-26")}


def early_close(d):
    return d in NYSE_EARLY_CLOSE


def session(now=None):
    n = (now or dt.datetime.now(dt.timezone.utc)).astimezone(ET)
    if n.weekday() >= 5 or n.date() in NYSE_HOLIDAYS:
        return "closed"
    t = n.time()
    early = n.date() in NYSE_EARLY_CLOSE
    bell, last = (dt.time(13, 0), dt.time(17, 0)) if early else (dt.time(16, 0), dt.time(20, 0))
    if dt.time(4, 0) <= t < dt.time(9, 30):
        return "pre"
    if dt.time(9, 30) <= t < bell:
        return "regular"
    if bell <= t < last:
        return "post"
    return "closed"



if v2 is not None:
    v2.SESSION_HOOK = lambda n: session(n)      # holidays and early closes for the pre-breakout layer too

# ---------- the verdict: what to do with a flagged stock ----------
# Fixed on Dec 30 from the Dec 9-23 log (662 flags with logged odds): Avoid averaged -10.9% a trade, everything else -0.3%, Candidate +0.2% after costs.
# The rules are not to be tuned day to day. Judge them around mid-January.
AVOID_FADE, STOP_PCT, TARGET_PCT, CHASE_PCT = 40, 8, 10, 10
RISKY_STAGES = ("Extended", "Running")


def verdict(stage, sess, odds, dump=False, since=None, pk=None, off=None):
    """Returns {"v": "AVOID" | "WAIT" | "CANDIDATE", "why": [plain reasons]}. Used for the cards and, with flag-time inputs only, for the track record of each verdict."""
    odds = odds or {}
    up, fade = odds.get("up"), odds.get("fade")
    avoid = []
    if dump:
        avoid.append("It rallied and then dropped back from the high" + (f" (peak +{round(pk)}%, now {round(off)}% below)" if pk is not None and off is not None else ""))
    if stage in RISKY_STAGES:
        avoid.append(f"Already up a lot ({stage} stage). In the log these faded the most")
    if sess in ("pre", "post"):
        avoid.append(("Pre-market" if sess == "pre" else "After-hours") + " flags lost money in the log")
    if fade is not None and fade >= AVOID_FADE:
        avoid.append(f"{fade}% of similar flags closed 10% or more lower the next day")
    if avoid:
        return {"v": "AVOID", "why": avoid}
    wait = []
    if up is None or fade is None:
        wait.append("The odds are still being learned, so there is nothing to act on yet")
    else:
        if up < CAND_UP:
            wait.append(f"Chance of 10% more is {up}%. A Candidate needs {CAND_UP}% or more")
    if since is not None and since >= CHASE_PCT:
        wait.append(f"Already +{since}% since it was flagged. Buying now is chasing")
    if since is not None and since <= -STOP_PCT:
        wait.append(f"Already {since}% since it was flagged, at or below the stop level")
    if wait:
        return {"v": "WAIT", "why": wait}
    return {"v": "CANDIDATE", "why": [f"Regular session, chance of 10% more {up}%, fade risk {fade}%"]}


def verdict_plan(r):
    p0 = r.get("first_p") or r.get("p")
    return {"entry": r["p"], "target": round(p0 * (1 + TARGET_PCT / 100), 4), "stop": round(p0 * (1 - STOP_PCT / 100), 4)}


def mins_since_open(now):
    """Minutes after the 9:30 AM Eastern open (negative before it, above 390 after the close)."""
    n = now.astimezone(ET)
    return round((n.hour * 60 + n.minute) - 570)


def spread_pct(bid, ask):
    try:
        if bid and ask and ask >= bid > 0:
            return round((ask - bid) / ((ask + bid) / 2) * 100, 2)
    except Exception:
        pass
    return None


CTL_FILE, CTL_KEEP, CTL_NEAR, CTL_RANDOM = "momentum_control.json", 3000, 15, 20


def sample_control(uni, rows, sess, now, state):
    """Once a day (regular session, after 10:00 ET), logs stocks that were NOT flagged, to be judged exactly like the flags:
    near misses (failed one rule only) and random look-alikes (same price band, real trading, no flag). If the flagged stocks do not beat these, the flags have no skill."""
    et = now.astimezone(ET)
    day = et.date().isoformat()
    if sess != "regular" or et.time() < dt.time(10, 0) or state.get("ctl_day") == day:
        return 0
    import random
    flagged = {r["t"] for r in rows}
    near, pool = [], []
    for u in uni:
        if u["t"] in flagged or u["vol"] * u["p"] < MIN_DOLLAR:
            continue
        w = why_not(u, sess)
        base = {"t": u["t"], "day": day, "ts": now.isoformat(), "p": round(u["p"], 4), "chg": round(u["chg"], 1), "rvol": round(u["rvol"], 1),
                "vol": int(u["vol"]), "sess": sess, "mkt": state.get("mkt")}
        if len(w) == 1:
            near.append(dict(base, kind="near", why=w[0][:90]))
        elif not w or u["rvol"] >= 1.5:
            pool.append(dict(base, kind="control"))
    near.sort(key=lambda x: -(x["rvol"] * max(x["chg"], 1)))
    rnd = random.Random(day)
    pick = near[:CTL_NEAR] + rnd.sample(pool, min(CTL_RANDOM, len(pool)))
    path = os.path.join(DATA, CTL_FILE)
    cur = load(path, [])
    save(path, (cur + pick)[-CTL_KEEP:])
    state["ctl_day"] = day
    return len(pick)


def fetch_market(sess):
    """Today's move of the small-cap index fund (IWM) and the Nasdaq-100 fund (QQQ), so a flag that only rode a strong market is not counted as skill."""
    out = {}
    for u in fetch_universe(sess, names=["IWM", "QQQ"]):
        if u["t"] in ("IWM", "QQQ"):
            out[u["t"]] = round(u["chg"], 2)
    return out or None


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


def stage_of(chg, rvol, copen=None):
    """Where the move is. Building = volume is waking up but the price has barely moved (the earliest sign).
    Rebound = up 20%+ from today's open but still under yesterday's close (a gap down that is being bought back)."""
    if chg >= 150:
        return "Extended"
    if chg >= 40:
        return "Running"
    if chg >= 5:
        return "Early"
    if chg >= -2 and rvol >= 5:
        return "Building"
    if copen is not None and copen >= 20 and chg < 5 and rvol >= MIN_RVOL:
        return "Rebound"
    return None


def score_row(chg, rvol, turn, flt, dollar, cap=50, copen=None):
    """Returns (score 0-100, stage) or (None, None). turn = volume as % of float. cap = ceiling for Extended stocks (default 50)."""
    st = stage_of(chg, rvol, copen)
    if st is None:
        return None, None
    s = clamp(math.log10(max(rvol, 2) / 2) / math.log10(50)) * 35                 # relative volume: 2x gives 0, 100x gives 35
    s += clamp(math.log10(max(turn or 0, 5) / 5) / math.log10(200)) * 25          # float turnover: 5% gives 0, 1000% gives 25
    s += 15 if flt and flt <= 5e6 else 10 if flt and flt <= 20e6 else 5 if flt and flt <= 50e6 else 0   # small float moves faster
    s += {"Early": 20, "Building": 10, "Rebound": 14, "Running": 12, "Extended": 0}[st]
    if st == "Running" and chg >= 100:
        s -= 6
    s += 5 if dollar >= 1_000_000 else 3 if dollar >= 300_000 else 0
    if st == "Extended":
        s = min(s, cap)                                                          # already up 150%+: chasing it is the riskiest case, so it is capped at 50 unless continuation() lifts the cap
    return round(clamp(s, 0, 100)), st


# ---------- data ----------
def fetch_universe(sess, names=None, gainers=False):
    """gainers=True: the day's biggest movers (sorted by change) instead of the highest relative volume, to catch movers that relative volume misses."""
    import requests
    base_cols = ["name", "close", "change", "volume", "relative_volume_10d_calc", "average_volume_10d_calc", "float_shares_outstanding",
                 "market_cap_basic", "premarket_change", "premarket_volume", "postmarket_change", "postmarket_volume"]
    chain = [["Perf.W", "open", "average_volume_90d_calc", "bid", "ask", "high"], ["Perf.W", "open", "average_volume_90d_calc", "bid", "ask"], ["Perf.W", "open", "average_volume_90d_calc"], ["Perf.W", "open"], []]        # extras are optional: if the scanner refuses one, retry with fewer
    if gainers:
        sort_by = {"pre": "premarket_change", "post": "postmarket_change"}.get(sess, "change")
        vol_f = {"pre": "premarket_volume", "post": "postmarket_volume"}.get(sess, "volume")
        flt_ = [{"left": "close", "operation": "in_range", "right": [M_MIN_PRICE, M_MAX_PRICE]},
                {"left": "exchange", "operation": "in_range", "right": ["NASDAQ", "NYSE", "AMEX"]},
                {"left": vol_f, "operation": "greater", "right": 20000}]
        rng_ = [0, 150]
    else:
        sort_by = "relative_volume_10d_calc"
        flt_ = ([{"left": "name", "operation": "in_range", "right": list(names)}] if names else
                [{"left": "close", "operation": "in_range", "right": [M_MIN_PRICE, M_MAX_PRICE]},
                 {"left": "exchange", "operation": "in_range", "right": ["NASDAQ", "NYSE", "AMEX"]}])
        rng_ = [0, (len(names) + 10) if names else 400]
    for extras in chain:
        cols = base_cols + extras
        body = {"markets": ["america"], "symbols": {"query": {"types": []}, "tickers": []}, "options": {"lang": "en"}, "columns": cols,
                "filter": flt_, "sort": {"sortBy": sort_by, "sortOrder": "desc"}, "range": rng_}
        r = requests.post("https://scanner.tradingview.com/america/scan", json=body, timeout=60,
                          headers={"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"})
        if r.ok or not extras:
            break
        print("scanner refused extra columns", extras, r.status_code, "- retrying with fewer")
    r.raise_for_status()
    rows = []
    for x in r.json().get("data", []):
        d = dict(zip(cols, x["d"]))
        t = str(d["name"])
        if not t.isalpha() or d["close"] is None:
            continue
        chg, vol, price = d.get("change"), d.get("volume"), float(d["close"])
        # "close" is the last regular-session price. Pre-market the move is measured from yesterday's close, and after-hours
        # from today's close, so the live price is that close adjusted by the extended-session move.
        if sess == "pre":
            if d.get("premarket_change") is None:        # no pre-market trading yet: the regular fields still hold yesterday's move, so skip
                if names:
                    pass                                    # a held stock keeps its last price
                else:
                    continue
            else:
                chg, vol = d["premarket_change"], d.get("premarket_volume") or vol
                price = price * (1 + chg / 100)
        elif sess == "post" and d.get("postmarket_change") is not None:
            reg = chg or 0                                       # today's regular-session change
            price = price * (1 + d["postmarket_change"] / 100)
            chg = ((1 + reg / 100) * (1 + d["postmarket_change"] / 100) - 1) * 100   # total move against yesterday's close
            vol = d.get("postmarket_volume") or vol
        avg = d.get("average_volume_10d_calc")
        rvol = d.get("relative_volume_10d_calc")
        if sess in ("pre", "post") and avg:       # the scanner's relative volume is for the regular session, so work it out from this session's volume
            rvol = (vol or 0) / avg
        avg90 = d.get("average_volume_90d_calc")
        if avg90 and vol:                          # yesterday's spike inflates the 10-day average, so also compare with the 3-month average
            rvol = max(float(rvol or 0), vol / avg90)
        flt, mc = good_float(d.get("float_shares_outstanding"), vol), d.get("market_cap_basic")
        opn = d.get("open")
        copen = (price / opn - 1) * 100 if sess == "regular" and opn and opn > 0 else None
        rows.append({"t": t, "p": price, "chg": float(chg or 0), "vol": float(vol or 0), "rvol": float(rvol or 0),
                     "flt": flt, "fsrc": "tradingview" if flt else None, "mc": mc, "avg": avg, "wk": d.get("Perf.W"), "copen": copen,
                     "bid": d.get("bid"), "ask": d.get("ask"), "dayhi": d.get("high") if sess == "regular" else None, "prev": float(d["close"]) / (1 + float(d.get("change") or 0) / 100) if sess == "regular" and (d.get("change") or 0) > -99 else None})
    return rows


def evaluate(rows, sess):
    out = []
    need = MIN_DOLLAR / 2 if sess in ("pre", "post") else MIN_DOLLAR
    for r in rows:
        dollar = r["vol"] * r["p"]
        turn = r["vol"] / r["flt"] * 100 if r.get("flt") else None
        if dollar < need or (r["rvol"] < MIN_RVOL and not (turn is not None and turn >= 40 and r["chg"] >= 15)):    # a small float that has traded 40%+ of itself also counts
            continue
        sc, st = score_row(r["chg"], r["rvol"], turn, r.get("flt"), dollar, copen=r.get("copen"))
        if sc is None:
            continue
        out.append({"t": r["t"], "p": round(r["p"], 4), "chg": round(r["chg"], 1), "rvol": round(r["rvol"], 1), "vol": int(r["vol"]),
                    "dollar": int(dollar), "flt": r.get("flt"), "turn": round(turn, 0) if turn is not None else None, "mc": r.get("mc"),
                    "score": sc, "stage": st, "wk": r.get("wk"),
                    "copen": round(r["copen"], 1) if r.get("copen") is not None else None, "avg": r.get("avg"), "fsrc": r.get("fsrc"),
                    "dayhi": r.get("dayhi"), "prev": r.get("prev"), "bid": r.get("bid"), "ask": r.get("ask")})
    out.sort(key=lambda x: -x["score"])
    return out


HIST_KEEP, HIST_TICKERS = 100, 60


def _step(p):
    return 0.05 if p < 0.5 else 0.10 if p < 1 else 0.25 if p < 3 else 0.5 if p < 10 else 1.0


def _rates(obs):
    """Volume traded per minute between consecutive readings (negative steps, such as a data reset, count as 0)."""
    rates = []
    for a, c in zip(obs, obs[1:]):
        try:
            mins = max((dt.datetime.fromisoformat(c["ts"]) - dt.datetime.fromisoformat(a["ts"])).total_seconds() / 60, 1)
        except Exception:
            mins = 15
        rates.append(max(c["vol"] - a["vol"], 0) / mins)
    return rates


def vol_ratio(hist, sess):
    """Latest 3 intervals' volume pace against the intervals before, this session. None until there are 4 readings."""
    obs = [o for o in (hist or []) if o.get("sess") == sess]
    if len(obs) < 4:
        return None
    rates = _rates(obs)
    late, early = rates[-3:], rates[:-3]
    if not early or sum(early) <= 0:
        return None
    return (sum(late) / len(late)) / (sum(early) / len(early))


def premarket(hist):
    """Premarket behaviour from this morning's readings: total volume, price range, and whether volume was steady. None with under 4 readings."""
    obs = [o for o in (hist or []) if o.get("sess") == "pre"]
    if len(obs) < 4:
        return None
    ps = [o["p"] for o in obs]
    rng = (max(ps) / min(ps) - 1) * 100 if min(ps) > 0 else 0
    rates = _rates(obs)
    mean = sum(rates) / len(rates) if rates else 0
    cv = (sum((x - mean) ** 2 for x in rates) / len(rates)) ** 0.5 / mean if mean > 0 else None
    steady = cv is not None and cv <= 0.75 and all(x > 0 for x in rates)
    return {"n": len(obs), "vol": int(max(o["vol"] for o in obs)), "rng": round(rng, 1), "steady": bool(steady), "side": bool(rng <= 6)}


def update_break(bs, r, lv, ratio, now_iso):
    """Watches the first resistance above the price. When the price moves 0.5% above it, that is a break.
    ok = volume pace held (ratio 0.8 or more); False = fading; None = not enough readings to tell. Returns the new break or None."""
    b = bs.setdefault(r["t"], {"lvl": None, "hits": []})
    hit = None
    if b["lvl"] is not None and r["p"] >= b["lvl"] * 1.005:
        hit = {"lvl": b["lvl"], "p": r["p"], "ts": now_iso, "ok": (ratio >= 0.8) if ratio is not None else None,
               "ratio": round(ratio, 2) if ratio is not None else None}
        b["hits"].append(hit)
        b["lvl"] = None
    if b["lvl"] is None and lv and lv.get("r"):
        b["lvl"] = lv["r"][0]["p"]
    return hit


def continuation(hist, sess):
    """Does an Extended stock keep going? Looks at this session's readings (about 15 minutes apart).
    Returns (bonus, notes). bonus -20..+50 moves the cap of 50. With fewer than 4 readings: (0, []), so the cap stays at 50."""
    obs = [o for o in (hist or []) if o.get("sess") == sess]
    if len(obs) < 4:
        return 0, []
    bonus, notes = 0, []
    # 1) new highs: how many of the last 6 readings set a new high for the session
    run, newh = 0.0, []
    for o in obs:
        newh.append(o["p"] > run * 1.0005 and run > 0)
        run = max(run, o["p"])
    n = sum(newh[-6:])
    k = min(6, len(obs))
    b = 20 if n >= 4 else 18 if n == 3 else 12 if n == 2 else 6 if n == 1 else 0
    bonus += b
    notes.append(f"new highs in {n} of last {k} readings")
    # 2) holding near the high
    hi, last = max(o["p"] for o in obs), obs[-1]["p"]
    off = (hi - last) / hi * 100 if hi else 0
    b = 12 if off <= 3 else 6 if off <= 8 else 0 if off <= 15 else -12
    bonus += b
    notes.append(f"{off:.0f}% below the high" if off >= 1 else "at the high")
    # 2b) volume trend: volume traded per minute, latest 3 intervals vs the ones before
    rates = _rates(obs)
    late, early = rates[-3:], rates[:-3]
    if early and sum(early) > 0:
        ratio = (sum(late) / len(late)) / (sum(early) / len(early))
        b = 15 if ratio >= 1.0 else 5 if ratio >= 0.6 else -10
        bonus += b
        notes.append("volume pace " + ("rising or steady" if ratio >= 1.0 else "slowing" if ratio >= 0.6 else "drying up"))
    elif sum(late) == 0:
        bonus -= 10
        notes.append("no new volume")
    # 3) round-number levels broken since the first reading of the session
    st = _step(obs[0]["p"])
    crossed = int(last / st + 1e-9) - int(obs[0]["p"] / st + 1e-9)
    if crossed >= 1:
        b = 10 if crossed >= 3 else 4
        bonus += b
        notes.append(f"{crossed} round-number level{'s' if crossed > 1 else ''} broken")
    return max(-20, min(50, bonus)), notes


def apply_continuation(rows, hist, sess, peaks=None):
    """Sets pk (day's peak change), off (drop from the day's high), prior (run before today) and flow (continuation reading) on every row.
    Extended stocks, and stocks that already ran 150%+ earlier (today's peak, or the days before today), are capped at 50 plus the continuation bonus.
    Re-sorts."""
    for r in rows:
        pk = (peaks or {}).get(r["t"]) or {}
        pkc, hp = max(pk.get("chg", r["chg"]), r["chg"]), max(pk.get("p", r["p"]), r["p"])
        if r.get("dayhi") and r.get("prev") and r["dayhi"] >= r["p"] * 0.999:          # the scanner's own day high is exact; the 15-minute readings can miss a spike
            hp = max(hp, r["dayhi"])
            pkc = max(pkc, (r["dayhi"] / r["prev"] - 1) * 100)
        r["pk"] = round(pkc, 1)
        r["off"] = round((hp - r["p"]) / hp * 100, 1) if hp else 0.0
        wk = r.get("wk")
        prior = ((1 + wk / 100) / (1 + r["chg"] / 100) - 1) * 100 if wk is not None and r["chg"] > -90 else None
        r["prior"] = round(prior) if prior is not None else None
        bonus, notes = continuation(hist.get(r["t"]), sess)
        r["flow"] = bonus if notes else None
        if pkc >= DUMP_PEAK and r["off"] >= DUMP_OFF:                       # rallied, then dumped: today's change alone would hide the run
            r["dump"] = {"pk": round(pkc), "off": round(r["off"])}
        why = None
        if r["stage"] != "Extended":
            if pkc >= 150:
                why = f"peaked at +{pkc:.0f}% today"
            elif prior is not None and prior >= 150:
                why = f"was already up {prior:.0f}% before today"
        if r["stage"] != "Extended" and not why:
            pen, pn = 0, []                                    # an ordinary row: a falling stock must not keep or gain score
            if r["off"] >= 10:
                p_ = 15 if r["off"] >= 30 else 10 if r["off"] >= 20 else 5
                pen += p_
                pn.append(f"{r['off']:.0f}% below today's high")
            if r["stage"] == "Early" and pkc >= 40:            # it fell back from Running: Early's higher stage points should not reward the fall
                pen += 8
                pn.append(f"came down from +{pkc:.0f}%")
            if r["flow"] is not None and r["flow"] <= -10:
                pen += 5
                pn.append("price and volume fading")
            if pen:
                pen = min(pen, 25)
                r["score"] = max(0, r["score"] - pen)
                r["fade"] = {"pen": pen, "notes": pn}
            if r.get("dump"):
                r["score"] = min(r["score"], DUMP_SCORE_CAP)
                r.setdefault("fade", {"pen": 0, "notes": []})["notes"].append(f"rallied to +{r['dump']['pk']}% then dropped {r['dump']['off']}% from the high")
            continue
        if why:
            r["post"] = why
        dd, dnote = 0, []
        if pkc >= 100 and r["off"] >= 10:                      # a big drop from the day's high after a big run
            dd = -15 if r["off"] >= 35 else -10 if r["off"] >= 20 else -5
            dnote = [f"{r['off']:.0f}% below today's high"]
        total = max(-20, min(50, bonus + dd))
        raw, _ = score_row(r["chg"], r["rvol"], r["turn"], r.get("flt"), r["dollar"], cap=100)
        r["score"] = round(min(raw, 50 + total))
        r["cont"] = {"bonus": total, "notes": notes + dnote, "raw": raw}
    rows.sort(key=lambda x: -x["score"])


def record_hist(rows, hist, sess, ts):
    for r in rows[:HIST_TICKERS]:
        h = hist.setdefault(r["t"], [])
        h.append({"p": r["p"], "vol": r["vol"], "sess": sess, "ts": ts})
        del h[:-HIST_KEEP]


# ---------- memory of the day, alerts, statistics ----------
def roll_day(state, today):
    """At the start of a new day, move yesterday's first flags into the long log (outcomes are filled in later)."""
    if state.get("day") == today:
        return state
    log = load(os.path.join(DATA, "momentum_log.json"), [])
    for t, s in (state.get("seen") or {}).items():
        log.append({"t": t, "day": state["day"], "ts": s["ts"], "p": s["p"], "chg": s["chg"], "rvol": s["rvol"], "turn": s.get("turn"),
                    "flt": s.get("flt"), "stage": s["stage"], "score": s["score"], "sess": s.get("sess"),
                    "s1": s.get("s1"), "r1": s.get("r1"), "bias": s.get("bias"),
                    "raw": s.get("raw"), "c": s.get("c"), "lean": s.get("lean"), "own": s.get("own"), "prior": s.get("prior"), "copen": s.get("copen"), "burst": s.get("burst"),
                    "pk": (s.get("c") or {}).get("pk"), "odds": s.get("odds"),
                    "pk0": s.get("pk0"), "off0": s.get("off0"), "dump0": s.get("dump0"), "mins": s.get("mins"), "spread": s.get("spread"), "mkt": s.get("mkt"), "cat": s.get("cat"),
                    **({"brk": s.get("brk1") or "none"} if s.get("lvd") else {}), "pre": s.get("pre")})        # raw = uncapped score at first flag; c = latest reading of the day (score, bonus, notes, day high, volume)
    save(os.path.join(DATA, "momentum_log.json"), log[-KEEP_EVENTS:])
    return {"day": today, "seen": {}}


# ---------- learned odds: refitted from the log every day ----------
ODDS_MIN_ROWS = 300              # no odds are shown until the log has this many finished outcomes
UP_PCT = 10.0                    # "+10% chance": the stock traded 10% above the flag price (same day or next day)
ODDS_XNAMES = ["peak today so far", "drop from today's high"]    # added Dec 29; used only once 150 finished flags carry them (earlier flags did not log them)
ODDS_NAMES = ["log relative volume", "change today", "log price", "market open", "after-hours", "Running stage", "Building stage", "log float turnover"]


def odds_feats(e, sess=None, ext=False):
    s = sess or e.get("sess")
    t = min(max(e.get("turn") or 0, 0), 5000)
    return [math.log10(max(float(e.get("rvol") or 1), 1)), min(max(float(e.get("chg") or 0), -20), 150) / 50, math.log10(max(float(e.get("p") or 1), 0.01)),
            1.0 if s == "regular" else 0.0, 1.0 if s == "post" else 0.0, 1.0 if e.get("stage") == "Running" else 0.0,
            1.0 if e.get("stage") == "Building" else 0.0, math.log10(1 + t)] + (
        [min(max(float(e.get("pk0") if e.get("pk0") is not None else max(e.get("chg") or 0, 0)), 0), 300) / 100, min(max(float(e.get("off0") or 0), 0), 60) / 30] if ext else [])


def _sig(z):
    return 1 / (1 + math.exp(-max(min(z, 30), -30)))


def fit_logit(X, y, lam=0.015, iters=500, lr=0.5):
    n, k = len(X), len(X[0])
    base = min(max(sum(y) / n, 0.01), 0.99)
    w, b = [0.0] * k, math.log(base / (1 - base))
    for _ in range(iters):
        gw, gb = [0.0] * k, 0.0
        for xi, yi in zip(X, y):
            e = _sig(b + sum(wj * xj for wj, xj in zip(w, xi))) - yi
            gb += e
            for j in range(k):
                gw[j] += e * xi[j]
        b -= lr * gb / n
        w = [wj - lr * (g / n + lam * wj) for wj, g in zip(w, gw)]
    return w, b


def auc(y, sc):
    pos = [s for s, v in zip(sc, y) if v]
    neg = [s for s, v in zip(sc, y) if not v]
    if not pos or not neg:
        return None
    win = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return win / (len(pos) * len(neg))


def _std(rows, ext=False):
    X = [odds_feats(e, ext=ext) for e in rows]
    k = len(X[0])
    mu = [sum(x[j] for x in X) / len(X) for j in range(k)]
    sd = [max((sum((x[j] - mu[j]) ** 2 for x in X) / len(X)) ** 0.5, 1e-6) for j in range(k)]
    return X, mu, sd


def fit_odds(log):
    """Two small models (chance of +10%, chance of a fade) fitted on every finished outcome. The newest day is held out first:
    a model is only shown if it ranks that unseen day better than guessing (checked per model)."""
    rows = [e for e in log if out_ok(e) and e.get("rvol") and e.get("p")]
    info = {"asof": dt.datetime.now(ET).isoformat(), "n": len(rows), "ok": False}
    if len(rows) < ODDS_MIN_ROWS:
        return info
    tg = {"up": lambda e: 1 if e["out"]["high"] >= UP_PCT else 0, "fade": lambda e: 1 if e["out"]["fade"] else 0}
    days = sorted({e["day"] for e in rows})
    test = [e for e in rows if e["day"] == days[-1]]
    train = [e for e in rows if e["day"] != days[-1]]
    hold = len(test) >= 40 and len(train) >= 200
    ext = sum(1 for e in rows if e.get("off0") is not None) >= 150
    X, mu, sd = _std(rows, ext)
    Xs = [[(v - m) / s for v, m, s in zip(x, mu, sd)] for x in X]
    info.update({"ok": True, "names": ODDS_NAMES + (ODDS_XNAMES if ext else []), "mu": mu, "sd": sd, "test_day": days[-1] if hold else None})
    for k, f in tg.items():
        y = [f(e) for e in rows]
        a = None
        if hold:
            Xt, mut, sdt = _std(train, ext)
            w0, b0 = fit_logit([[(v - m) / s for v, m, s in zip(x, mut, sdt)] for x in Xt], [f(e) for e in train])
            xt = [[(v - m) / s for v, m, s in zip(odds_feats(e, ext=ext), mut, sdt)] for e in test]
            a = auc([f(e) for e in test], [b0 + sum(wj * xj for wj, xj in zip(w0, x)) for x in xt])
        w, b = fit_logit(Xs, y)
        info[k] = {"w": [round(v, 4) for v in w], "b": round(b, 4), "base": round(100 * sum(y) / len(y), 1), "auc": round(a, 2) if a is not None else None}
        info["ok_" + k] = a is None or a >= 0.55
    info["ok"] = bool(info["ok_up"] or info["ok_fade"])
    return info


def apply_odds(rows, model, sess):
    for r in rows:
        r["odds"] = None
        if not model or not model.get("ok"):
            continue
        f = [(v - m) / s for v, m, s in zip(odds_feats({"rvol": r["rvol"], "chg": r["chg"], "p": r["p"], "turn": r.get("turn"), "stage": r["stage"], "pk0": r.get("pk"), "off0": r.get("off")}, sess, ext=len(model["mu"]) > len(ODDS_NAMES)), model["mu"], model["sd"])]
        o = {}
        for k in ("up", "fade"):
            m = model.get(k)
            if m and model.get("ok_" + k):
                o[k] = round(100 * _sig(m["b"] + sum(w * x for w, x in zip(m["w"], f))))
        r["odds"] = o or None


def _odds_txt(r):
    o = r.get("odds") or {}
    return (" Odds: " + ", ".join(x for x in ((f"+10% {o['up']}%" if "up" in o else ""), (f"fade {o['fade']}%" if "fade" in o else "")) if x) + ".") if o else ""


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


def summarize(log, ctl=None):
    """Win rates by stage and by relative volume, from events that already have an outcome."""
    done = [e for e in log if out_ok(e)]
    def grp(keyf, src=None):
        g = {}
        for e in (done if src is None else src):
            g.setdefault(keyf(e), []).append(e)
        res = []
        for k, v in g.items():
            rets = sorted(x["out"]["close0"] for x in v if x["out"].get("close0") is not None)
            res.append({"k": k, "n": len(v), "cont": round(100 * sum(1 for x in v if x["out"]["cont"]) / len(v)),
                        "fade": round(100 * sum(1 for x in v if x["out"]["fade"]) / len(v)),
                        "med0": round(rets[len(rets) // 2], 1) if rets else None})
        return sorted(res, key=lambda x: str(x["k"]))
    rb = lambda e: "3-10x" if e["rvol"] < 10 else "10-30x" if e["rvol"] < 30 else "30x+"
    bg = {}
    for e in done:
        if e.get("bias"):
            bg.setdefault(e["bias"], []).append(e)
    pct = lambda a: round(100 * sum(a) / len(a)) if a else None
    by_bias = sorted([{"k": k, "n": len(v), "cont": pct([x["out"]["cont"] for x in v]), "fade": pct([x["out"]["fade"] for x in v]),
                       "r1": pct([x["out"]["r1_hit"] for x in v if "r1_hit" in x["out"]]),
                       "s1": pct([x["out"]["s1_held"] for x in v if "s1_held" in x["out"]])} for k, v in bg.items()], key=lambda z: z["k"])
    trade = lambda e: (10.0 if (e["out"].get("high") or 0) >= 10 else e["out"]["close1"]) - COST_PCT       # buy at the flag, sell at +10% or the next close, minus assumed costs
    od = [e for e in done if e.get("odds") and e["odds"].get("fade") is not None and e["out"].get("close1") is not None]
    def tstat(v):
        t = [trade(x) for x in v]
        return {"n": len(v), "avg": round(sum(t) / len(t), 1) if t else None, "win": pct([a > 0 for a in t]), "hit10": pct([(x["out"].get("high") or 0) >= 10 for x in v]),
                "fade": pct([x["out"]["fade"] for x in v])}
    by_risk = [dict(k=k, **tstat(v)) for k, v in (("Low (under 20%)", [e for e in od if e["odds"]["fade"] < 20]),
                                                    ("Medium (20 to 39%)", [e for e in od if 20 <= e["odds"]["fade"] < 40]),
                                                    ("High (40% or more)", [e for e in od if e["odds"]["fade"] >= 40])) if v]
    cand_rows = [e for e in od if (e.get("sess") or "regular") == "regular" and (e["odds"].get("up") or 0) >= CAND_UP]
    extra = verify_stats(done, ctl or [], trade, tstat)
    return {"n": len(done), "pending": len(log) - len(done), **extra, "by_risk": by_risk, "cand": tstat(cand_rows) if cand_rows else None, "cost_pct": COST_PCT, "cand_up": CAND_UP,
            "by_stage": grp(lambda e: e["stage"]), "by_rvol": grp(rb),
            "by_session": grp(lambda e: e.get("sess") or "regular"), "by_bias": by_bias,
            "by_lean": grp(lambda e: "3 and above" if e["lean"] >= 3 else "1 to 3" if e["lean"] >= 1 else "-2 to 1" if e["lean"] > -2 else "below -2",
                           [e for e in done if e.get("lean") is not None]),
            "by_brk": grp(lambda e: "No break" if e["brk"] == "none" else "Broke, volume held" if e["brk"].get("ok") else "Broke, volume fading" if e["brk"].get("ok") is False
                          else "Broke, volume unknown", [e for e in done if e.get("brk")]),
            "by_pre": grp(lambda e: "Steady and tight" if e["pre"]["steady"] and e["pre"]["side"] else "Steady, not tight" if e["pre"]["steady"]
                          else "Tight, uneven" if e["pre"]["side"] else "Uneven and wide", [e for e in done if e.get("pre")])}


def verify_stats(done, ctl, trade, tstat):
    """The fixed scorecard and the checks that tell us whether the flags have any skill: flags against unflagged stocks, results by week, by time of day,
    by market tone, by headline, the path after the flag (did it spike and give it back) and the next morning's gap."""
    pct = lambda a: round(100 * sum(a) / len(a)) if a else None
    med = lambda v: round(sorted(v)[len(v) // 2], 1) if v else None
    ok_ctl = [e for e in ctl if out_ok(e)]
    rnd = [e for e in ok_ctl if e.get("kind") == "control"]
    near = [e for e in ok_ctl if e.get("kind") == "near"]
    tm = lambda e: ((dt.datetime.fromisoformat(e["ts"]).astimezone(ET).hour * 60 + dt.datetime.fromisoformat(e["ts"]).astimezone(ET).minute) - 570) if e.get("ts") else None
    def week(e):
        d = dt.date.fromisoformat(e["day"])
        return (d - dt.timedelta(days=d.weekday())).isoformat()
    def tstat2(v):
        t = [trade(x) for x in v]
        return {"n": len(v), "avg": round(sum(t) / len(t), 1) if t else None, "win": pct([a > 0 for a in t]), "hit10": pct([(x["out"].get("high") or 0) >= 10 for x in v]),
                "fade": pct([x["out"]["fade"] for x in v])}
    flag_t, rnd_t = tstat2(done), (tstat2(rnd) if rnd else None)
    score = {"rule": "Buy at the flag price, sell at +10% if it gets there, otherwise at the next close, minus the assumed cost.", "cost": COST_PCT, "flags": flag_t,
             "random": rnd_t, "near": tstat2(near) if near else None,
             "edge": round(flag_t["avg"] - rnd_t["avg"], 1) if rnd_t and rnd_t["n"] >= 30 and flag_t["avg"] is not None and rnd_t["avg"] is not None else None}
    wk = {}
    for e in done:
        wk.setdefault(week(e), []).append(e)
    wk_c = {}
    for e in rnd:
        wk_c.setdefault(week(e), []).append(e)
    score["by_week"] = [{"k": k, **tstat2(v), "ctl": (tstat2(wk_c[k])["avg"] if k in wk_c else None)} for k, v in sorted(wk.items())]
    def bucket_time(m):
        return None if m is None else "Pre-market" if m < 0 else "First 30 minutes" if m < 30 else "Rest of morning" if m < 120 else "Midday" if m < 300 else "Last 90 minutes" if m < 390 else "After hours"
    groups = {}
    for e in done:
        b = bucket_time(e.get("mins") if e.get("mins") is not None else tm(e))
        if b:
            groups.setdefault(b, []).append(e)
    order = ["Pre-market", "First 30 minutes", "Rest of morning", "Midday", "Last 90 minutes", "After hours"]
    by_time = [{"k": k, **tstat2(groups[k])} for k in order if k in groups]
    mk = {}
    for e in done:
        iw = (e.get("mkt") or {}).get("IWM")
        if iw is not None:
            mk.setdefault("Small caps up on the day" if iw >= 0 else "Small caps down on the day", []).append(e)
    by_mkt = [{"k": k, **tstat2(v)} for k, v in sorted(mk.items())]
    cats = {}
    for e in done:
        if e.get("cat"):
            cats.setdefault(e["cat"], []).append(e)
    by_cat = [{"k": k, **tstat2(v)} for k, v in sorted(cats.items(), key=lambda kv: -len(kv[1])) if len(v) >= 3][:8]
    pa = [e["out"]["path"] for e in done if e["out"].get("path")]
    reach = [p for p in pa if p["pk"] >= 10]
    path = {"n": len(pa), "reach10": pct([p["pk"] >= 10 for p in pa]), "gave_back": pct([p["rt"] for p in reach]) if reach else None, "n_reach": len(reach),
            "med_peak": med([p["pk"] for p in pa]), "med_min": med([p["pk_min"] for p in pa]), "med_dip": med([p["dd_pre"] for p in pa]), "med_drop": med([p["dd_post"] for p in pa])} if pa else None
    dumped = [e for e in done if (e.get("c") or {}).get("pk") is not None and (e.get("c") or {}).get("pk") >= DUMP_PEAK and ((e.get("c") or {}).get("off") or 0) >= DUMP_OFF]
    peaked = [e for e in done if (e.get("c") or {}).get("pk") is not None and (e.get("c") or {}).get("pk") >= DUMP_PEAK]
    dump = {"n": len(dumped), "of_peaked": len(peaked), "share": pct([e in dumped for e in peaked]) if peaked else None,
            "next_fade": pct([e["out"]["fade"] for e in dumped]) if dumped else None, "next_med": med([e["out"]["close1"] for e in dumped]) if dumped else None}
    gaps = [e["out"]["gap1"] for e in done if e["out"].get("gap1") is not None]
    gap = {"n": len(gaps), "med": med(gaps), "down5": pct([g <= -5 for g in gaps]), "up5": pct([g >= 5 for g in gaps])} if gaps else None
    vs = {}
    for e in done:
        o = e.get("odds")
        if not o or o.get("up") is None or o.get("fade") is None:
            continue
        v = verdict(e.get("stage"), e.get("sess"), o, bool(e.get("dump0")))["v"]
        vs.setdefault(v, []).append(e)
    by_verdict = [{"k": k, **tstat2(vs[k])} for k in ("CANDIDATE", "WAIT", "AVOID") if k in vs]
    return {"by_verdict": by_verdict, "scorecard": score, "by_time": by_time, "by_mkt": by_mkt, "by_cat": by_cat, "path": path, "dump": dump, "gap": gap}


# ---------- who holds the stock, and a better guess ----------
OWN_FILE, OWN_TTL = "ownership.json", 14


def parse_own(info):
    """Yahoo ownership fields -> percentages. Retail is only an estimate: what is left after insiders and institutions."""
    info = info or {}
    def pct(k):
        v = info.get(k)
        return round(v * 100, 1) if isinstance(v, (int, float)) and v == v else None
    ins, inst, short = pct("heldPercentInsiders"), pct("heldPercentInstitutions"), pct("shortPercentOfFloat")
    flt, out = info.get("floatShares"), info.get("sharesOutstanding")
    fr = round(flt / out * 100) if flt and out else None
    if ins is None and inst is None and short is None and fr is None and not flt:
        return None
    ret = round(max(0.0, 100 - ins - inst), 1) if ins is not None and inst is not None else None
    return {"ins": ins, "inst": inst, "ret": ret, "short": short, "fr": fr, "fs": int(flt) if flt else None}


def get_own(tickers, today, max_new=12, budget=45):
    """Ownership for each ticker, cached for 14 days in ownership.json (2 days after a miss). Looks up at most max_new new ones per run."""
    import time
    path = os.path.join(DATA, OWN_FILE)
    cache = load(path, {}) or {}
    d0 = dt.date.fromisoformat(today)
    def stale(e):
        try:
            return (d0 - dt.date.fromisoformat(e["d"])).days >= (2 if e.get("none") else OWN_TTL)
        except Exception:
            return True
    todo = [t for t in dict.fromkeys(tickers) if t not in cache or stale(cache[t])][:max_new]
    if todo:
        try:
            import yfinance as yf
        except Exception as ex:
            print("ownership skipped:", ex)
            todo = []
        t0 = time.monotonic()
        for t in todo:
            if time.monotonic() - t0 > budget:
                break
            try:
                o = parse_own(yf.Ticker(t).info)
            except Exception:
                o = None
            cache[t] = dict(o, d=today) if o else {"d": today, "none": True}
        save(path, cache)
    return {t: {k: v for k, v in cache[t].items() if k != "d"} for t in tickers if t in cache and not cache[t].get("none")}


def held_tickers():
    hd = (load(os.path.join(DATA, "momentum_holds.json"), {}) or {}).get("holdings", [])
    return sorted({h["t"] for h in hd if h.get("t") and not h.get("sold")})


MIN_FLOAT = 300_000              # a float below this is almost always bad data
MAX_TURN = 5000.0                # volume above 50x the float is treated as a bad float, not a real squeeze


def good_float(f, vol=None):
    """Float shares if believable, else None (so the next source is tried)."""
    try:
        f = float(f)
    except (TypeError, ValueError):
        return None
    if f < MIN_FLOAT or (vol and vol / f * 100 > MAX_TURN):
        return None
    return f


def apply_floats(rows, own):
    """Float source order: 1) TradingView  2) Yahoo (floatShares)  3) an estimate: market cap divided by price. fsrc says which one was used."""
    for r in rows:
        vol = r.get("vol")
        tv = good_float(r.get("flt"), vol) if r.get("fsrc") in (None, "tradingview") else r.get("flt")
        if tv:
            r["flt"], r["fsrc"] = tv, r.get("fsrc") or "tradingview"
            continue
        yh = good_float(((own or {}).get(r["t"]) or {}).get("fs"), vol)
        es = good_float(r["mc"] / r["p"], vol) if r.get("mc") and r["p"] > 0 else None
        if yh:
            r["flt"], r["fsrc"] = yh, "yahoo"
        elif es:
            r["flt"], r["fsrc"] = es, "estimate"
        else:
            r["flt"], r["fsrc"] = None, None


def fill_floats(rows, today, sess):
    """For stocks that could be flagged but have no float from TradingView: ask Yahoo (cached for 14 days), then estimate."""
    need = MIN_DOLLAR / 2 if sess in ("pre", "post") else MIN_DOLLAR
    todo = sorted([r for r in rows if not r.get("flt") and (r["rvol"] >= MIN_RVOL or r["chg"] >= 15) and r["vol"] * r["p"] >= need], key=lambda r: -r["rvol"])
    own = {}
    if todo:
        try:
            own = get_own([r["t"] for r in todo], today, max_new=15, budget=40)
        except Exception as ex:
            print("float lookup skipped:", ex)
    apply_floats(rows, own)


def own_points(o, hot=False):
    """Heuristic points from who holds the stock. These are my assumptions, not proven rules: the Track record decides."""
    pts, why = 0.0, []
    if not o:
        return pts, why
    ins, inst, ret, short, fr = o.get("ins"), o.get("inst"), o.get("ret"), o.get("short"), o.get("fr")
    if short is not None and short >= 10:
        p = 1.5 if short >= 30 else 1.0 if short >= 20 else 0.5
        pts += p
        why.append([f"short interest {short:.0f}% of float (squeeze fuel)", p])
    if inst is not None and inst >= 15:
        pts += 0.5
        why.append([f"institutions hold {inst:.0f}% (steadier buyers)", 0.5])
    if ins is not None and ins >= 30:
        pts += 0.5
        why.append([f"insiders hold {ins:.0f}% (tight supply)", 0.5])
    if hot and ins is not None and inst is not None and ins + inst < 15:
        pts -= 1.0
        why.append([f"mostly retail-held (insiders and institutions only {ins + inst:.0f}%): hype can fade fast", -1.0])
    if fr is not None and fr < 40:
        pts += 0.5
        why.append([f"only {fr}% of shares are free float", 0.5])
    return pts, why


def lean_mom(f):
    """Rule-based guess for a flagged stock. Adds points for signs of continuation and subtracts for signs of a fade.
    f: stage, chg, rvol, score, up, down, off, flow, post, own, sq. Returns (points, label, reasons)."""
    pts, why = 0.0, []
    def add(p, t):
        nonlocal pts
        pts += p
        why.append([t, p])
    st, chg = f.get("stage"), f.get("chg") or 0
    stage_pts = {"Early": 2, "Building": 1, "Rebound": 1, "Running": 0, "Extended": -3}.get(st, 0)
    if stage_pts:
        add(stage_pts, f"{st} stage")
    if f.get("post"):
        add(-2, "ran earlier: " + f["post"])
    if st == "Running" and chg >= 100:
        add(-1, "already up 100%+ today")
    if (f.get("rvol") or 0) >= 20:
        add(1, "relative volume 20x or more")
    up, dn, off, fb = f.get("up"), f.get("down"), f.get("off"), f.get("flow")
    if up is not None:
        if up >= 20: add(1.5, f"{up:.0f}% room to the first resistance")
        elif up >= 10: add(1, f"{up:.0f}% room to the first resistance")
        elif up >= 5: add(0.5, f"{up:.0f}% room to the first resistance")
        elif up < 3: add(-1, "resistance is right above the price")
    if dn is not None and dn >= 30:
        add(-1, f"first support is {dn:.0f}% below")
    if off is not None:
        if off <= 3: add(1, "at the day's high")
        elif off <= 8: add(0.5, "near the day's high")
        elif off >= 25: add(-2, f"{off:.0f}% below the day's high")
        elif off >= 15: add(-1, f"{off:.0f}% below the day's high")
    if fb is not None:
        if fb >= 25: add(2, "keeps making highs with steady volume")
        elif fb >= 10: add(1, "trend and volume holding")
        elif fb <= -10: add(-1.5, "price and volume fading")
    p, w = own_points(f.get("own"), hot=chg >= 40)
    pts += p
    why += w
    bu = f.get("burst")
    if bu is not None:
        if bu >= 5: add(1, f"volume surging right now ({bu:.0f}x its normal pace)")
        elif bu <= 0.3 and st != "Extended": add(-1, "volume has dried up in the last 15 minutes")
    bk = f.get("brk")
    if bk:
        if bk.get("ok") is True: add(1.5, f"broke ${bk['lvl']} resistance on steady volume")
        elif bk.get("ok") is False: add(-0.5, f"broke ${bk['lvl']} resistance but volume is fading")
        else: add(0.5, f"broke ${bk['lvl']} resistance (volume not confirmed yet)")
    pm = f.get("pre")
    if pm and pm.get("steady") and pm.get("side"):
        add(1, "steady premarket volume in a tight range")
    if f.get("sq"):
        add(1, "also on the squeeze list")
    sc = f.get("score")
    if sc is not None:
        if sc >= 70: add(1, f"score {sc}")
        elif sc >= 60: add(0.5, f"score {sc}")
        elif sc < 45: add(-1, f"score only {sc}")
    if pts >= 3:
        label = "Leaning up"
    elif pts <= -2:
        label = "Fade risk" if (st == "Extended" or f.get("post") or chg >= 60) else "Leaning down"
    else:
        label = "50/50"
    return round(pts, 1), label, why


def lean_base(f):
    """Same idea for a quiet base. f: score, ratio, rng, chg10, pos, up, down, own, sq."""
    pts, why = 0.0, []
    def add(p, t):
        nonlocal pts
        pts += p
        why.append([t, p])
    sc, ra, rng, c10, pos, up, dn = f.get("score"), f.get("ratio"), f.get("rng"), f.get("chg10"), f.get("pos"), f.get("up"), f.get("down")
    if sc is not None:
        if sc >= 65: add(1.5, f"base score {sc}")
        elif sc >= 55: add(1, f"base score {sc}")
        elif sc < 45: add(-0.5, f"base score only {sc}")
    if ra is not None:
        if ra >= 4: add(1.5, f"volume {ra:.1f}x the early days")
        elif ra >= 2.5: add(1, f"volume {ra:.1f}x the early days")
    if rng is not None and rng <= 12:
        add(1, f"tight {rng:.0f}% range")
    if c10 is not None:
        if c10 < -2: add(-1.5, "price drifting down")
        elif c10 >= 0: add(0.5, "price not falling")
    if pos is not None:
        if pos >= 0.5: add(0.5, "closing in the upper half of the range")
        elif pos < 0.3: add(-0.5, "closing near the bottom of the range")
    if up is not None:
        if up >= 15: add(1.5, f"{up:.0f}% room to the first resistance")
        elif up >= 8: add(1, f"{up:.0f}% room to the first resistance")
        elif up >= 5: add(0.5, f"{up:.0f}% room to the first resistance")
        else: add(-1.5, "resistance is right above the price")
    if dn is not None and dn >= 25:
        add(-1, f"first support is {dn:.0f}% below")
    p, w = own_points(f.get("own"))
    pts += p
    why += w
    if f.get("sq"):
        add(1, "also on the squeeze list")
    label = "Leaning up" if pts >= 3.5 else "Leaning down" if pts <= -1.5 else "50/50"
    return round(pts, 1), label, why


# ---------- support, resistance and a rule-based guess ----------
LV_N = 25          # levels are worked out for the top stocks by score
LV_BARS = "6mo"


def _cluster(levels, tol=0.04):
    """Merge nearby price levels (within 4%). Each level is (price, label); more touches make a level stronger."""
    out = []
    for p, why in sorted(levels):
        if out and p <= out[-1]["p"] * (1 + tol):
            g = out[-1]
            g["n"] += 1
            g["p"] = (g["p"] * (g["n"] - 1) + p) / g["n"]
            if why not in g["why"]:
                g["why"].append(why)
        else:
            out.append({"p": p, "n": 1, "why": [why]})
    return out


def _rnd(p):
    return round(p, 4 if p < 1 else 3 if p < 10 else 2)


def raw_levels(bars, today_iso):
    """Price levels from daily history: swing highs and lows, the prior close and prior day. bars oldest first, with date 'd'."""
    if not bars or len(bars) < 6:
        return None
    k = 2
    hs, ls = [], []
    for i in range(k, len(bars) - k):
        if all(bars[i]["h"] >= bars[j]["h"] for j in range(i - k, i + k + 1)):
            hs.append(bars[i]["h"])
        if all(bars[i]["l"] <= bars[j]["l"] for j in range(i - k, i + k + 1)):
            ls.append(bars[i]["l"])
    prev = bars[-2] if bars[-1].get("d") == today_iso else bars[-1]      # the last completed session
    return {"prev_c": prev["c"], "prev_l": prev["l"], "prev_h": prev["h"], "ph": hs[-12:], "pl": ls[-12:], "hi": max(b["h"] for b in bars), "n": len(bars)}


def _round_up(p, n=3):
    step = 0.05 if p < 0.5 else 0.10 if p < 1 else 0.25 if p < 3 else 0.5 if p < 10 else 1.0
    base = math.floor(p / step + 1e-9) * step
    return [round(base + step * i, 4) for i in range(1, n + 1)]


def make_levels(raw, price, chg, stage, rvol, bias_override=None):
    """Turns the saved history levels into support and resistance for the current price, plus a rule-based guess."""
    sup, res = [], []
    if raw:
        for p in raw["ph"] + [raw["prev_h"]]:
            if p > price * 1.01:
                res.append((p, "earlier high"))
        if raw["hi"] > price * 1.01:
            res.append((raw["hi"], "6-month high"))
        for p in raw["pl"]:
            if p < price * 0.99:
                sup.append((p, "swing low"))
        if raw["prev_c"] < price * 0.99:
            sup.append((raw["prev_c"], "yesterday's close"))
        if raw["prev_l"] < price * 0.99:
            sup.append((raw["prev_l"], "yesterday's low"))
        if chg >= 30 and raw["prev_c"] < price:
            sup.append((raw["prev_c"] + (price - raw["prev_c"]) / 2, "half of today's move"))
    R = [x for x in _cluster(res) if x["p"] <= price * 4][:3]
    S = [x for x in reversed(_cluster(sup)) if x["p"] >= price * 0.2][:3]          # nearest first
    R.sort(key=lambda x: x["p"])
    for p in _round_up(price):                                                       # round numbers fill any gap above
        if len(R) >= 2:
            break
        if all(abs(p / x["p"] - 1) > 0.04 for x in R):
            R.append({"p": p, "n": 1, "why": ["round number"]})
    R = sorted(R, key=lambda x: x["p"])[:3]
    sl = [{"p": _rnd(x["p"]), "why": " and ".join(x["why"]), "n": x["n"]} for x in S]
    rl = [{"p": _rnd(x["p"]), "why": " and ".join(x["why"]), "n": x["n"]} for x in R]
    up = round((rl[0]["p"] / price - 1) * 100, 1) if rl else None          # room to the first resistance
    dn = round((1 - sl[0]["p"] / price) * 100, 1) if sl else None          # distance down to the first support
    risk = stage == "Extended" or chg >= 100 or price < 0.5
    if stage == "Extended" or chg >= 150:
        bias = "Fade risk"
    elif raw and stage in ("Early", "Building") and rvol >= 8 and up is not None and up >= 5:
        bias = "Leaning up"
    else:
        bias = "50/50"
    def fmt(p):
        t = f"{p:.4f}".rstrip("0") if p < 1 else f"{p:.2f}"
        return "$" + (t if "." not in t or len(t.split(".")[1]) >= 2 else f"{p:.2f}")
    parts = []
    if sl:
        parts.append(f"needs to hold {fmt(sl[0]['p'])}")
    if rl:
        parts.append(f"break {fmt(rl[0]['p'])} resistance" + (f", may push {fmt(rl[1]['p'])}" + (f" to {fmt(rl[-1]['p'])}" if len(rl) > 2 else "") if len(rl) > 1 else ""))
    if risk:
        parts.append("high risk" + (" penny" if price < 0.5 else ""))
    if bias_override:
        bias = bias_override
    parts.append({"Leaning up": "momentum leaning up", "Fade risk": "fade risk" + (", already extended" if stage == "Extended" or chg >= 150 else ""), "50/50": "momentum 50/50", "Leaning down": "leaning down"}[bias])
    return {"s": sl, "r": rl, "up": up, "down": dn, "bias": bias, "note": " - ".join(parts)}


# ---------- stocks you bought from the momentum page: keep their price and estimates fresh ----------
def update_held(sess, today, lvc, rows_by_t, own=None):
    """Price, volume and support/resistance estimates for every open stock in momentum_holds.json."""
    hd = (load(os.path.join(DATA, "momentum_holds.json"), {}) or {}).get("holdings", [])
    hts = sorted({h["t"] for h in hd if h.get("t") and not h.get("sold")})
    if not hts:
        return []
    live = {}
    try:
        lr = fetch_universe(sess, hts)
        apply_floats(lr, own)
        live = {r["t"]: r for r in lr}
    except Exception as ex:
        print("held prices skipped:", ex)
    need = [t for t in hts if t not in lvc]
    if need:
        try:
            got = fetch_bars(need, LV_BARS)
        except Exception as ex:
            got = {}
            print("held levels skipped:", ex)
        for t in need:
            lvc[t] = raw_levels(got.get(t), today) or {}
    out = []
    for t in hts:
        r = live.get(t) or rows_by_t.get(t)
        if not r:
            continue
        stage = stage_of(r["chg"], r["rvol"])
        fr0 = rows_by_t.get(t)
        if fr0 is not None and fr0.get("lv"):
            lv = fr0["lv"]                                   # flagged and in the top list: same levels and guess as the main page
        else:
            raw_lv = lvc.get(t) or None
            lv = make_levels(raw_lv, r["p"], r["chg"], stage or "Held", r["rvol"])
            sc0 = None
            if stage:
                flt0, vol0 = r.get("flt"), r.get("vol") or 0
                sc0, _ = score_row(r["chg"], r["rvol"], vol0 / flt0 * 100 if flt0 else None, flt0, vol0 * r["p"])
            pts, label, why = lean_mom({"stage": stage, "chg": r["chg"], "rvol": r["rvol"], "score": sc0, "up": lv["up"], "down": lv["down"],
                                        "own": (own or {}).get(t)})
            lv = make_levels(raw_lv, r["p"], r["chg"], stage or "Held", r["rvol"], label)
            lv["lean"], lv["why"] = pts, why
        fr = rows_by_t.get(t)
        if fr is not None:                                   # flagged this run: same score as the main list (includes the Extended continuation rule)
            sc = fr["score"]
        else:
            flt, vol = r.get("flt"), r.get("vol") or 0
            turn = vol / flt * 100 if flt else None
            sc, _ = score_row(r["chg"], r["rvol"], turn, flt, vol * r["p"])
        out.append({"t": t, "p": round(r["p"], 4), "chg": round(r["chg"], 1), "rvol": round(r["rvol"], 1), "stage": stage, "score": sc, "lv": lv, "own": (own or {}).get(t)})
    return out


def why_not(r, sess):
    """Plain reasons a stock from the pulled lists did not pass the flag rules (empty list = it passes)."""
    out = []
    need = MIN_DOLLAR / 2 if sess in ("pre", "post") else MIN_DOLLAR
    dollar = r["vol"] * r["p"]
    turn = r["vol"] / r["flt"] * 100 if r.get("flt") else None
    if dollar < need:
        out.append(f"Money traded is ${dollar:,.0f}, below the ${need:,.0f} minimum")
    if r["rvol"] < MIN_RVOL and not (turn is not None and turn >= 40 and r["chg"] >= 15):
        out.append(f"Relative volume is {r['rvol']:.1f}x, below the {MIN_RVOL:g}x minimum (the only exception is a float that has already traded 40%+ of itself while the stock is up 15%+)")
    if stage_of(r["chg"], r["rvol"], r.get("copen")) is None:
        if r["chg"] < -2:
            out.append(f"Down {abs(r['chg']):.1f}% from the previous close. Only stocks up 5%+, flat to -2% on 5x volume, or bouncing 20%+ off a gap-down open are followed")
        elif r["chg"] < 5:
            out.append(f"Up only {r['chg']:+.1f}% with {r['rvol']:.1f}x volume. Needs +5% or more, or 5x volume with a move between -2% and +5%")
    return out


def save_why(uni, rows, sess, now, cut):
    """momentum_why.json: for every stock the last run looked at, whether it was flagged and why not. The page's lookup box reads it."""
    rank = {r["t"]: i + 1 for i, r in enumerate(rows)}
    byt = {r["t"]: r for r in rows}
    res = {}
    for u in uni:
        t = u["t"]
        d = {"p": round(u["p"], 4), "chg": round(u["chg"], 1), "rvol": round(u["rvol"], 1), "vol": int(u["vol"]), "dollar": int(u["vol"] * u["p"]),
             "flt": u.get("flt"), "fsrc": u.get("fsrc")}
        if v2 is not None:
            try:
                d["v2why"] = v2.eligibility(u, sess, v2.time_rvol(u["rvol"], sess, now.astimezone(ET)))
            except Exception:
                pass
        if t in byt:
            d.update({"flag": True, "score": byt[t]["score"], "stage": byt[t]["stage"], "rank": rank[t]})
        else:
            d.update({"flag": False, "why": why_not(u, sess) or ["Passed the basic rules but no stage fits right now"]})
        res[t] = d
    save(os.path.join(DATA, "momentum_why.json"), {"asof": now.isoformat(), "session": sess, "n": len(uni), "flagged": len(rows), "top": TOP, "cut": cut,
                                                    "limits": {"min_price": M_MIN_PRICE, "max_price": M_MAX_PRICE, "min_rvol": MIN_RVOL}, "rows": res})


# ---------- main ----------
def main():
    sess = session()
    now = dt.datetime.now(dt.timezone.utc)
    today = now.astimezone(ET).date().isoformat()
    forced = os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch" and os.environ.get("RUN_SOURCE") != "external"
    if sess == "closed" and forced:
        sess = "regular"
    if sess == "regular" and now.astimezone(ET).time() < dt.time(9, 35):
        sess = "pre"                    # the scanner still shows yesterday's price and volume for a few minutes after the open
    uni = fetch_universe(sess)
    cut = {"rvol": round(min(u["rvol"] for u in uni), 1) if uni else None, "n": len(uni)}      # the least relative volume that still made the top-400 list
    try:
        have = {u["t"] for u in uni}
        gl = fetch_universe(sess, gainers=True)
        cut["gain"], cut["gn"] = (round(min(u["chg"] for u in gl), 1) if gl else None), len(gl)  # the smallest gain that still made the top-gainers list
        uni += [u for u in gl if u["t"] not in have]
    except Exception as ex:
        print("gainers list skipped:", ex)
    fill_floats(uni, today, sess)
    rows = evaluate(uni, sess)
    state = roll_day(load(os.path.join(DATA, "momentum_state.json"), {}), today)
    sq = (load(os.path.join(DATA, "squeeze_list.json"), {}) or {}).get("stocks", {})
    seen = state.setdefault("seen", {})
    hist = state.setdefault("hist", {})
    try:
        state["mkt"] = fetch_market(sess) or state.get("mkt")
    except Exception as ex:
        print("market context skipped:", ex)
    try:
        print("control sample logged:", sample_control(uni, rows, sess, now, state))
    except Exception as ex:
        print("control sample skipped:", ex)
    for r in rows:                      # volume pace over the last interval against the stock's normal pace (390 trading minutes a day)
        o = [x for x in (hist.get(r["t"]) or []) if x.get("sess") == sess]
        r["burst"] = None
        if o and r.get("avg"):
            try:
                mins = max((now - dt.datetime.fromisoformat(o[-1]["ts"])).total_seconds() / 60, 1)
                dv = r["vol"] - o[-1]["vol"]
                if dv >= 0 and mins <= 60:
                    r["burst"] = round((dv / mins) / (r["avg"] / 390), 1)
            except Exception:
                pass
    record_hist(rows, hist, sess, now.isoformat())
    peaks = state.setdefault("pk", {})
    for r in rows:
        q = peaks.setdefault(r["t"], {"chg": r["chg"], "p": r["p"]})
        q["chg"], q["p"] = max(q["chg"], r["chg"]), max(q["p"], r["p"])
    apply_continuation(rows, hist, sess, peaks)
    model = load(os.path.join(DATA, "momentum_model.json"), {})
    apply_odds(rows, model, sess)
    bflags = (load(os.path.join(DATA, "base.json"), {}) or {}).get("flags", {})
    alerts = []
    for r in rows:
        s = seen.get(r["t"])
        if s is None:
            seen[r["t"]] = {"ts": now.isoformat(), "p": r["p"], "chg": r["chg"], "rvol": r["rvol"], "turn": r["turn"], "flt": r["flt"],
                            "stage": r["stage"], "score": r["score"], "sess": sess, "alerted": False, "copen": r.get("copen"), "burst": r.get("burst"),
                            "raw": (r.get("cont") or {}).get("raw", r["score"]), "odds": r.get("odds"),
                            "pk0": r.get("pk"), "off0": r.get("off"), "dump0": bool(r.get("dump")), "mins": mins_since_open(now),
                            "spread": spread_pct(r.get("bid"), r.get("ask")), "mkt": state.get("mkt")}
            s = seen[r["t"]]
        ob = hist.get(r["t"]) or []
        s["c"] = {"score": r["score"], "raw": (r.get("cont") or {}).get("raw", r["score"]), "bonus": (r.get("cont") or {}).get("bonus"),
                  "notes": (r.get("cont") or {}).get("notes"), "n": len(ob), "p": r["p"], "hi": max([o["p"] for o in ob] + [r["p"]]),
                  "vol": r["vol"], "chg": r["chg"], "ts": now.isoformat(),
                  "pk": r.get("pk"), "off": r.get("off"), "flow": r.get("flow"), "post": r.get("post"), "prior": r.get("prior")}
        r["first"], r["first_p"], r["first_stage"] = s["ts"], s["p"], s["stage"]
        r["since"] = round((r["p"] / s["p"] - 1) * 100, 1) if s["p"] else None
        r["verdict"] = verdict(r["stage"], sess, r.get("odds"), bool(r.get("dump")), r["since"], r.get("pk"), r.get("off"))
        if r["verdict"]["v"] == "CANDIDATE":
            r["plan"] = verdict_plan(r)
        on_sq = sq.get(r["t"]) if sq.get(r["t"], {}).get("decision") in ("Qualified entry", "Watchlist") else None
        if on_sq:
            r["sq"] = on_sq
        bf = bflags.get(r["t"])
        if bf:
            r["base"] = {"day": bf["day"], "p": bf["p"], "since": round((r["p"] / bf["p"] - 1) * 100, 1) if bf["p"] else None}
        learned = r.get("odds") is not None
        fire = r["verdict"]["v"] == "CANDIDATE" if learned else (r["score"] >= (40 if on_sq else ALERT_SCORE) and r["stage"] != "Extended")     # once the odds exist only Candidates alert
        if not s["alerted"] and fire:
            s["alerted"] = True
            pl = r.get("plan")
            alerts.append({"id": f"mom-{r['t']}-{today}", "t": r["t"], "kind": "momentum",
                           "msg": (f"Also on the squeeze list ({on_sq['decision']}, score {on_sq['score']}). " if on_sq else "") +
                                  (f"Candidate (paper test): {r['chg']:+.0f}% on {r['rvol']:.0f}x volume at ${r['p']:.2f}. Sell near ${pl['target']}, stop ${pl['stop']}. Small size." if pl else
                                   f"Watch: {r['stage']}, {r['chg']:+.0f}% on {r['rvol']:.0f}x volume at ${r['p']:.2f}. Score {r['score']}.") + _odds_txt(r)})
    lvc = state.setdefault("lv", {})
    need = [r["t"] for r in rows[:LV_N] if r["t"] not in lvc]
    if need:
        try:
            got = fetch_bars(need, LV_BARS)
        except Exception as ex:
            got = {}
            print("levels skipped:", ex)
        for t in need:
            lvc[t] = raw_levels(got.get(t), today) or {}
    own = {}
    try:
        own = get_own([r["t"] for r in rows[:LV_N]] + held_tickers(), today)
    except Exception as ex:
        print("ownership skipped:", ex)
    for r in rows:
        r["pre"] = premarket(hist.get(r["t"]))
    bs = state.setdefault("brk", {})
    for r in rows[:LV_N]:
        raw_lv = lvc.get(r["t"]) or None
        lv = make_levels(raw_lv, r["p"], r["chg"], r["stage"], r["rvol"])
        r["own"] = own.get(r["t"])
        hit = update_break(bs, r, lv, vol_ratio(hist.get(r["t"]), sess), now.isoformat()) if raw_lv else None
        hits = (bs.get(r["t"]) or {}).get("hits") or []
        r["brk"] = hits[-1] if hits else None
        s0 = seen[r["t"]]
        s0["lvd"], s0["pre"] = bool(raw_lv), r.get("pre")
        if hit:
            s0.setdefault("brk1", hit)
            if hit["ok"] and r["stage"] != "Extended" and not r.get("post") and s0.get("brk_n", 0) < 2:        # at most 2 break alerts per stock per day
                s0["brk_n"] = s0.get("brk_n", 0) + 1
                alerts.append({"id": f"brk-{r['t']}-{hit['lvl']}-{today}", "t": r["t"], "kind": "momentum",
                               "msg": f"Entry signal: broke ${hit['lvl']} resistance at ${r['p']:.2f} with volume holding. {r['stage']}, score {r['score']}." + _odds_txt(r)})
        pts, label, why = lean_mom({"stage": r["stage"], "chg": r["chg"], "rvol": r["rvol"], "score": r["score"], "up": lv["up"], "down": lv["down"],
                                    "off": r.get("off"), "flow": r.get("flow"), "post": r.get("post"), "own": r["own"], "sq": bool(r.get("sq")),
                                    "brk": r["brk"], "pre": r.get("pre"), "burst": r.get("burst")})
        lv = make_levels(raw_lv, r["p"], r["chg"], r["stage"], r["rvol"], label)
        lv["lean"], lv["why"] = pts, why
        r["lv"] = lv
        s0["c"]["lean"] = pts
        if "bias" not in s0:
            s0["s1"] = lv["s"][0]["p"] if lv["s"] else None
            s0["r1"] = lv["r"][0]["p"] if lv["r"] else None
            s0["bias"] = lv["bias"]
            s0["lean"], s0["own"], s0["prior"] = pts, r["own"], r.get("prior")
    held = update_held(sess, today, lvc, {r["t"]: r for r in rows}, own)
    v2res, sigmodel = {"rows": [], "alerts": [], "signals": [], "info": None}, {}
    if v2 is not None and early_close(now.astimezone(ET).date()):
        v2res["info"] = {"ok": False, "skipped": "early-close day", "asof": now.isoformat()}
    elif v2 is not None and pre_loop_active():
        v2res["info"] = {"ok": False, "skipped": "the pre-breakout loop is running", "asof": now.isoformat()}
        print("V2 left to the pre-breakout loop")
    elif v2 is not None:
        try:
            sigmodel = load(os.path.join(DATA, v2.SIGMODEL_FILE), {})
            snapmodel = load(os.path.join(DATA, v2.SNAPMODEL_FILE), {})
            def _levels_for(ts):
                got = fetch_bars(ts, LV_BARS)
                for t in ts:
                    lvc[t] = raw_levels(got.get(t), today) or {}
            v2res = v2.process(uni, rows, sess, now, state, lvc, _levels_for, sigmodel=sigmodel, snapmodel=snapmodel)
            v2.append_snaps(os.path.join(DATA, v2.SNAP_FILE), v2res.get("snaps") or [])
            if v2res["signals"]:                                           # first WATCH and first ENTRY of the day, logged separately
                sp = os.path.join(DATA, v2.SIG_FILE)
                sl = load(sp, [])
                have_ids = {x["id"] for x in sl}
                save(sp, (sl + [x for x in v2res["signals"] if x["id"] not in have_ids])[-v2.SIG_KEEP:])
            if v2res["info"] and v2res["info"].get("ok"):                  # V2 ran: its WATCH and ENTRY alerts replace the original two alerts
                alerts = [a for a in alerts if not a["id"].startswith(("mom-", "brk-"))] + v2res["alerts"]
            print("V2:", v2res["info"], "| signals logged:", len(v2res["signals"]))
            for d_ in v2res.get("rows") or []:                              # the headline category (news, offering, nothing found) goes into the flag's log entry
                s_ = seen.get(d_["t"])
                c_ = (d_.get("cat") or {}).get("cat") if isinstance(d_.get("cat"), dict) else d_.get("cat")
                if s_ is not None and c_ and not s_.get("cat"):
                    s_["cat"] = c_
        except Exception as ex:
            v2res = {"rows": [], "alerts": [], "signals": [], "info": {"ok": False, "error": str(ex)[:120]}}
            print("v2 skipped:", ex)
    log = load(os.path.join(DATA, "momentum_log.json"), [])
    flags = {r["t"]: {"stage": r["stage"], "score": r["score"], "chg": r["chg"], "rvol": r["rvol"], "since": r["since"]} for r in rows}
    out = {"asof": now.isoformat(), "session": sess, "rows": [{k: v for k, v in r.items() if k not in ("dayhi", "prev", "bid", "ask")} for r in rows[:TOP]], "held": held, "flags": flags, "count": len(rows), "stats": summarize(log),
           "v2rows": v2res["rows"], "v2info": v2res["info"],
           "v2stats": (v2.signal_stats(load(os.path.join(DATA, v2.SIG_FILE), [])) if v2 is not None else None),
           "v2prog": ({"n": sigmodel.get("n", 0), "need": v2.SIG_MIN, "ok": bool(sigmodel.get("ok"))} if v2 is not None else None),
           "v2snap": (v2.snap_progress(load(os.path.join(DATA, v2.SNAPMODEL_FILE), {})) if v2 is not None else None),
           "odds_info": ({"n": model["n"], "up": (model.get("up") or {}).get("base") if model.get("ok_up") else None, "fade": (model.get("fade") or {}).get("base") if model.get("ok_fade") else None} if model.get("ok") else None)}
    save(os.path.join(DATA, "momentum.json"), out)
    try:
        save_why(uni, rows, sess, now, cut)
    except Exception as ex:
        print("why file skipped:", ex)
    save(os.path.join(DATA, "momentum_state.json"), state)
    send_alerts(alerts)
    print(f"flagged {len(rows)} | new alerts {len(alerts)} | session {sess} | top:", [(r['t'], r['score'], r['stage']) for r in rows[:5]])


def path_stats(ts_iso, p, bars):
    """From the flag minute to the end of that day (1-minute bars): the best price reached, when, the worst dip before the best price,
    the drop from the best price to the day's lowest later price, and whether a +10% move was given back by the close."""
    try:
        t0 = dt.datetime.fromisoformat(ts_iso).astimezone(ET)
    except Exception:
        return None
    w = [b for b in bars if b["ts"] >= t0]
    if len(w) < 5 or not p:
        return None
    i = max(range(len(w)), key=lambda k: w[k]["h"])
    pk = (w[i]["h"] / p - 1) * 100
    close = (w[-1]["c"] / p - 1) * 100
    lo_after = min(b["l"] for b in w[i:])
    return {"pk": round(pk, 1), "pk_min": round((w[i]["ts"] - t0).total_seconds() / 60), "dd_pre": round((min(b["l"] for b in w[:i + 1]) / p - 1) * 100, 1),
            "dd_post": round((lo_after / w[i]["h"] - 1) * 100, 1), "close": round(close, 1), "rt": bool(pk >= 10 and close <= 0)}


def fill_control():
    """Outcomes for the unflagged control sample (near misses and random look-alikes), measured exactly like the flags."""
    import yfinance as yf
    path = os.path.join(DATA, CTL_FILE)
    ctl = load(path, [])
    today = dt.datetime.now(ET).date()
    n = 0
    for e in ctl:
        d0 = dt.date.fromisoformat(e["day"])
        if (e.get("out") and e["out"].get("close1") is not None) or d0 >= today or d0 < today - dt.timedelta(days=12) or n >= 120:
            continue
        try:
            h = yf.Ticker(e["t"]).history(start=d0.isoformat(), end=(d0 + dt.timedelta(days=8)).isoformat(), interval="1d", auto_adjust=False)
            h = h.dropna(subset=["Close", "High", "Low"])
            h = h[h.index.map(lambda x: x.date()) >= d0]
            if len(h) < 2 or h.index[1].date() >= today:
                continue
            p = e["p"]
            r = lambda x: round((x / p - 1) * 100, 1)
            hi = max(float(h["High"].iloc[0]), float(h["High"].iloc[1]))
            c1 = float(h["Close"].iloc[1])
            e["out"] = {"close0": r(float(h["Close"].iloc[0])), "close1": r(c1), "high": r(hi), "cont": r(hi) >= CONT_PCT, "fade": r(c1) <= FADE_PCT}
            n += 1
        except Exception as ex:
            print("control outcome failed", e["t"], ex)
    save(path, ctl)
    print("control outcomes filled:", n)
    return ctl


def fill_outcomes():
    """For each flag from an earlier day: what happened afterwards (needs yfinance).
    Needs two COMPLETE daily bars (flag day and the day after). Half-finished or NaN bars are skipped, and older
    records that were saved from such a bar are filled again."""
    import yfinance as yf
    path = os.path.join(DATA, "momentum_log.json")
    log = load(path, [])
    today = dt.datetime.now(ET).date()
    n = 0
    paths = 0
    why = {"waiting": 0, "no_data": 0, "failed": 0}
    shown = 0
    for e in log:
        d_e = dt.date.fromisoformat(e["day"])
        if out_ok(e) or d_e >= today or d_e < today - dt.timedelta(days=12) or n >= 220:
            continue
        try:
            d0 = dt.date.fromisoformat(e["day"])
            h = yf.Ticker(e["t"]).history(start=d0.isoformat(), end=(d0 + dt.timedelta(days=8)).isoformat(), interval="1d", auto_adjust=False)
            h = h.dropna(subset=["Close", "High", "Low"])
            h = h[h.index.map(lambda x: x.date()) >= d0]
            if len(h) < 2 or h.index[1].date() >= today:      # next day not finished yet: try again later
                why["no_data" if len(h) < 2 else "waiting"] += 1
                if shown < 3:
                    shown += 1
                    print("outcome waiting:", e["t"], e["day"], "bars:", [str(i.date()) for i in h.index])
                continue
            p = e["p"]
            hi_rest = max(float(h["High"].iloc[0]), float(h["High"].iloc[1]))
            close0, close1 = float(h["Close"].iloc[0]), float(h["Close"].iloc[1])
            r = lambda x: round((x / p - 1) * 100, 1)
            e["out"] = {"close0": r(close0), "close1": r(close1), "high": r(hi_rest), "cont": r(hi_rest) >= CONT_PCT, "fade": r(close1) <= FADE_PCT}
            e["out"]["gap1"] = round((float(h["Open"].iloc[1]) / close0 - 1) * 100, 1) if close0 else None      # next morning's open against the flag-day close
            e["out"]["lo1"] = r(float(h["Low"].iloc[1]))
            if paths < 120 and e.get("ts") and v2 is not None:
                paths += 1
                try:
                    ps = path_stats(e["ts"], p, v2.default_day_bars(e["t"], d0))
                    if ps:
                        e["out"]["path"] = ps
                except Exception as ex:
                    print("path skipped:", e["t"], str(ex)[:60])
            if e.get("r1"):
                e["out"]["r1_hit"] = float(h["High"].iloc[1]) >= e["r1"]                      # next day reached the first resistance
            if e.get("s1"):
                e["out"]["s1_held"] = float(h["Low"].iloc[1]) >= e["s1"] * 0.98               # next day stayed above the first support (2% leeway)
            n += 1
        except Exception as ex:
            why["failed"] += 1
            print("outcome failed", e["t"], ex)
    print("outcomes not filled:", why, "| records still without a complete outcome:", sum(1 for e in log if not out_ok(e)))
    save(path, log)
    try:
        ctl = fill_control()
    except Exception as ex:
        ctl = []
        print("control outcomes skipped:", ex)
    cur = load(os.path.join(DATA, "momentum.json"), {})
    cur["stats"] = summarize(log, ctl)
    save(os.path.join(DATA, "momentum.json"), cur)
    print("outcomes filled:", n, "| total with outcome:", cur["stats"]["n"])
    if v2 is not None and not pre_loop_active():
        try:
            nn, sigs = v2.fill_signal_outcomes(os.path.join(DATA, v2.SIG_FILE), today)
            m2 = v2.fit_sig_model(sigs)
            save(os.path.join(DATA, v2.SIGMODEL_FILE), m2)
            cur["v2stats"], cur["v2prog"] = v2.signal_stats(sigs), {"n": m2.get("n", 0), "need": v2.SIG_MIN, "ok": bool(m2.get("ok"))}
            save(os.path.join(DATA, "momentum.json"), cur)
            print("V2 signal outcomes filled:", nn, "| resolved signals:", m2.get("n"), "| probabilities shown:", m2.get("ok"))
            ns, snaps = v2.fill_snap_outcomes(os.path.join(DATA, v2.SNAP_FILE), today)
            m3 = v2.fit_snap_model(snaps)
            save(os.path.join(DATA, v2.SNAPMODEL_FILE), m3)
            cur["v2snap"] = v2.snap_progress(m3)
            save(os.path.join(DATA, "momentum.json"), cur)
            print("V2 snapshot outcomes filled:", ns, "| resolved snapshots:", m3.get("n"), "| +3%/-2% model shown:", m3.get("ok"))
        except Exception as ex:
            print("V2 outcomes skipped:", ex)
    try:
        mdl = fit_odds(log)
        save(os.path.join(DATA, "momentum_model.json"), mdl)
        print("odds model:", {k: mdl.get(k) for k in ("n", "ok", "ok_up", "ok_fade", "test_day")}, "| unseen-day AUC up/fade:", (mdl.get("up") or {}).get("auc"), (mdl.get("fade") or {}).get("auc"))
    except Exception as ex:
        print("odds model skipped:", ex)
    try:
        fill_base_outcomes()
    except Exception as ex:
        print("base outcomes failed:", ex)


# ---------- quiet base: flat price for about 10 days while volume builds ----------
B_DAYS = 10                    # days looked at
B_MAX_RANGE = 30.0             # high-to-low range over those days, in percent
B_MIN_RATIO = 1.5              # last 3 days of volume against the first 6 days
B_MIN_DOLLAR = 25_000          # average dollars traded per day
B_MIN_SCORE = 35
B_REPEAT_DAYS = 10             # a stock is logged again only after this many days
B_CONT_PCT, B_FADE_PCT = 20.0, -10.0   # within the next 10 trading days: high 20% above the flag price = continued; close 10% below = faded


def evaluate_base(bars, flt=None):
    """bars: oldest first, each {'h','l','c','v'}. Returns a dict or None. Pure function, no network."""
    w = bars[-B_DAYS:]
    if len(w) < B_DAYS or any(b["l"] <= 0 or b["c"] <= 0 for b in w):
        return None
    lo, hi = min(b["l"] for b in w), max(b["h"] for b in w)
    rng = (hi / lo - 1) * 100
    chg = (w[-1]["c"] / w[0]["c"] - 1) * 100
    last = (w[-1]["c"] / w[-2]["c"] - 1) * 100
    v = [b["v"] for b in w]
    early, late3, late5, early5 = sum(v[:6]) / 6, sum(v[-3:]) / 3, sum(v[-5:]) / 5, sum(v[:5]) / 5
    if early <= 0 or early5 <= 0:
        return None
    ratio = late3 / early
    dollar = sum(v) / len(v) * w[-1]["c"]
    if rng > B_MAX_RANGE or not (-5 <= chg <= 15) or last >= 15 or ratio < B_MIN_RATIO or late5 < 1.2 * early5 or dollar < B_MIN_DOLLAR:
        return None
    pos = (w[-1]["c"] - lo) / (hi - lo) if hi > lo else 0.5
    sc = clamp((B_MAX_RANGE - rng) / (B_MAX_RANGE - 8)) * 30                         # tight range: 8% or less gives 30
    sc += clamp(math.log(ratio / B_MIN_RATIO) / math.log(4 / B_MIN_RATIO)) * 40      # volume build: 4x or more gives 40
    sc += 15 if flt and flt <= 20e6 else 8 if flt and flt <= 50e6 else 0
    sc += 10 if pos >= .5 else 5 if pos >= .3 else 0                                 # closing in the upper part of the range
    sc += 5 if chg >= 0 else 0
    sc = round(sc)
    if sc < B_MIN_SCORE:
        return None
    return {"p": round(w[-1]["c"], 4), "score": sc, "ratio": round(ratio, 1), "rng": round(rng, 1), "chg10": round(chg, 1),
            "dollar": int(dollar), "flt": flt, "pos": round(pos, 2)}


def fetch_base_candidates():
    """TradingView pre-filter: liquid enough, price in range, flat month, volume rising. Returns a few hundred symbols at most."""
    import requests
    cols = ["name", "close", "average_volume_10d_calc", "average_volume_30d_calc", "float_shares_outstanding", "High.1M", "Low.1M", "Perf.1M"]
    body = {"markets": ["america"], "symbols": {"query": {"types": []}, "tickers": []}, "options": {"lang": "en"}, "columns": cols,
            "filter": [{"left": "close", "operation": "in_range", "right": [M_MIN_PRICE, M_MAX_PRICE]},
                       {"left": "exchange", "operation": "in_range", "right": ["NASDAQ", "NYSE", "AMEX"]},
                       {"left": "average_volume_10d_calc", "operation": "egreater", "right": 30000}],
            "sort": {"sortBy": "average_volume_10d_calc", "sortOrder": "desc"}, "range": [0, 1500]}
    r = requests.post("https://scanner.tradingview.com/america/scan", json=body, timeout=60,
                      headers={"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"})
    r.raise_for_status()
    out = []
    for x in r.json().get("data", []):
        d = dict(zip(cols, x["d"]))
        t = str(d["name"])
        a10, a30, perf = d.get("average_volume_10d_calc"), d.get("average_volume_30d_calc"), d.get("Perf.1M")
        if not t.isalpha() or not a10 or not a30 or perf is None or a10 / a30 < 1.15 or not (-25 <= perf <= 40):
            continue
        out.append({"t": t, "flt": d.get("float_shares_outstanding"), "ratio": a10 / a30})
    out.sort(key=lambda z: -z["ratio"])
    return out[:200]


def fetch_bars(tickers, period="2mo"):
    """Daily bars from Yahoo for each ticker, in chunks. Returns {ticker: [bars]}."""
    import yfinance as yf
    res = {}
    for i in range(0, len(tickers), 50):
        chunk = tickers[i:i + 50]
        try:
            df = yf.download(chunk, period=period, interval="1d", group_by="ticker", auto_adjust=False, progress=False, threads=True)
        except Exception as e:
            print("download failed", e)
            continue
        for t in chunk:
            try:
                d = df if len(chunk) == 1 else df[t]
                d = d.dropna(subset=["Close", "High", "Low", "Volume"])
                res[t] = [{"h": float(a), "l": float(b), "c": float(c), "v": float(v), "d": ix.date().isoformat()}
                          for ix, a, b, c, v in zip(d.index, d["High"], d["Low"], d["Close"], d["Volume"])]
            except Exception:
                pass
    return res


def base_stats(log):
    done = [e for e in log if e.get("out")]
    def grp(keyf, src=None):
        g = {}
        for e in (done if src is None else src):
            g.setdefault(keyf(e), []).append(e)
        return sorted([{"k": k, "n": len(v), "cont": round(100 * sum(1 for x in v if x["out"]["cont"]) / len(v)),
                        "fade": round(100 * sum(1 for x in v if x["out"]["fade"]) / len(v)),
                        "med0": round(sorted(x["out"]["close10"] for x in v)[len(v) // 2], 1)} for k, v in g.items()], key=lambda z: str(z["k"]))
    bg = {}
    for e in done:
        if e.get("bias"):
            bg.setdefault(e["bias"], []).append(e)
    pct = lambda a: round(100 * sum(a) / len(a)) if a else None
    by_bias = sorted([{"k": k, "n": len(v), "cont": pct([x["out"]["cont"] for x in v]), "fade": pct([x["out"]["fade"] for x in v]),
                       "r1": pct([x["out"]["r1_hit"] for x in v if "r1_hit" in x["out"]]),
                       "s1": pct([x["out"]["s1_held"] for x in v if "s1_held" in x["out"]])} for k, v in bg.items()], key=lambda z: z["k"])
    return {"n": len(done), "pending": len(log) - len(done), "by_bias": by_bias,
            "by_score": grp(lambda e: "65 and above" if e["score"] >= 65 else "50 to 64" if e["score"] >= 50 else "35 to 49"),
            "by_ratio": grp(lambda e: "4x and above" if e["ratio"] >= 4 else "2.5x to 4x" if e["ratio"] >= 2.5 else "1.5x to 2.5x"),
            "by_lean": grp(lambda e: "3.5 and above" if e["lean"] >= 3.5 else "0 to 3.5" if e["lean"] >= 0 else "below 0", [e for e in done if e.get("lean") is not None])}


def run_base():
    now = dt.datetime.now(dt.timezone.utc)
    today = now.astimezone(ET).date()
    cands = fetch_base_candidates()
    bars = fetch_bars([c["t"] for c in cands], LV_BARS)
    sq = (load(os.path.join(DATA, "squeeze_list.json"), {}) or {}).get("stocks", {})
    logp = os.path.join(DATA, "base_log.json")
    log = load(logp, [])
    rows = []
    ev = {}
    for c in cands:
        b = bars.get(c["t"])
        r = evaluate_base(b, c["flt"]) if b else None
        if r:
            ev[c["t"]] = r
    own = {}
    try:
        own = get_own(sorted(ev, key=lambda t: -ev[t]["score"]), today.isoformat(), max_new=40, budget=240)
    except Exception as ex:
        print("ownership skipped:", ex)
    for c in cands:
        b = bars.get(c["t"])
        r = ev.get(c["t"])
        if not r:
            continue
        r["t"] = c["t"]
        prev = [e for e in log if e["t"] == r["t"] and (today - dt.date.fromisoformat(e["day"])).days < B_REPEAT_DAYS + 4]
        if prev:
            e0 = max(prev, key=lambda e: e["day"])
        else:
            e0 = {"t": r["t"], "day": today.isoformat(), "p": r["p"], "score": r["score"], "ratio": r["ratio"], "rng": r["rng"], "flt": r["flt"]}
            log.append(e0)
        raw = raw_levels(b, today.isoformat())
        lv = make_levels(raw, r["p"], 0, "Base", 0)
        r["own"] = own.get(r["t"])
        on_sq = sq.get(r["t"], {}).get("decision") in ("Qualified entry", "Watchlist")
        pts, label, why = lean_base({"score": r["score"], "ratio": r["ratio"], "rng": r["rng"], "chg10": r["chg10"], "pos": r.get("pos"),
                                     "up": lv["up"], "down": lv["down"], "own": r["own"], "sq": on_sq})
        if raw:
            lv = make_levels(raw, r["p"], 0, "Base", 0, label)
        lv["lean"], lv["why"] = pts, why
        r["lv"] = lv
        if "bias" not in e0 and raw:
            e0["s1"] = lv["s"][0]["p"] if lv["s"] else None
            e0["r1"] = lv["r"][0]["p"] if lv["r"] else None
            e0["bias"] = lv["bias"]
            e0["lean"], e0["own"] = pts, r["own"]
        r["first_day"], r["first_p"] = e0["day"], e0["p"]
        r["since"] = round((r["p"] / e0["p"] - 1) * 100, 1) if e0["p"] else None
        if sq.get(r["t"], {}).get("decision") in ("Qualified entry", "Watchlist"):
            r["sq"] = sq[r["t"]]
        rows.append(r)
    rows.sort(key=lambda r: -r["score"])
    save(logp, log[-KEEP_EVENTS:])
    save(os.path.join(DATA, "base.json"), {"asof": now.isoformat(), "rows": rows[:TOP], "count": len(rows),
         "flags": {r["t"]: {"day": r["first_day"], "p": r["first_p"], "score": r["score"]} for r in rows}, "stats": base_stats(log)})
    print(f"base: {len(cands)} candidates | bars for {len(bars)} | flagged {len(rows)} | top:", [(r["t"], r["score"]) for r in rows[:5]])


def fill_base_outcomes(bars_fn=None):
    """For flags at least 10 trading days old: did the stock reach +20% or close 10% lower?"""
    path = os.path.join(DATA, "base_log.json")
    log = load(path, [])
    today = dt.datetime.now(ET).date()
    todo = [e for e in log if not e.get("out") and (today - dt.date.fromisoformat(e["day"])).days >= 15][:60]
    if todo:
        got = (bars_fn or fetch_bars_after)(todo)
        for e in todo:
            b = got.get(e["t"])
            if not b or len(b) < 11:
                continue
            p = e["p"]
            hi, c10 = max(x["h"] for x in b[1:11]), b[10]["c"]
            r = lambda x: round((x / p - 1) * 100, 1)
            e["out"] = {"high": r(hi), "close10": r(c10), "cont": r(hi) >= B_CONT_PCT, "fade": r(c10) <= B_FADE_PCT}
            if e.get("r1"):
                e["out"]["r1_hit"] = hi >= e["r1"]                                      # reached the first resistance within 10 trading days
            if e.get("s1"):
                e["out"]["s1_held"] = min(x["l"] for x in b[1:11]) >= e["s1"] * 0.98     # stayed above the first support (2% leeway)
        save(path, log)
    cur = load(os.path.join(DATA, "base.json"), {})
    if cur:
        cur["stats"] = base_stats(log)
        save(os.path.join(DATA, "base.json"), cur)
    print("base outcomes filled:", sum(1 for e in todo if e.get("out")), "| with outcome:", base_stats(log)["n"])


def fetch_base_after(events):
    import yfinance as yf
    res = {}
    for e in events:
        try:
            d0 = dt.date.fromisoformat(e["day"])
            h = yf.Ticker(e["t"]).history(start=d0.isoformat(), end=(d0 + dt.timedelta(days=24)).isoformat(), interval="1d", auto_adjust=False)
            h = h[h.index.map(lambda x: x.date()) >= d0]
            res[e["t"]] = [{"h": float(a), "l": float(b), "c": float(c), "v": float(v)} for a, b, c, v in zip(h["High"], h["Low"], h["Close"], h["Volume"])]
        except Exception as ex:
            print("base outcome failed", e["t"], ex)
    return res


fetch_bars_after = fetch_base_after


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"gate": gate, "outcomes": fill_outcomes, "base": run_base}.get(cmd, main)()

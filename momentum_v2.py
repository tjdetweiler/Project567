"""Momentum watch V2: the pre-breakout screener layer.

It runs next to the original momentum watch and never changes its data. It reads the same universe, then for a short list of
stocks it fetches today's one-minute bars to work out volume acceleration, VWAP, higher lows, resistance breaks and so on.
WATCH and ENTRY signals are logged separately in momentum_signals.json, and their outcomes (15, 30, 60 minutes, next day,
best and worst move) are filled in later. Probabilities are shown only after enough finished signals and a passed
out-of-sample test.

Limits of the free hosting: the script runs about every 15 minutes (or whatever the outside scheduler sends), so it cannot
check every 5-15 seconds. It looks back over the completed one-minute bars instead, so a break is found with its true time
but can be reported up to one run late.
"""
import datetime as dt
import json
import math
import os
import re
import time
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")

V2_MIN_PRICE, V2_MAX_PRICE = 0.20, 10.0
V2_MIN_DOLLAR, V2_MIN_DOLLAR_X = 150_000, 75_000       # regular session / pre-market and after-hours
V2_RVOL, V2_TURN, V2_GAIN = 3.0, 15.0, 5.0              # time-adjusted RVOL, or float turnover with a gain
V2_MIN_TURN = 5.0                                       # percent of the float that must have traded today (Dec 28: flat near-$10 trust-like stocks never moved)
V2_LAST_SIGNAL = dt.time(14, 30)                        # no new Watch/Entry in the regular session after this (10 of 27 early signals came after 2 PM and had no time to work)
V2_N = 25                                               # stocks that get one-minute bars each run
V2_WATCH_SCORE, V2_ENTRY_SCORE = 65, 75
V2_BREAK = 0.005                                        # a break is 0.5% above resistance (the worked example in the spec)
V2_ACC_ENTRY, V2_D5_ENTRY = 1.5, 50_000                 # volume acceleration and 5-minute dollar volume needed for an entry
V2_SPREAD_MAX = 2.0
V2_ENTRY_MAX = 2                                        # entry alerts per stock per day
V2_ENTRY_WINDOW = 45                                    # minutes a confirmed break stays a valid entry
V2_FAIL_COOLDOWN = 30                                   # minutes without an entry after a failed break
SIG_FILE, SIGMODEL_FILE = "momentum_signals.json", "momentum_sigmodel.json"
SIG_MIN = 300                                           # resolved signals needed before learned probabilities are shown
SIG_KEEP = 6000
STAGES = ("PRE-BREAKOUT", "EARLY", "RUNNING", "EXTENDED", "REBOUND")


# ---------- small helpers ----------
def _clean(o):
    if isinstance(o, float):
        return o if o == o and o not in (float("inf"), float("-inf")) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def _load(path, default):
    try:
        return json.load(open(path))
    except Exception:
        return default


def _save(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    json.dump(_clean(obj), open(path, "w"), separators=(",", ":"))


def _clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


SESSION_HOOK = None                                     # momentum.py sets this to its holiday-aware session(); the weekday-only clock below is the fallback


def clock_sess(now_et):
    if SESSION_HOOK is not None:
        try:
            return SESSION_HOOK(now_et)
        except Exception:
            pass
    if now_et.weekday() >= 5:
        return "closed"
    t = now_et.time()
    if dt.time(4, 0) <= t < dt.time(9, 30):
        return "pre"
    if dt.time(9, 30) <= t < dt.time(16, 0):
        return "regular"
    if dt.time(16, 0) <= t < dt.time(20, 0):
        return "post"
    return "closed"


# ---------- time-adjusted relative volume, stages, eligibility ----------
_CURVE = [(0, 0.0), (15, 0.08), (30, 0.14), (60, 0.22), (120, 0.34), (180, 0.44), (240, 0.54), (300, 0.66), (360, 0.84), (390, 1.0)]


def day_fraction(minutes):
    """Share of a normal regular-session volume traded after this many minutes since 9:30 (a typical U-shaped day)."""
    if minutes >= 390:
        return 1.0
    for (a, fa), (b, fb) in zip(_CURVE, _CURVE[1:]):
        if minutes <= b:
            return fa + (fb - fa) * (max(minutes, a) - a) / (b - a)
    return 1.0


def time_rvol(rvol, sess, now_et):
    """Relative volume adjusted for how much of the day has passed. Pre-market and after-hours already use that session's own volume."""
    if sess != "regular":
        return rvol
    m = now_et.hour * 60 + now_et.minute - 570
    return rvol / max(day_fraction(m), 0.08)


def stage2(chg, rvt, copen=None):
    if chg < 0 and copen is not None and copen >= 15:
        return "REBOUND"                                   # recovering from below the previous close
    if chg > 60:
        return "EXTENDED"
    if chg >= 25:
        return "RUNNING"
    if chg >= 10:
        return "EARLY"
    if chg >= -2 and rvt >= 5:
        return "PRE-BREAKOUT"
    if chg >= 5:
        return "EARLY"                                     # a 5-10% gain on lighter volume still counts as early
    return None


def verified_float(u):
    return u.get("flt") if u.get("fsrc") in ("tradingview", "yahoo") and u.get("flt") else None


def eligibility(u, sess, rvt):
    """Reasons a stock fails the V2 filters (empty list = it passes)."""
    out = []
    if not (V2_MIN_PRICE <= u["p"] <= V2_MAX_PRICE):
        out.append(f"Price ${u['p']:.3f} is outside $0.20 to $10")
    need = V2_MIN_DOLLAR_X if sess in ("pre", "post") else V2_MIN_DOLLAR
    dollar = u["vol"] * u["p"]
    if dollar < need:
        out.append(f"Money traded is ${dollar:,.0f}, below the ${need:,.0f} minimum")
    fl = verified_float(u)
    turn = u["vol"] / fl * 100 if fl else None
    if not (rvt >= V2_RVOL or (turn is not None and turn >= V2_TURN and u["chg"] >= V2_GAIN)):
        out.append(f"Time-adjusted relative volume is {rvt:.1f}x, below 3x, and the float has not traded 15%+ of itself with a 5%+ gain")
    if stage2(u["chg"], rvt, u.get("copen")) is None:
        out.append(f"No stage fits a move of {u['chg']:+.1f}% with {rvt:.1f}x volume")
    if fl is None:
        out.append("Float is not verified, so float turnover cannot be judged (trust-like and thinly documented stocks are left out)")
    elif turn is not None and turn < V2_MIN_TURN:
        out.append(f"Float turnover is {turn:.1f}%, below the {V2_MIN_TURN:.0f}% minimum (too little of the float is trading)")
    return out


# ---------- one-minute bars ----------
def sess_of(ts):
    t = ts.time()
    return "pre" if t < dt.time(9, 30) else "regular" if t < dt.time(16, 0) else "post"


def parse_bars(df, now_utc):
    """A pandas frame of 1-minute bars (Open High Low Close Volume) into a list of completed bars, oldest first."""
    out = []
    if df is None or len(df) == 0:
        return out
    for ts, o, h, l, c, v in zip(df.index, df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]):
        try:
            if any(x != x for x in (o, h, l, c, v)):
                continue
            t = ts.to_pydatetime()
            if t.tzinfo is None:
                t = t.replace(tzinfo=ET)
            if t + dt.timedelta(minutes=1) > now_utc:
                continue                                   # the minute that is still running
            out.append({"ts": t.astimezone(ET), "o": float(o), "h": float(h), "l": float(l), "c": float(c), "v": float(v)})
        except Exception:
            continue
    out.sort(key=lambda b: b["ts"])
    return out


def _mean(a):
    return sum(a) / len(a) if a else 0.0


def swing_highs(tb, k=2):
    """Swing highs on 5-minute buckets (the newest k buckets are not confirmed yet)."""
    bk = {}
    for b in tb:
        key = b["ts"].replace(second=0, microsecond=0, minute=(b["ts"].minute // 5) * 5)
        bk[key] = max(bk.get(key, 0.0), b["h"])
    hs = [bk[x] for x in sorted(bk)]
    return [hs[i] for i in range(k, len(hs) - k) if all(hs[i] >= hs[j] for j in range(i - k, i + k + 1))]


def bar_features(bars, now_et):
    """Everything the score and the signals need from today's completed one-minute bars. None if there are too few."""
    cs = clock_sess(now_et)
    tb = [b for b in bars if b["ts"].date() == now_et.date()]
    cb = [b for b in tb if sess_of(b["ts"]) == cs]
    if len(cb) < 5:
        return None
    last = cb[-1]
    price = last["c"]
    vols = [b["v"] for b in cb]
    sv = sum(vols)
    vwap = sum((b["h"] + b["l"] + b["c"]) / 3 * b["v"] for b in cb) / sv if sv > 0 else None
    hi = max(b["h"] for b in cb)
    f = {"cs": cs, "n": len(cb), "price": price, "age": (now_et - (last["ts"] + dt.timedelta(minutes=1))).total_seconds() / 60,
         "last_end": (last["ts"] + dt.timedelta(minutes=1)).isoformat(), "vwap": vwap, "hi": hi, "off": (hi - price) / hi * 100 if hi else 0.0,
         "day_hi": max(b["h"] for b in tb), "d5": sum(b["c"] * b["v"] for b in cb[-5:])}
    f["acc5"] = _mean(vols[-5:]) / _mean(vols[-20:-5]) if len(cb) >= 20 and _mean(vols[-20:-5]) > 0 else None
    f["acc1"] = vols[-1] / _mean(vols[-16:-1]) if len(cb) >= 16 and _mean(vols[-16:-1]) > 0 else None
    if len(cb) >= 15:
        l1, l2, l3 = min(b["l"] for b in cb[-15:-10]), min(b["l"] for b in cb[-10:-5]), min(b["l"] for b in cb[-5:])
        f["hl"] = bool(l1 < l2 < l3)                        # higher lows over the last three 5-minute blocks
    else:
        f["hl"] = None
    f["rng10"] = (max(b["h"] for b in cb[-10:]) / min(b["l"] for b in cb[-10:]) - 1) * 100 if len(cb) >= 10 else None
    f["falling"] = bool(len(cb) >= 6 and price < cb[-6]["c"] * 0.995)
    f["last_down"] = bool(last["c"] < last["o"])
    pm = [b["h"] for b in tb if sess_of(b["ts"]) == "pre"]
    f["pm_high"] = max(pm) if pm and cs != "pre" else None
    f["swings"] = swing_highs(tb)
    f["cb"] = cb
    return f


# ---------- resistance and breakouts ----------
def resistance_candidates(raw, f):
    c = []
    if raw:
        c += [(p, "earlier high") for p in (raw.get("ph") or [])]
        if raw.get("prev_h"):
            c.append((raw["prev_h"], "yesterday's high"))
        if raw.get("prev_c"):
            c.append((raw["prev_c"], "yesterday's close"))
        if raw.get("hi"):
            c.append((raw["hi"], "6-month high"))
    if f:
        if f.get("pm_high"):
            c.append((f["pm_high"], "pre-market high"))
        c += [(s, "intraday swing high") for s in f.get("swings") or []]
    return c


def pick_resistance(price, cands):
    above = [(p, s) for p, s in cands if p > price * 1.001]
    if not above:
        return None
    p, _ = min(above)
    srcs = sorted({s for q, s in above if abs(q / p - 1) <= 0.015})
    return {"p": round(p, 4), "src": " and ".join(srcs)[:70]}


def scan_break(cb, R, after_end=None):
    """First completed one-minute bar that closed 0.5% above R without dipping back under it during the minute.
    Volume (acceleration against the 15 bars before it, 5-minute dollar volume) and VWAP are judged on that bar.
    A later close back under R makes it a failed breakout."""
    trig = R * (1 + V2_BREAK)
    for i in range(1, len(cb)):
        b = cb[i]
        end = b["ts"] + dt.timedelta(minutes=1)
        if after_end is not None and end <= after_end:
            continue
        if b["c"] >= trig and b["l"] >= R * 0.999:
            pre = [x["v"] for x in cb[max(0, i - 15):i]]
            acc1 = b["v"] / _mean(pre) if i >= 15 and _mean(pre) > 0 else None
            d5 = sum(x["c"] * x["v"] for x in cb[max(0, i - 4):i + 1])
            sv = sum(x["v"] for x in cb[:i + 1])
            vw = sum((x["h"] + x["l"] + x["c"]) / 3 * x["v"] for x in cb[:i + 1]) / sv if sv > 0 else None
            bo = {"R": R, "ts": b["ts"].isoformat(), "end": end.isoformat(), "p": b["c"], "acc1": round(acc1, 2) if acc1 is not None else None,
                  "d5": int(d5), "vol_ok": bool(acc1 is not None and acc1 >= V2_ACC_ENTRY and d5 >= V2_D5_ENTRY),
                  "vwap_ok": bool(vw is not None and b["c"] >= vw), "failed": False, "fail_ts": None}
            for x in cb[i + 1:]:
                if x["c"] < R * 0.999:
                    bo["failed"], bo["fail_ts"] = True, (x["ts"] + dt.timedelta(minutes=1)).isoformat()
                    break
            return bo
    return None


def recheck_failed(bo, cb):
    """An earlier break can fail on a later run: a completed bar after it closes back under the level."""
    if not bo or bo.get("failed"):
        return bo
    end = dt.datetime.fromisoformat(bo["end"])
    for x in cb:
        if x["ts"] >= end and x["c"] < bo["R"] * 0.999:
            bo["failed"], bo["fail_ts"] = True, (x["ts"] + dt.timedelta(minutes=1)).isoformat()
            break
    return bo


# ---------- catalyst (headline keywords) ----------
_CATS = [
    ("Reverse split", True, ["reverse split", "reverse stock split"]),
    ("Offering/dilution", True, ["public offering", "registered direct", "private placement", "offering", "at-the-market", "dilution", "convertible", "warrants"]),
    ("FDA/regulatory", False, ["fda", "clinical", "phase 1", "phase 2", "phase 3", "510(k)", "orphan drug", "fast track", "clearance", "approval", "approved"]),
    ("Earnings", False, ["earnings", "quarter", "q1", "q2", "q3", "q4", "revenue", "guidance", "results"]),
    ("Contract/partnership", False, ["contract", "partnership", "agreement", "collaboration", "awarded", "purchase order", "distribution", "license"]),
    ("Positive material news", False, ["acquire", "acquisition", "merger", "uplist", "patent", "record", "launch", "expands", "breakthrough"]),
]


def _news_item(n):
    try:
        c = n.get("content")
        if isinstance(c, dict):
            title, ts = c.get("title"), c.get("pubDate")
            t = dt.datetime.fromisoformat(str(ts).replace("Z", "+00:00")) if ts else None
        else:
            title, ts = n.get("title"), n.get("providerPublishTime")
            t = dt.datetime.fromtimestamp(float(ts), dt.timezone.utc) if ts else None
        return (title or ""), t
    except Exception:
        return "", None


def classify_news(items, now_utc):
    """Headline keywords, last 72 hours. A rough label, so negative ones are shown as warnings and nothing is assumed bullish."""
    best = None
    for n in items or []:
        title, t = _news_item(n)
        if not title or t is None or (now_utc - t).total_seconds() > 72 * 3600:
            continue
        low = title.lower()
        for ci, (cat, neg, kws) in enumerate(_CATS):
            if any(re.search(r"\b" + re.escape(k) + r"\b", low) for k in kws):
                if best is None or ci < best[0] or (ci == best[0] and t > best[3]):
                    best = (ci, cat, neg, t, title)
                break
    if best is None:
        return {"cat": "No identifiable catalyst", "neg": False, "title": None, "ts": None}
    return {"cat": best[1], "neg": best[2], "title": best[4][:140], "ts": best[3].isoformat()}


# ---------- score (0-100) ----------
def score2(c):
    """c: stage, rvt, acc5, hl, vwap_above (True/False/None), off, consol, turn (verified float only), spread, d5, falling,
    failed_recent, spike, neg. Returns (score, parts, penalties, missing)."""
    miss = []
    a = c.get("acc5")
    if a is None:
        A = 0
        miss.append("volume acceleration (needs 20 one-minute bars)")
    else:
        A = 25 if a >= 3 else 20 if a >= 2 else 15 if a >= 1.5 else 5 if a >= 1 else 0
    rv = c["rvt"]
    B = 20 if rv >= 10 else 16 if rv >= 7 else 12 if rv >= 5 else 7 if rv >= 3 else 0
    C = 0
    if c.get("hl") is None:
        miss.append("higher lows (needs 15 bars)")
    elif c["hl"]:
        C += 5
    if c.get("vwap_above") is None:
        miss.append("VWAP")
    elif c["vwap_above"]:
        C += 5
    if c.get("off") is not None and c["off"] <= 3:
        C += 5
    if c.get("consol"):
        C += 5
    D = {"PRE-BREAKOUT": 15, "EARLY": 12, "RUNNING": 5, "EXTENDED": 0, "REBOUND": 5}.get(c["stage"], 0)
    t = c.get("turn")
    if t is None:
        E = 0
        miss.append("verified float")
    else:
        E = 4 if 5 <= t < 15 else 7 if 15 <= t < 30 else 10 if 30 <= t <= 80 else 5 if t > 80 else 0
    F = 0
    sp = c.get("spread")
    if sp is None:
        miss.append("spread")
    elif sp <= 1:
        F += 5
    if c.get("d5") is not None and c["d5"] >= 100_000:
        F += 5
    pens = []
    off = c.get("off")
    if off is not None and off > 10:
        pens.append(["more than 10% below the session high", -20])
    elif off is not None and off > 5:
        pens.append(["more than 5% below the session high", -10])
    if a is not None and a < 0.7:
        pens.append(["recent volume pace below 0.7x", -15])
    if c.get("failed_recent"):
        pens.append(["failed resistance breakout", -15])
    if c.get("vwap_above") is False and c.get("falling"):
        pens.append(["below VWAP and falling", -15])
    if c.get("spike"):
        pens.append(["earlier intraday spike above 60%", -10])
    if c.get("neg"):
        pens.append(["negative dilution or financing news", -20])
    base = A + B + C + D + E + F
    score = round(_clamp(base + sum(p for _, p in pens), 0, 100))        # penalties are stored as negative numbers
    return score, {"A": A, "B": B, "C": C, "D": D, "E": E, "F": F}, pens, miss


# ---------- the signal decision ----------
def _age_min(iso, now_et):
    return (now_et - dt.datetime.fromisoformat(iso)).total_seconds() / 60


def decide(c):
    """Returns (signal, reason). Signals: ENTRY, WATCH, FAILED, NONE. The five cases of the volume-confirmation rule are applied in order."""
    now_et, bo, st = c["now_et"], c.get("bo"), c["st"]
    if bo and bo.get("failed") and bo.get("fail_ts") and _age_min(bo["fail_ts"], now_et) <= 60:
        return "FAILED", f"Broke ${bo['R']:.4g} and fell back below it. No entry until a new setup forms"
    if c.get("sp"):
        return "NONE", "Strong volume with a falling price: possible selling pressure, no entry"
    if bo and not bo.get("failed") and _age_min(bo["end"], now_et) <= V2_ENTRY_WINDOW:
        why = None
        if c.get("sess") == "regular" and now_et.time() >= V2_LAST_SIGNAL:
            why = "Breakout confirmed but it is after 2:30 PM ET (no new entries late in the day)"
        elif not bo["vol_ok"]:
            a, d = bo.get("acc1"), bo.get("d5") or 0
            why = f"Breakout without enough volume (acceleration {a if a is not None else 'unknown'}x, needs 1.5x; 5-minute dollars ${d:,.0f}, needs $50,000)"
        elif not bo["vwap_ok"] or c.get("vwap_above") is False:
            why = "Breakout but the price is below VWAP"
        elif c["score"] < V2_ENTRY_SCORE:
            why = f"Breakout confirmed but the score is {c['score']} (entry needs {V2_ENTRY_SCORE})"
        elif c["stage"] == "EXTENDED":
            why = "Breakout confirmed but the stock is extended (no automatic entry)"
        elif c.get("stale"):
            why = "Breakout confirmed but the quote is stale"
        elif c.get("spread") is not None and c["spread"] > V2_SPREAD_MAX:
            why = f"Breakout confirmed but the spread is {c['spread']:.1f}% (limit 2%)"
        elif c.get("neg"):
            why = "Breakout confirmed but the latest news is negative (offering or reverse split)"
        elif st.get("fail_ts") and _age_min(st["fail_ts"], now_et) < V2_FAIL_COOLDOWN:
            why = "Breakout confirmed but an earlier break failed less than 30 minutes ago"
        elif st.get("e_n", 0) >= V2_ENTRY_MAX and st.get("e_end") != bo["end"]:
            why = "Breakout confirmed but this stock already had 2 entry alerts today"
        if why is None:
            return "ENTRY", "Broke resistance, held, volume and VWAP confirmed"
        if not bo["vol_ok"]:
            reason = why
        else:
            return "NONE", why
    else:
        reason = None
    if c["score"] < V2_WATCH_SCORE:
        return "NONE", reason or f"Score {c['score']}, WATCH needs {V2_WATCH_SCORE}"
    if c.get("sess") == "regular" and now_et.time() >= V2_LAST_SIGNAL:
        return "NONE", reason or "After 2:30 PM ET no new WATCH is started (too little time left to work)"
    if c["stage"] not in ("PRE-BREAKOUT", "EARLY"):
        return "NONE", reason or f"Stage {c['stage']}: WATCH needs PRE-BREAKOUT or EARLY"
    d = c.get("dist_r")
    if d is None:
        return "NONE", reason or "No resistance found above the price"
    if not (-V2_BREAK * 100 < d <= 5):
        return "NONE", reason or f"Price is {d:.1f}% below resistance, WATCH needs 5% or less"
    if c.get("acc5") is not None and c["acc5"] < 0.7:
        return "NONE", reason or "Volume is fading"
    if st.get("fail_ts") and _age_min(st["fail_ts"], now_et) <= 60:
        return "NONE", reason or "A breakout failed in the last hour"
    if c.get("stale") or c.get("nobars"):
        return "NONE", reason or "No fresh one-minute bars"
    return "WATCH", "Close to resistance with steady volume. WATCH is not a buy signal"


# ---------- learned probabilities (from the signal log only) ----------
def sig_feats(d):
    """Inputs known at signal time. A missing value is None and is filled with the training average."""
    def lg(x, lo=0.1):
        return math.log10(max(x, lo)) if x is not None else None
    return [lg(d.get("rvt"), 1), lg(d.get("acc5")), (min(max(d["vwd"], -10), 10) / 5) if d.get("vwd") is not None else None,
            (min(max(d["rd"], 0), 10) / 5) if d.get("rd") is not None else None, (min(max(d["off"], 0), 30) / 10) if d.get("off") is not None else None,
            math.log10(1 + min(d["turn"], 5000)) if d.get("turn") is not None else None, min(max(d.get("chg") or 0, -20), 150) / 50,
            1.0 if d.get("stage") == "PRE-BREAKOUT" else 0.0, 1.0 if d.get("stage") == "EARLY" else 0.0, 1.0 if d.get("kind") == "ENTRY" else 0.0,
            1.0 if d.get("sess") == "regular" else 0.0]


def _sig(z):
    return 1 / (1 + math.exp(-max(min(z, 30), -30)))


def fit_logit(X, y, lam=0.02, iters=400, lr=0.5):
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


def auc(y, s):
    pos = [a for a, v in zip(s, y) if v]
    neg = [a for a, v in zip(s, y) if not v]
    if not pos or not neg:
        return None
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


TARGETS = {"up10_60": lambda o: o.get("hit10"), "dn5_60": lambda o: o.get("hit5"), "up20_nd": lambda o: o.get("up20")}


def _stdz(rows):
    X = [sig_feats(s) for s in rows]
    k = len(X[0])
    mu = [(_mean([x[j] for x in X if x[j] is not None]) if any(x[j] is not None for x in X) else 0.0) for j in range(k)]
    X = [[(x[j] if x[j] is not None else mu[j]) for j in range(k)] for x in X]
    sd = [max(_mean([(x[j] - mu[j]) ** 2 for x in X]) ** 0.5, 1e-6) for j in range(k)]
    return [[(x[j] - mu[j]) / sd[j] for j in range(k)] for x in X], mu, sd


def _apply_std(s, mu, sd):
    f = sig_feats(s)
    return [((f[j] if f[j] is not None else mu[j]) - mu[j]) / sd[j] for j in range(len(f))]


def fit_sig_model(sigs):
    """Chronological split: fit on the older 70% of days, test on the newest days. A target is shown only if it beats the plain base rate
    on the unseen days (AUC 0.55 or better and a lower Brier score). Needs SIG_MIN resolved signals."""
    rows = [s for s in sigs if (s.get("out") or {}).get("full60") and s.get("out", {}).get("up20") is not None]
    rows.sort(key=lambda s: s["ts"])
    info = {"asof": dt.datetime.now(ET).isoformat(), "n": len(rows), "need": SIG_MIN, "ok": False}
    if len(rows) < SIG_MIN:
        return info
    days = sorted({s["day"] for s in rows})
    cut_day = days[max(int(len(days) * 0.7) - 1, 0)]
    train = [s for s in rows if s["day"] <= cut_day]
    test = [s for s in rows if s["day"] > cut_day]
    hold = len(test) >= 60 and len(train) >= 150
    Xa, mu, sd = _stdz(rows)
    if hold:
        Xt, mut, sdt = _stdz(train)
        Xte = [_apply_std(s, mut, sdt) for s in test]
    for name, fn in TARGETS.items():
        y = [1 if fn(s["out"]) else 0 for s in rows]
        res = {"base": round(100 * sum(y) / len(y), 1), "auc": None, "ok": not hold}
        if hold:
            ytr = [1 if fn(s["out"]) else 0 for s in train]
            yte = [1 if fn(s["out"]) else 0 for s in test]
            w0, b0 = fit_logit(Xt, ytr)
            pr = [_sig(b0 + sum(w * x for w, x in zip(w0, row))) for row in Xte]
            a = auc(yte, pr)
            br_m = _mean([(p - v) ** 2 for p, v in zip(pr, yte)])
            br_b = _mean([(sum(ytr) / len(ytr) - v) ** 2 for v in yte])
            res["auc"] = round(a, 2) if a is not None else None
            res["ok"] = bool(a is not None and a >= 0.55 and br_m < br_b)
        w, b = fit_logit(Xa, y)
        res.update({"w": [round(v, 4) for v in w], "b": round(b, 4)})
        info[name] = res
    info.update({"mu": mu, "sd": sd, "ok": any(info[k]["ok"] for k in TARGETS)})
    return info


def apply_sig_model(model, d):
    if not model or not model.get("ok") or d.get("sig") not in ("WATCH", "ENTRY"):
        return None
    z = _apply_std(d, model["mu"], model["sd"])
    out = {}
    for name in TARGETS:
        m = model.get(name)
        if m and m.get("ok"):
            out[name] = int(min(max(round(100 * _sig(m["b"] + sum(w * x for w, x in zip(m["w"], z)))), 2), 98))
    return out or None


# ---------- outcomes of logged signals ----------
TP_UP, TP_DN = 3.0, 2.0                  # tradable label: +3% before -2% within an hour (the median best gain of a signal is under 1%, so +10% was too big a target)


def first_hit(w, p, up=TP_UP, dn=TP_DN):
    """'up' if the high reaches +up% before the low reaches -dn% (a bar that touches both counts as down: the worst case), 'down', or None."""
    for b in w:
        u, d = b["h"] >= p * (1 + up / 100), b["l"] <= p * (1 - dn / 100)
        if u or d:
            return "down" if d else "up"
    return None


def signal_outcome(sg, bars, daily):
    """bars: all one-minute bars of the signal day; daily: daily bars starting on the signal day. Measured from the price and time
    at which the signal was seen. Returns None until the next trading day is finished."""
    end = dt.datetime.fromisoformat(sg["seen_end"])
    p = sg["p_seen"]
    after = [b for b in bars if b["ts"] >= end]
    if len(after) < 3 or len(daily) < 2:
        return None
    w = [b for b in after if b["ts"] < end + dt.timedelta(minutes=60)]
    full60 = bool(w and w[-1]["ts"] >= end + dt.timedelta(minutes=54))

    def at(m):
        x = [b for b in after if b["ts"] < end + dt.timedelta(minutes=m)]
        return round((x[-1]["c"] / p - 1) * 100, 1) if x and x[-1]["ts"] >= end + dt.timedelta(minutes=m - 6) else None

    mfe = (max(b["h"] for b in w) / p - 1) * 100
    mae = (min(b["l"] for b in w) / p - 1) * 100
    first = None
    for b in w:
        u, d = b["h"] >= p * 1.10, b["l"] <= p * 0.95
        if u or d:
            first = "both" if (u and d) else "up" if u else "down"
            break
    day_hi = max(b["h"] for b in after)
    d1 = daily[1]
    return {"p15": at(15), "p30": at(30), "p60": at(60), "mfe": round(mfe, 1), "mae": round(mae, 1), "hit10": bool(mfe >= 10), "hit5": bool(mae <= -5),
            "first": first, "full60": full60, "tp3": first_hit(w, p) == "up", "c0": round((daily[0]["c"] / p - 1) * 100, 1), "c1": round((d1["c"] / p - 1) * 100, 1), "h1": round((max(day_hi, d1["h"]) / p - 1) * 100, 1),
            "up20": bool(max(day_hi, d1["h"]) / p - 1 >= 0.20)}


def default_day_bars(t, d):
    import yfinance as yf
    df = yf.Ticker(t).history(start=d.isoformat(), end=(d + dt.timedelta(days=1)).isoformat(), interval="1m", prepost=True, auto_adjust=False)
    return parse_bars(df, dt.datetime.now(dt.timezone.utc))


def default_daily(t, d):
    import yfinance as yf
    h = yf.Ticker(t).history(start=d.isoformat(), end=(d + dt.timedelta(days=8)).isoformat(), interval="1d", auto_adjust=False)
    h = h.dropna(subset=["Close", "High", "Low"])
    return [{"d": x.date(), "h": float(a), "l": float(b), "c": float(c)} for x, a, b, c in zip(h.index, h["High"], h["Low"], h["Close"]) if x.date() >= d]


def fill_signal_outcomes(path, today, bars_fn=None, daily_fn=None, max_n=80):
    """Adds the outcome to logged signals from earlier days. One-minute data exists for about a week, so older ones are marked unavailable."""
    bars_fn, daily_fn = bars_fn or default_day_bars, daily_fn or default_daily
    sigs = _load(path, [])
    n = 0
    for sg in sigs:
        if sg.get("out"):
            continue
        d = dt.date.fromisoformat(sg["day"])
        if d >= today:
            continue
        if (today - d).days > 6:
            sg["out"] = {"na": True}
            continue
        if n >= max_n:
            break
        try:
            bars, daily = bars_fn(sg["t"], d), daily_fn(sg["t"], d)
            if len(daily) < 2 or daily[1]["d"] >= today:
                continue
            o = signal_outcome(sg, bars, daily)
            if o:
                sg["out"] = o
                n += 1
        except Exception as ex:
            print("signal outcome failed", sg.get("t"), ex)
    _save(path, sigs[-SIG_KEEP:])
    return n, sigs


# ---------- snapshot log: every shortlisted stock, every 15 minutes, with its own result ----------
# Watch and Entry signals are rare (about 2 a day), so learning from them alone takes months. A snapshot of every shortlisted stock every
# 15 minutes gives hundreds of labeled examples a day. Watch and Entry become inputs of the model, not the only things it can learn from.
SNAP_FILE, SNAPMODEL_FILE = "momentum_snaps.json", "momentum_snapmodel.json"
SNAP_KEEP, SNAP_MIN, SNAP_EVERY, SNAP_LAST = 20000, 1500, 15, dt.time(15, 0)


def make_snaps(rows, now_et, state):
    """One snapshot per shortlisted stock per 15 minutes, regular session only and not after 3:00 PM (an hour of results is needed)."""
    if now_et.time() < dt.time(9, 45) or now_et.time() >= SNAP_LAST:
        return []
    last = state.setdefault("snap", {})
    out = []
    for r in rows:
        if r.get("sess") != "regular" or not r.get("asof") or r.get("acc5") is None or r.get("p") is None:
            continue
        seen = dt.datetime.fromisoformat(r["asof"])
        if _age_min(seen.isoformat(), now_et) > 6:
            continue
        prev = last.get(r["t"])
        if prev and (seen - dt.datetime.fromisoformat(prev)).total_seconds() < SNAP_EVERY * 60:
            continue
        last[r["t"]] = seen.isoformat()
        out.append({"id": f"{r['t']}-{seen.strftime('%Y-%m-%dT%H%M')}", "t": r["t"], "day": seen.date().isoformat(), "seen_end": seen.isoformat(), "p_seen": r["p"],
                    "chg": r.get("chg"), "rvt": r.get("rvt"), "acc5": r.get("acc5"), "vwd": r.get("vwd"), "rd": r.get("rd"), "off": r.get("off"), "turn": r.get("turn"),
                    "stage": r.get("stage"), "score": r.get("score"), "kind": r.get("sig") if r.get("sig") in ("WATCH", "ENTRY") else "NONE", "sess": "regular"})
    return out


def append_snaps(path, new):
    if not new:
        return 0
    cur = _load(path, [])
    have = {x["id"] for x in cur}
    add = [x for x in new if x["id"] not in have]
    _save(path, (cur + add)[-SNAP_KEEP:])
    return len(add)


def snap_progress(m):
    m = m or {}
    t = m.get("tp3") or {}
    return {"n": m.get("n", 0), "need": SNAP_MIN, "ok": bool(m.get("ok")), "auc": t.get("auc"), "auc_new": t.get("auc_new_stocks"), "base": t.get("base"), "top10": t.get("top10"), "label": "+3% before -2% in an hour", "by_kind": m.get("by_kind")}


def snap_outcome(sn, bars):
    end = dt.datetime.fromisoformat(sn["seen_end"])
    p = sn["p_seen"]
    w = [b for b in bars if end <= b["ts"] < end + dt.timedelta(minutes=60)]
    if len(w) < 3:
        return None
    full60 = bool(w[-1]["ts"] >= end + dt.timedelta(minutes=54))
    mfe = (max(b["h"] for b in w) / p - 1) * 100
    mae = (min(b["l"] for b in w) / p - 1) * 100
    return {"full60": full60, "mfe": round(mfe, 1), "mae": round(mae, 1), "p60": round((w[-1]["c"] / p - 1) * 100, 1), "tp3": first_hit(w, p) == "up", "dn2": bool(mae <= -TP_DN), "up5": bool(mfe >= 5)}


def fill_snap_outcomes(path, today, bars_fn=None, max_pairs=60):
    """Fills results for snapshots from earlier days, one Yahoo request per stock and day. One-minute data only goes back about a week."""
    bars_fn = bars_fn or default_day_bars
    snaps = _load(path, [])
    todo = {}
    for sn in snaps:
        if sn.get("out"):
            continue
        d = dt.date.fromisoformat(sn["day"])
        if d >= today:
            continue
        if (today - d).days > 6:
            sn["out"] = {"na": True}
            continue
        todo.setdefault((sn["t"], d), []).append(sn)
    n = 0
    for (t, d), group in list(todo.items())[:max_pairs]:
        try:
            bars = bars_fn(t, d)
        except Exception as ex:
            print("snapshot bars failed", t, ex)
            continue
        for sn in group:
            o = snap_outcome(sn, bars) if bars else {"na": True}
            if o:
                sn["out"] = o
                n += 1
    _save(path, snaps[-SNAP_KEEP:])
    return n, snaps


def fit_snap_model(snaps):
    """+3% before -2% within an hour, learned from snapshots. Chronological split by day; shown only if it beats the base rate on newer days."""
    rows = [s for s in snaps if (s.get("out") or {}).get("full60")]
    rows.sort(key=lambda s: s["seen_end"])
    info = {"asof": dt.datetime.now(ET).isoformat(), "n": len(rows), "need": SNAP_MIN, "ok": False}
    kinds = {}
    for k in ("ENTRY", "WATCH", "NONE"):                    # do Watch and Entry snapshots do better than shortlisted stocks without a signal? (the pre-breakout version of the unflagged comparison)
        g = [x for x in rows if x.get("kind") == k]
        if g:
            kinds[k] = {"n": len(g), "tp3": round(100 * sum(1 for x in g if x["out"]["tp3"]) / len(g), 1), "dn2": round(100 * sum(1 for x in g if x["out"].get("dn2")) / len(g), 1)}
    info["by_kind"] = kinds
    if len(rows) < SNAP_MIN:
        return info
    days = sorted({s["day"] for s in rows})
    if len(days) < 4:
        info["note"] = "needs at least 4 days"
        return info
    cut_day = days[max(int(len(days) * 0.7) - 1, 0)]
    train, test = [s for s in rows if s["day"] <= cut_day], [s for s in rows if s["day"] > cut_day]
    if len(test) < 150 or len(train) < 600:
        return info
    y = lambda rs: [1 if s["out"]["tp3"] else 0 for s in rs]
    Xt, mut, sdt = _stdz(train)
    w0, b0 = fit_logit(Xt, y(train))
    pr = [_sig(b0 + sum(w * x for w, x in zip(w0, _apply_std(s, mut, sdt)))) for s in test]
    yte, ytr = y(test), y(train)
    a = auc(yte, pr)
    br_m = _mean([(p - v) ** 2 for p, v in zip(pr, yte)])
    br_b = _mean([(sum(ytr) / len(ytr) - v) ** 2 for v in yte])
    seen = {s["t"] for s in train}
    newt = [(p, v) for p, v, s in zip(pr, yte, test) if s["t"] not in seen]            # stocks the model never trained on
    a_new = auc([v for _, v in newt], [p for p, _ in newt]) if len(newt) >= 100 else None
    top = sorted(range(len(pr)), key=lambda i: -pr[i])[:max(1, len(pr) // 10)]
    Xa, mu, sd = _stdz(rows)
    w, b = fit_logit(Xa, y(rows))
    info.update({"tp3": {"base": round(100 * sum(y(rows)) / len(rows), 1), "test_base": round(100 * sum(yte) / len(yte), 1), "auc": round(a, 2) if a is not None else None,
                         "auc_new_stocks": round(a_new, 2) if a_new is not None else None, "top10": round(100 * sum(yte[i] for i in top) / len(top), 1), "n_test": len(test),
                         "w": [round(v, 4) for v in w], "b": round(b, 4)},
                 "mu": mu, "sd": sd})
    info["ok"] = bool(a is not None and a >= 0.55 and br_m < br_b)
    return info


def apply_snap_model(model, d):
    if not model or not model.get("ok") or not model.get("tp3"):
        return None
    m = model["tp3"]
    z = _apply_std(dict(d, kind=d.get("sig") if d.get("sig") in ("WATCH", "ENTRY") else "NONE", sess="regular"), model["mu"], model["sd"])
    return {"tp3": int(min(max(round(100 * _sig(m["b"] + sum(w * x for w, x in zip(m["w"], z)))), 2), 98)), "base": m["base"]}


def signal_stats(sigs):
    """Per signal type: how many, how many finished, and the share that reached +10% / -5% within an hour or +20% by the next day."""
    res = {}
    for kind in ("WATCH", "ENTRY"):
        a = [s for s in sigs if s.get("kind") == kind]
        r = [s for s in a if (s.get("out") or {}).get("full60")]
        pct = lambda f: round(100 * sum(1 for s in r if f(s["out"])) / len(r)) if r else None
        med = lambda k: sorted(s["out"][k] for s in r if s["out"].get(k) is not None)
        m = lambda k: (lambda v: round(v[len(v) // 2], 1) if v else None)(med(k))
        both = [s for s in r if s["out"].get("first") in ("up", "down")]
        res[kind] = {"n": len(a), "done": len(r), "up10": pct(lambda o: o["hit10"]), "dn5": pct(lambda o: o["hit5"]), "up20": pct(lambda o: o["up20"]),
                     "mfe": m("mfe"), "mae": m("mae"), "p60": m("p60"), "c1": m("c1"),
                     "up_first": round(100 * sum(1 for s in both if s["out"]["first"] == "up") / len(both)) if both else None}
    return res


# ---------- default data sources ----------
def default_bars(t, now_utc):
    import yfinance as yf
    df = yf.Ticker(t).history(period="1d", interval="1m", prepost=True, auto_adjust=False)
    return parse_bars(df, now_utc)


def default_news(t):
    import yfinance as yf
    return yf.Ticker(t).news or []


def spread_pct(u):
    b, a = u.get("bid"), u.get("ask")
    try:
        b, a = float(b), float(a)
    except (TypeError, ValueError):
        return None
    return round((a - b) / ((a + b) / 2) * 100, 2) if b > 0 and a >= b else None


# ---------- the run ----------
def process(uni, rows, sess, now, state, lvc, levels_fn, bars_fn=None, news_fn=None, sigmodel=None, budget_s=150, prefetch=None, snapmodel=None):
    """Runs V2 for this run. Returns {"rows", "alerts", "signals", "info"}. Never changes the original rows."""
    bars_fn, news_fn = bars_fn or default_bars, news_fn or default_news
    t0 = time.time()
    now_et = now.astimezone(ET)
    res = {"rows": [], "alerts": [], "signals": [], "snaps": [], "info": {"ok": False, "asof": now.isoformat(), "session": sess}}
    if clock_sess(now_et) != sess or sess == "closed":
        res["info"]["skipped"] = "the scanner data is not live for this session yet"
        return res
    today = now_et.date().isoformat()
    v2s, newsc = state.setdefault("v2", {}), state.setdefault("news", {})
    v1 = {r["t"]: r for r in rows}
    elig = []
    for u in uni:
        rvt = time_rvol(u["rvol"], sess, now_et)
        if eligibility(u, sess, rvt):
            continue
        stg = stage2(u["chg"], rvt, u.get("copen"))
        fl = verified_float(u)
        turn = u["vol"] / fl * 100 if fl else None
        pr = (50 if stg in ("PRE-BREAKOUT", "EARLY") else 0) + min(rvt, 30) + min(turn or 0, 100) / 10
        elig.append((pr, u, rvt, stg, turn))
    elig.sort(key=lambda x: -x[0])
    active = {t for t, s in v2s.items() if s.get("sig") in ("WATCH", "ENTRY")}
    short = elig[:V2_N] + [e for e in elig[V2_N:] if e[1]["t"] in active][:10]
    res["info"].update({"eligible": len(elig), "shortlist": len(short), "bars": 0})
    if prefetch:                                           # lets the caller fetch all the one-minute bars in one batched request
        try:
            prefetch([e[1]["t"] for e in short])
        except Exception as ex:
            print("v2 prefetch skipped:", ex)
    need = [e[1]["t"] for e in short if e[1]["t"] not in lvc]
    if need:
        try:
            levels_fn(need)
        except Exception as ex:
            print("v2 levels skipped:", ex)
    out_rows = []
    news_calls = 0
    for pr, u, rvt, stg, turn in short:
        t = u["t"]
        st = v2s.setdefault(t, {})
        bars = None
        if time.time() - t0 < budget_s:
            try:
                bars = bars_fn(t, now)
            except Exception as ex:
                print("v2 bars skipped", t, ex)
        f = bar_features(bars, now_et) if bars else None
        if f:
            res["info"]["bars"] += 1
        prev_close = u["p"] / (1 + u["chg"] / 100) if u["chg"] > -99 else None
        price, chg = u["p"], u["chg"]
        if f and f["age"] <= 10 and prev_close:
            price, chg = f["price"], (f["price"] / prev_close - 1) * 100
        stg = stage2(chg, rvt, u.get("copen")) or stg
        stale = bool(f and f["age"] > (5 if sess == "regular" else 10))
        cands = resistance_candidates(lvc.get(t) or None, f)
        R_now = pick_resistance(price, cands)
        trk = st.get("R")
        if trk and trk["p"] * 0.999 <= price < trk["p"] * (1 + V2_BREAK):
            R_now = trk                           # just above the level but not yet a confirmed close 0.5% over it: keep tracking this level, do not jump to the next one
        bo = st.get("bo")
        cb = f["cb"] if f else []
        if f:
            bo = recheck_failed(bo, cb)
            tracked = st.get("R")
            R0 = tracked["p"] if tracked else (pick_resistance(cb[max(0, len(cb) - 17)]["c"], cands) or {}).get("p")
            if R0:
                new = scan_break(cb, R0, after_end=dt.datetime.fromisoformat(bo["end"]) if bo else None)
                if new:
                    bo = new
            if bo and bo.get("failed") and bo.get("fail_ts"):
                st["fail_ts"] = bo["fail_ts"]
            if R_now:
                st["R"] = R_now
        st["bo"] = bo
        dist_r = (R_now["p"] / price - 1) * 100 if R_now else None
        vwap_above = (price >= f["vwap"]) if f and f.get("vwap") else None
        consol = bool(f and f.get("rng10") is not None and f["rng10"] <= 3 and dist_r is not None and 0 < dist_r <= 5)
        sp = bool(f and f.get("acc1") is not None and f["acc1"] >= V2_ACC_ENTRY and f["last_down"] and f["falling"])
        cat = None
        if t in newsc and (now - dt.datetime.fromisoformat(newsc[t]["at"])).total_seconds() < 1800:
            cat = newsc[t]
        elif news_calls < 20 and time.time() - t0 < budget_s + 60:
            news_calls += 1
            try:
                cat = dict(classify_news(news_fn(t), now), at=now.isoformat())
            except Exception as ex:
                print("v2 news skipped", t, ex)
            if cat:
                newsc[t] = cat
        pk = ((f["day_hi"] / prev_close - 1) * 100) if f and prev_close else None
        spread = spread_pct(u)
        ctx = {"stage": stg, "rvt": rvt, "acc5": f.get("acc5") if f else None, "hl": f.get("hl") if f else None, "vwap_above": vwap_above,
               "off": f["off"] if f else None, "consol": consol, "turn": turn, "spread": spread, "d5": f["d5"] if f else None,
               "falling": bool(f and f["falling"]),
               "failed_recent": bool(st.get("fail_ts") and _age_min(st["fail_ts"], now_et) <= 90),
               "spike": bool(pk is not None and pk >= 60 and pk - chg >= 10), "neg": bool(cat and cat.get("neg"))}
        score, parts, pens, miss = score2(ctx)
        if not f:
            miss = ["one-minute bars"] + miss
        sig, why = decide({"now_et": now_et, "bo": bo, "st": st, "sp": sp, "score": score, "stage": stg, "stale": stale, "nobars": not f, "spread": spread,
                           "neg": ctx["neg"], "vwap_above": vwap_above, "dist_r": dist_r, "acc5": ctx["acc5"], "sess": sess})
        warn = []
        if turn is None and u.get("flt"):
            warn.append("float is an estimate, not verified")
        elif not u.get("flt"):
            warn.append("float unknown")
        if cat and cat.get("neg"):
            warn.append("negative news: " + cat["cat"].lower())
        if sp:
            warn.append("possible selling pressure")
        if stale:
            warn.append("stale quote")
        if not f:
            warn.append("no one-minute bars this run")
        st["sig"] = sig
        v1r = v1.get(t)
        d = {"t": t, "p": round(price, 4), "chg": round(chg, 1), "rvol": round(u["rvol"], 1), "rvt": round(rvt, 1), "turn": round(turn) if turn is not None else None,
             "flt": u.get("flt"), "fsrc": u.get("fsrc"), "dollar": int(u["vol"] * price), "stage": stg, "score": score, "sig": sig, "why": why,
             "R": R_now, "rd": round(dist_r, 1) if dist_r is not None else None, "off": round(f["off"], 1) if f else None,
             "acc5": round(f["acc5"], 2) if f and f.get("acc5") is not None else None, "acc1": round(f["acc1"], 2) if f and f.get("acc1") is not None else None,
             "vwap": round(f["vwap"], 4) if f and f.get("vwap") else None, "vwd": round((price / f["vwap"] - 1) * 100, 1) if f and f.get("vwap") else None,
             "spread": spread, "d5": int(f["d5"]) if f else None, "cat": cat, "warn": warn, "parts": parts, "pens": pens, "miss": miss,
             "hl": f.get("hl") if f else None, "bo": bo, "asof": f["last_end"] if f else None, "sess": sess,
             "v1": ({"score": v1r["score"], "stage": v1r["stage"], "odds": v1r.get("odds"), "lv": v1r.get("lv"), "since": v1r.get("since"), "sq": v1r.get("sq"),
                     "brk": v1r.get("brk"), "own": v1r.get("own")} if v1r else None)}
        d["probs"] = apply_sig_model(sigmodel, dict(d, kind="ENTRY" if sig == "ENTRY" else "WATCH", turn=turn))
        d["snap"] = apply_snap_model(snapmodel, d)
        out_rows.append(d)
        # signals and alerts
        seen_end = f["last_end"] if f else now.isoformat()
        base_sg = {"t": t, "day": today, "ts": now.isoformat(), "p_seen": round(price, 4), "seen_end": seen_end, "chg": round(chg, 1), "rvol": round(u["rvol"], 1),
                   "rvt": round(rvt, 1), "acc5": d["acc5"], "acc1": d["acc1"], "vwd": d["vwd"], "rd": d["rd"], "off": d["off"], "turn": d["turn"],
                   "spread": spread, "d5": d["d5"], "stage": stg, "score": score, "v1score": v1r["score"] if v1r else None,
                   "cat": (cat or {}).get("cat"), "warn": warn, "sess": sess, "R": R_now["p"] if R_now else None, "out": None}
        if sig == "WATCH" and not st.get("w_logged"):
            st["w_logged"] = True
            res["signals"].append(dict(base_sg, id=f"{t}-{today}-WATCH", kind="WATCH"))
            res["alerts"].append({"id": f"w2-{t}-{today}", "t": t, "kind": "momentum",
                                  "msg": f"WATCH: ${price:.2f}, {dist_r:.1f}% below ${R_now['p']:.4g} resistance ({R_now['src']}). {stg}, score {score}"
                                         + (f", volume {d['acc5']}x" if d["acc5"] is not None else "") + ". WATCH is not a buy signal."})
        if sig == "ENTRY":
            if not st.get("e_logged"):
                st["e_logged"] = True
                res["signals"].append(dict(base_sg, id=f"{t}-{today}-ENTRY", kind="ENTRY", bo={"R": bo["R"], "p": bo["p"], "end": bo["end"], "acc1": bo["acc1"], "d5": bo["d5"]},
                                           slip=round((price / bo["p"] - 1) * 100, 1)))
            if st.get("e_end") != bo["end"] and st.get("e_n", 0) < V2_ENTRY_MAX:
                st["e_n"], st["e_end"] = st.get("e_n", 0) + 1, bo["end"]
                tt = dt.datetime.fromisoformat(bo["ts"]).strftime("%H:%M")
                res["alerts"].append({"id": f"e2-{t}-{bo['end']}", "t": t, "kind": "momentum",
                                      "msg": f"ENTRY: broke ${bo['R']:.4g} at {tt} ET (now ${price:.2f}). Volume {bo['acc1']}x, {stg}, score {score}."})
    # ordering: valid ENTRY, WATCH nearest breakout, highest early-momentum score, the rest
    def key(d):
        g = 0 if d["sig"] == "ENTRY" else 1 if d["sig"] == "WATCH" else 2 if d["stage"] in ("PRE-BREAKOUT", "EARLY") else 3
        return (g, d["rd"] if g == 1 and d["rd"] is not None else 0, -d["score"])
    out_rows.sort(key=key)
    res["rows"] = out_rows
    try:
        res["snaps"] = make_snaps(out_rows, now_et, state)
    except Exception as ex:
        print("v2 snapshots skipped:", ex)
    res["info"].update({"ok": res["info"]["bars"] > 0, "entry": sum(1 for d in out_rows if d["sig"] == "ENTRY"), "watch": sum(1 for d in out_rows if d["sig"] == "WATCH"),
                        "secs": round(time.time() - t0)})
    return res

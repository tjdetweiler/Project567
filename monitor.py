"""Holdings monitor. Runs about every 15 minutes while the US market is open.

Reads holdings.json (written by the page) from the private data repo, looks up current prices, writes quotes.json
(prices and alerts) back to the private repo, and sends browser push notifications.

python monitor.py gate   decides whether to run at all (standard library only, so it is quick)
python monitor.py        does the work"""
import datetime as dt, json, os, sys
from zoneinfo import ZoneInfo

DATA = os.environ.get("DATA_DIR", "data")
ET = ZoneInfo("America/New_York")
MOVE15 = 0.05          # alert when the price moves 5% or more in 15 minutes
DAYMOVE = 0.10         # alert when the price is 10% or more away from yesterday's close
VOLX = 4.0             # alert when the last 15 minutes trade 4x the normal volume for 15 minutes
MIN_VOL15 = 50_000     # ...and at least this many shares
CHARGE_PCT = 0.25 + 0.25 * 0.18 + 0.2   # 0.25% fee, 18% GST on that fee, 0.2% brokerage (edit to match your broker)
PLUS = 0.10            # reminder when a holding is up 10% from your buy price
DEFAULT_COOLDOWN = 60  # minutes before the same alert can repeat
LABEL = {"stop": "Stop loss reached", "target": "Take profit reached", "move15_up": "Sudden rise", "move15_down": "Sudden drop",
         "day_up": "Big move up today", "day_down": "Big move down today", "volume": "Volume surge", "plus10": "Up 10%"}
COOLDOWN = {"day_up": 480, "day_down": 480, "plus10": 480}


def load(path, default):
    try:
        return json.load(open(path))
    except Exception:
        return default


def save(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    json.dump(obj, open(path, "w"), separators=(",", ":"))


def market_open(now=None):
    n = (now or dt.datetime.now(dt.timezone.utc)).astimezone(ET)
    return n.weekday() < 5 and dt.time(9, 30) <= n.time() < dt.time(16, 0)


def open_holdings():
    main = [h for h in load(os.path.join(DATA, "holdings.json"), {}).get("holdings", []) if h.get("t")]
    have = {h["t"] for h in main}
    # stocks bought from the momentum page are kept in their own file so the two pages never overwrite each other
    extra = [h for h in load(os.path.join(DATA, "momentum_holds.json"), {}).get("holdings", []) if h.get("t") and not h.get("sold") and h["t"] not in have]
    return main + extra


def gate():
    forced = os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch" and os.environ.get("RUN_SOURCE") != "external"   # manual test runs ignore market hours
    hold = open_holdings()
    run = bool(hold) and (market_open() or forced)
    line = f"run={'true' if run else 'false'}"
    if os.environ.get("GITHUB_OUTPUT"):
        open(os.environ["GITHUB_OUTPUT"], "a").write(line + "\n")
    print(line, "| market open:", market_open(), "| holdings:", len(hold), "| manual run:", forced)


# ---------- prices ----------
def quote_from_bars(daily, mins, today, now):
    """daily: {"d": [date strings], "c": [...], "v": [...]}; mins: [(datetime, close, volume)] for today."""
    if not mins or not daily or len(daily["c"]) < 2:
        return None
    last = daily["d"][-1] == today.isoformat()
    prev = daily["c"][-2] if last else daily["c"][-1]
    hist_v = [v for d, v in zip(daily["d"], daily["v"]) if d != today.isoformat()][-20:]
    avgvol = sum(hist_v) / len(hist_v) if hist_v else None
    price = mins[-1][1]
    cut = mins[-1][0] - dt.timedelta(minutes=15)
    older = [b for b in mins if b[0] <= cut]
    p15 = older[-1][1] if older else mins[0][1]
    vol15 = sum(b[2] for b in mins if b[0] > cut)
    norm15 = avgvol / 26 if avgvol else None
    return {"price": round(price, 4), "prev": round(prev, 4), "chg_day": round(price / prev - 1, 4) if prev else None,
            "chg15": round(price / p15 - 1, 4) if p15 else None, "vol15": int(vol15),
            "vol15x": round(vol15 / norm15, 2) if norm15 else None, "bar": mins[-1][0].isoformat()}


def fetch(tickers):
    import yfinance as yf
    out = {}
    d1 = yf.download(tickers, period="3mo", interval="1d", group_by="ticker", auto_adjust=False, progress=False, threads=True)
    m1 = yf.download(tickers, period="1d", interval="1m", group_by="ticker", auto_adjust=False, progress=False, threads=True)
    today, now = dt.datetime.now(ET).date(), dt.datetime.now(dt.timezone.utc)
    for t in tickers:
        try:
            a = (d1[t] if len(tickers) > 1 else d1).dropna()
            b = (m1[t] if len(tickers) > 1 else m1).dropna()
            daily = {"d": [i.date().isoformat() for i in a.index], "c": [float(x) for x in a["Close"]], "v": [float(x) for x in a["Volume"]]}
            mins = [(i.to_pydatetime(), float(r.Close), float(r.Volume)) for i, r in b.iterrows()]
            q = quote_from_bars(daily, mins, today, now)
            if q:
                out[t] = q
        except Exception as e:
            print("no quote for", t, e)
    return out


# ---------- alerts ----------
def px(p):
    return f"${p:.3f}" if p < 1 else f"${p:.2f}"


def recover_shares(h, p):
    """Shares to sell now to get back the original cost plus charges, or None if a partial sale cannot do it."""
    try:
        q, bp = float(h.get("q") or 0), float(h["bp"])
    except Exception:
        return None
    if q <= 0 or p <= bp:
        return None
    need = bp * q * (1 + CHARGE_PCT / 100)
    n = int(-(-need // p)) if need / p == int(need / p) else int(need / p) + 1
    return (n, int(q)) if n < q else None


def detect(h, q, state, now):
    """Returns the new alerts for one holding. state remembers when each alert last fired."""
    t, p, alerts = h["t"], q["price"], []

    def fire(kind, msg):
        last = state.setdefault(t, {}).get(kind)
        mins = COOLDOWN.get(kind, DEFAULT_COOLDOWN)
        if last and (now - dt.datetime.fromisoformat(last)).total_seconds() < mins * 60:
            return
        state[t][kind] = now.isoformat()
        alerts.append({"id": f"{t}-{kind}-{int(now.timestamp() // 60)}", "t": t, "kind": kind, "msg": msg, "time": now.isoformat()})

    if h.get("sp") and p <= h["sp"]:
        fire("stop", f"{t} is at {px(p)}, at or below your stop loss of {px(h['sp'])}.")
    if h.get("tp") and p >= h["tp"]:
        fire("target", f"{t} is at {px(p)}, at or above your take-profit of {px(h['tp'])}.")
    if q.get("chg15") is not None and abs(q["chg15"]) >= MOVE15:
        fire("move15_up" if q["chg15"] > 0 else "move15_down", f"{t} moved {q['chg15'] * 100:+.1f}% in 15 minutes and is now {px(p)}.")
    if q.get("chg_day") is not None and abs(q["chg_day"]) >= DAYMOVE:
        fire("day_up" if q["chg_day"] > 0 else "day_down", f"{t} is {q['chg_day'] * 100:+.1f}% from yesterday's close, now {px(p)}.")
    if q.get("vol15x") and q["vol15x"] >= VOLX and q["vol15"] >= MIN_VOL15:
        fire("volume", f"{t} traded {q['vol15']:,} shares in 15 minutes, {q['vol15x']:.1f}x the normal pace.")
    if h.get("bp") and p >= h["bp"] * (1 + PLUS):
        fire("plus10", f"{t} is up {(p / h['bp'] - 1) * 100:.0f}% from your buy price. Consider moving your stop to breakeven." + ((lambda r: f" To recover your cost plus charges, sell {r[0]} of {r[1]} shares." if r else "")(recover_shares(h, p))))
    return alerts


def send_push(subs, alert):
    """Sends one alert to every saved browser. Returns the subscriptions that are still valid."""
    key = os.environ.get("VAPID_PRIVATE_KEY")
    if not key or not subs:
        return subs
    try:
        from pywebpush import webpush, WebPushException
    except ImportError:
        print("pywebpush is not installed: push skipped")
        return subs
    keep = []
    for s in subs:
        try:
            webpush(subscription_info=s, vapid_private_key=key, vapid_claims={"sub": os.environ.get("VAPID_SUBJECT") or "mailto:you@example.com"},
                    data=json.dumps({"title": f"{alert['t']}: {LABEL.get(alert['kind'], 'Alert')}", "body": alert["msg"], "tag": alert["id"]}))
            keep.append(s)
        except WebPushException as e:
            code = getattr(getattr(e, "response", None), "status_code", None)
            if code in (404, 410):
                print("dropping an expired browser subscription")
                continue
            print("push failed:", e)
            keep.append(s)
        except Exception as e:
            print("push failed:", e)
            keep.append(s)
    return keep


def main():
    hold = open_holdings()
    if not hold:
        print("no holdings")
        return
    now = dt.datetime.now(dt.timezone.utc)
    quotes = fetch(sorted({h["t"] for h in hold}))
    old = load(os.path.join(DATA, "quotes.json"), {})
    state = load(os.path.join(DATA, "monitor_state.json"), {})
    live = market_open(now)
    new = []
    if live:
        for h in hold:
            if h["t"] in quotes:
                new += detect(h, quotes[h["t"]], state, now)
    subs = load(os.path.join(DATA, "push.json"), {}).get("subs", [])
    n0 = len(subs)
    for a in new:
        subs = send_push(subs, a)
    if len(subs) != n0:
        save(os.path.join(DATA, "push.json"), {"subs": subs})
    save(os.path.join(DATA, "monitor_state.json"), state)
    save(os.path.join(DATA, "quotes.json"), {"asof": now.isoformat(), "market_open": live, "quotes": quotes,
                                              "alerts": (old.get("alerts", []) + new)[-50:]})
    print(f"quotes: {len(quotes)} of {len({h['t'] for h in hold})} | new alerts: {len(new)} | push subscriptions: {len(subs)}")


if __name__ == "__main__":
    {"gate": gate}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()

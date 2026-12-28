"""Pre-breakout loop. One run stays alive for about 13 minutes and re-checks the shortlist every minute.

Every FULL_EVERY seconds it rescans the market (TradingView) and rebuilds the shortlist. In between, once a minute, it re-reads
the one-minute bars only for the stocks nearest a breakout (HOT_N), in ONE batched Yahoo request. It backs off if Yahoo pushes back.

It has its own files, so it never touches the original watch:
  prebreakout.json        what the page shows (private data repo)
  prebreakout_state.json  its own state, reset every day
  momentum_signals.json   the first Watch and first Entry per stock per day (shared with momentum_v2.py's outcome step)
  momentum_snaps.json     every shortlisted stock every 15 minutes with its own 60-minute result (the learning set), momentum_snapmodel.json the model fitted on it
  momentum_sigmodel.json  the learned chances (needs 300 finished signals)
The original momentum.py steps back from V2 while this runner is alive (prebreakout.json newer than 20 minutes)."""
import os, sys, json, time, subprocess, datetime as dt

import momentum as M
import momentum_v2 as V

DATA = M.DATA
PRE_FILE, STATE_FILE = "prebreakout.json", "prebreakout_state.json"
LOOP_MIN = float(os.environ.get("LOOP_MIN", "13"))       # how long one run stays alive
TICK = int(os.environ.get("TICK_SECONDS", "60"))        # seconds between checks of the hot stocks
FULL_EVERY = int(os.environ.get("FULL_EVERY", "180"))   # seconds between full market rescans
PUSH_EVERY = int(os.environ.get("PUSH_EVERY", "90"))    # seconds between saves to the data repo
HOT_N = 10                                               # stocks re-checked every tick
MAX_BACKOFF = 300
UTC = dt.timezone.utc


def p(name):
    return os.path.join(DATA, name)


def now_utc():
    return dt.datetime.now(UTC)


def sess_of(now):
    s = M.session(now)
    if s == "regular" and now.astimezone(M.ET).time() < dt.time(9, 35):
        s = "pre"                       # the scanner still shows yesterday's numbers for a few minutes after the open (same rule as the original watch)
    return s


# ---------- data ----------
class Throttle(Exception):
    pass


def batch_bars(tickers, now):
    """One-minute bars for many tickers in as few Yahoo requests as possible. Returns ({ticker: bars}, number_empty)."""
    import yfinance as yf
    out, empty = {}, 0
    for i in range(0, len(tickers), 40):
        chunk = tickers[i:i + 40]
        try:
            df = yf.download(chunk, period="1d", interval="1m", prepost=True, group_by="ticker", auto_adjust=False, progress=False, threads=False)
        except Exception as ex:
            msg = str(ex).lower()
            if "too many" in msg or "429" in msg or "rate" in msg:
                raise Throttle(str(ex)[:120])
            print("bars request failed:", str(ex)[:120])
            empty += len(chunk)
            continue
        cols = getattr(df, "columns", None)
        multi = cols is not None and getattr(cols, "nlevels", 1) > 1
        for t in chunk:
            try:
                d = df[t] if multi and t in set(cols.get_level_values(0)) else (df if (len(chunk) == 1 and not multi) else None)
                if d is None:
                    empty += 1
                    continue
                d = d.dropna(subset=["Close"])
                b = V.parse_bars(d, now)
                if b:
                    out[t] = b
                else:
                    empty += 1
            except Exception:
                empty += 1
    return out, empty


def universe(sess, today, v1rows):
    uni = M.fetch_universe(sess)
    try:
        have = {u["t"] for u in uni}
        uni += [u for u in M.fetch_universe(sess, gainers=True) if u["t"] not in have]
    except Exception as ex:
        print("gainers list skipped:", ex)
    for u in uni:                         # floats already worked out by the original watch (TradingView, then Yahoo); this runner does not write the float cache
        r = v1rows.get(u["t"])
        if r and r.get("flt") and (r.get("fsrc") in ("tradingview", "yahoo")) and not u.get("flt"):
            u["flt"], u["fsrc"] = r["flt"], r["fsrc"]
    return uni


def row_key(d):
    g = 0 if d["sig"] == "ENTRY" else 1 if d["sig"] == "WATCH" else 2 if d["stage"] in ("PRE-BREAKOUT", "EARLY") else 3
    return (g, d["rd"] if g == 1 and d["rd"] is not None else 0, -d["score"])


def hot_list(rows_by_t):
    c = [r for r in rows_by_t.values() if r["sig"] in ("WATCH", "ENTRY") or (r["rd"] is not None and 0 < r["rd"] <= 5 and r["stage"] in ("PRE-BREAKOUT", "EARLY"))]
    c.sort(key=lambda r: (0 if r["sig"] == "ENTRY" else 1 if r["sig"] == "WATCH" else 2, r["rd"] if r["rd"] is not None else 99))
    return [r["t"] for r in c[:HOT_N]]


# ---------- saving ----------
def push(msg="prebreakout"):
    """Commit this runner's own files to the private data repo and push (retries; never stops the loop)."""
    if not os.path.isdir(os.path.join(DATA, ".git")):
        return True
    files = [f for f in (PRE_FILE, STATE_FILE, V.SIG_FILE, V.SIGMODEL_FILE, V.SNAP_FILE, V.SNAPMODEL_FILE, "push.json") if os.path.exists(p(f))]
    run = lambda *a: subprocess.run(["git", "-C", DATA, *a], capture_output=True, text=True, timeout=90)
    try:
        run("config", "user.name", "github-actions[bot]")
        run("config", "user.email", "41898282+github-actions[bot]@users.noreply.github.com")
        run("add", "-A", "--", *files)
        run("commit", "-m", msg)
        for i in range(1, 4):
            a = run("pull", "--rebase", "--autostash", "-X", "theirs")
            if a.returncode == 0 and run("push").returncode == 0:
                return True
            run("rebase", "--abort")
            time.sleep(i * 4)
    except Exception as ex:
        print("push error:", str(ex)[:120])
    print("push failed (will retry on the next save)")
    return False


def log_signals(new):
    if not new:
        return
    sl = M.load(p(V.SIG_FILE), [])
    have = {x["id"] for x in sl}
    M.save(p(V.SIG_FILE), (sl + [x for x in new if x["id"] not in have])[-V.SIG_KEEP:])


def settle_outcomes(today):
    """Fill the results of earlier signals and refit the learned chances. Runs once per run."""
    try:
        n, sigs = V.fill_signal_outcomes(p(V.SIG_FILE), today, max_n=40)
        m = V.fit_sig_model(sigs)
        M.save(p(V.SIGMODEL_FILE), m)
        print("signal outcomes filled:", n, "| resolved signals:", m.get("n"), "| learned chances shown:", m.get("ok"))
        try:
            ns, snaps = V.fill_snap_outcomes(p(V.SNAP_FILE), today, max_pairs=40)
            m3 = V.fit_snap_model(snaps)
            M.save(p(V.SNAPMODEL_FILE), m3)
            print("snapshot outcomes filled:", ns, "| resolved snapshots:", m3.get("n"), "| +3%/-2% model shown:", m3.get("ok"))
        except Exception as ex:
            print("snapshot outcomes skipped:", ex)
        return m
    except Exception as ex:
        print("signal outcomes skipped:", ex)
        return M.load(p(V.SIGMODEL_FILE), {})


# ---------- the loop ----------
def main():
    t_start = time.time()
    t_end = t_start + LOOP_MIN * 60
    now = now_utc()
    today = now.astimezone(M.ET).date().isoformat()
    if M.early_close(now.astimezone(M.ET).date()):
        print("early-close day: the pre-breakout layer is off (the session is too short to judge an hour of results)")
        return
    state = M.load(p(STATE_FILE), {})
    if state.get("day") != today:
        state = {"day": today, "v2": {}, "news": {}}
    sigmodel = settle_outcomes(today)
    snapmodel = M.load(p(V.SNAPMODEL_FILE), {})
    lvc, rows_by_t, uni_by_t = {}, {}, {}
    info, cache = {}, {}
    last_full, last_push = 0.0, time.time()
    interval, clean_n, throttle_n, cycle = TICK, 0, 0, 0

    def levels_for(ts):
        got = M.fetch_bars(ts, M.LV_BARS)
        for t in ts:
            lvc[t] = M.raw_levels(got.get(t), today) or {}

    flag = {"throttle": None}

    def prefetch(ts):                    # process() swallows errors from here, so a throttle is recorded in flag and checked after process()
        cache.clear()
        try:
            bars, empty = batch_bars(ts, now_utc())
        except Throttle as ex:
            flag["throttle"] = str(ex)
            return
        cache.update(bars)
        if len(ts) >= 5 and empty > 0.6 * len(ts):
            flag["throttle"] = "most tickers came back empty"

    bars_fn = lambda t, n: cache.get(t) or []

    while time.time() < t_end:
        t0 = time.time()
        now = now_utc()
        sess = sess_of(now)
        if M.session(now) == "closed":
            print("session closed: stopping")
            break
        cycle += 1
        full = (t0 - last_full) >= FULL_EVERY or not rows_by_t
        throttled = False
        flag["throttle"] = None
        try:
            if full:
                v1rows = {r["t"]: r for r in (M.load(p("momentum.json"), {}) or {}).get("rows", [])}
                uni = universe(sess, today, v1rows)
                uni_by_t = {u["t"]: u for u in uni}
                res = V.process(uni, list(v1rows.values()), sess, now, state, lvc, levels_for, bars_fn=bars_fn, sigmodel=sigmodel, snapmodel=snapmodel, budget_s=100, prefetch=prefetch)
                if flag["throttle"]:
                    raise Throttle(flag["throttle"])
                if res["info"].get("ok") or res["info"].get("skipped") is None:
                    rows_by_t = {r["t"]: r for r in res["rows"]}
                    info = res["info"]
                last_full = t0
            else:
                sub = [uni_by_t[t] for t in hot_list(rows_by_t) if t in uni_by_t]
                if not sub:
                    res = {"rows": [], "alerts": [], "signals": [], "info": {}}
                else:
                    res = V.process(sub, [], sess, now, state, lvc, levels_for, bars_fn=bars_fn, sigmodel=sigmodel, snapmodel=snapmodel, budget_s=40, prefetch=prefetch)
                    if flag["throttle"]:
                        raise Throttle(flag["throttle"])
                    if res["info"].get("ok"):
                        for r in res["rows"]:
                            old = rows_by_t.get(r["t"])
                            r["v1"] = r["v1"] or (old or {}).get("v1")
                            rows_by_t[r["t"]] = r
            log_signals(res["signals"])
            V.append_snaps(p(V.SNAP_FILE), res.get("snaps") or [])
            if res["alerts"]:
                try:
                    M.send_alerts(res["alerts"])
                except Exception as ex:
                    print("alerts skipped:", ex)
            print(f"cycle {cycle} {'full' if full else 'hot '} | {sess} | rows {len(rows_by_t)} | signals {len(res['signals'])} | alerts {len(res['alerts'])} | {round(time.time() - t0)}s")
        except Throttle as ex:
            throttled = True
            throttle_n += 1
            print("THROTTLED by Yahoo:", ex)
        except Exception as ex:
            print("cycle error:", str(ex)[:160])
        if throttled:
            interval, clean_n = min(interval * 2, MAX_BACKOFF), 0
        else:
            clean_n += 1
            if clean_n >= 5 and interval > TICK:
                interval, clean_n = max(TICK, interval // 2), 0
        rows = sorted(rows_by_t.values(), key=row_key)
        sigs = M.load(p(V.SIG_FILE), [])
        out = {"asof": now.isoformat(), "session": sess,
               "loop": {"cycle": cycle, "interval": interval, "throttled": throttle_n, "full_asof": (now - dt.timedelta(seconds=round(t0 - last_full))).isoformat(), "started": dt.datetime.fromtimestamp(t_start, UTC).isoformat()},
               "v2rows": rows, "v2info": dict(info, ok=bool(info.get("ok")), asof=now.isoformat()),
               "v2prog": {"n": sigmodel.get("n", 0), "need": V.SIG_MIN, "ok": bool(sigmodel.get("ok"))}, "v2stats": V.signal_stats(sigs), "v2snap": V.snap_progress(snapmodel)}
        M.save(p(PRE_FILE), out)
        M.save(p(STATE_FILE), state)
        if time.time() - last_push >= PUSH_EVERY:
            push()
            last_push = time.time()
        time.sleep(max(1, min(interval - (time.time() - t0), t_end - time.time())))
    push("prebreakout final")
    print("done:", cycle, "cycles | throttled", throttle_n, "times")


if __name__ == "__main__":
    main()

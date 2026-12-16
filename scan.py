"""Short squeeze screener: five stages -> docs/data.json, history kept in docs/history/.
Stage 1 vulnerability, Stage 2 catalyst and market, Stage 3 entry confirmation,
Stage 4 entry quality and decision, Stage 5 squeeze progress.
Sources: TradingView (scanner API), Yahoo Finance, Interactive Brokers (borrow fee, availability), FINRA, SEC EDGAR."""
import datetime as dt, ftplib, io, json, os, re, time
import requests
import yfinance as yf

import learn
import secure

CONTACT = os.environ.get("SEC_CONTACT") or "your-email@example.com"   # set the SEC_CONTACT secret on GitHub (see README)
UA = {"User-Agent": f"Squeeze screener {CONTACT}"}
MIN_PRICE, MAX_PRICE, MIN_AVG_VOL = 0.1, 10.0, 200_000
MIN_FEE, MAX_CHECK, PRE_SF, KEEP_RUNS = 1.0, 1800, 15.0, 60
DOCS = "docs"
FEES_H, SYM_H, OLD_H = f"{DOCS}/history/fees.json", f"{DOCS}/history/symbols.json", f"{DOCS}/history.json"
OFFERINGS = {"S-1", "S-1/A", "S-3", "S-3ASR", "424B2", "424B3", "424B4", "424B5"}
POS = ["contract", "award", "approval", "approved", "fda", "partnership", "acquire", "acquisition", "merger", "upgrade",
       "guidance", "raises", "record", "patent", "launch", "buyout", "agreement", "license", "order"]
NEG = ["offering", "registered direct", "warrant", "convertible", "dilut", "going concern", "bankruptcy", "chapter 11",
       "delist", "reverse split", "investigation", "lawsuit"]
SEVERE = ["going concern", "bankruptcy", "chapter 11", "delist"]


# ---------- small helpers ----------
def mean(x):
    x = [i for i in x if i is not None]
    return sum(x) / len(x) if x else None


def sma(x, n):
    return sum(x[-n:]) / n if len(x) >= n else None


def atr(h, l, c, n=14):
    tr = [max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])) for i in range(1, len(c))]
    return sum(tr[-n:]) / n if len(tr) >= n else None


def grade(v, steps):                     # higher is better; steps descending [(threshold, score)]
    if v is None:
        return None
    for t, s in steps:
        if v >= t:
            return s
    return 0.0


def grade_low(v, steps):                 # lower is better; steps ascending [(threshold, score)]
    if v is None:
        return None
    for t, s in steps:
        if v < t:
            return s
    return 0.0


def combine(items):
    it = [(s, w) for s, w in items if s is not None]
    return sum(s * w for s, w in it) / sum(w for _, w in it) if it else None


def total(groups):                       # {name: (score 0-1 or None, weight)} -> (0-100, coverage)
    av = [(s, w) for s, w in groups.values() if s is not None]
    if not av:
        return None, 0.0
    sw = sum(w for _, w in av)
    return round(100 * sum(s * w for s, w in av) / sw), round(sw / sum(w for _, w in groups.values()), 2)


def line(label, value, state):           # state: 1 good, 0 bad, -1 unknown
    return [label, value, state]


def fnum(x, d=1):
    return "?" if x is None else f"{x:.{d}f}"


def short_n(x):
    return "?" if x is None else f"{x / 1e6:.1f}M" if x >= 1e6 else f"{x / 1e3:.0f}K" if x >= 1e3 else f"{x:.0f}"


def load(path, default):
    try:
        return json.load(open(path))
    except Exception:
        return default


def save(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, "w"), separators=(",", ":"))


# ---------- data sources ----------
def ib_fees():
    try:
        ftp = ftplib.FTP("ftp2.interactivebrokers.com", timeout=60)
        ftp.login("shortstock", "")
        buf = io.BytesIO()
        ftp.retrbinary("RETR usa.txt", buf.write)
        ftp.quit()
    except Exception as e:
        print("IBKR file failed:", e)
        return {}, {}
    fees, avail = {}, {}
    for ln in buf.getvalue().decode("utf-8", "ignore").splitlines():
        p = ln.split("|")
        if len(p) < 8 or p[0].startswith("#") or p[0] == "SYM" or not p[0].isalpha():
            continue
        try:
            fees[p[0]] = float(p[6])
            avail[p[0]] = float(p[7].replace(">", "").replace(",", "").strip())
        except ValueError:
            pass
    return fees, avail


def tv_universe():
    """US stocks in the price range with decent volume, straight from TradingView's scanner (no extra package needed)."""
    body = {"markets": ["america"], "symbols": {"query": {"types": []}, "tickers": []}, "options": {"lang": "en"},
            "columns": ["name", "close", "relative_volume_10d_calc", "average_volume_30d_calc"],
            "filter": [{"left": "close", "operation": "in_range", "right": [MIN_PRICE, MAX_PRICE]},
                       {"left": "average_volume_30d_calc", "operation": "greater", "right": MIN_AVG_VOL},
                       {"left": "exchange", "operation": "in_range", "right": ["NASDAQ", "NYSE", "AMEX"]}],
            "sort": {"sortBy": "average_volume_30d_calc", "sortOrder": "desc"}, "range": [0, 3000]}
    r = requests.post("https://scanner.tradingview.com/america/scan", json=body, timeout=60,
                      headers={"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"})
    r.raise_for_status()
    uni = {}
    for row in r.json().get("data", []):
        d = row["d"]
        s = str(d[0])
        if s.isalpha():
            uni[s] = {"rv": float(d[2]) if d[2] is not None else None}
    if not uni:
        raise RuntimeError("empty TradingView result")
    print("TradingView universe", len(uni))
    return uni


def sec_ciks():
    try:
        j = requests.get("https://www.sec.gov/files/company_tickers.json", headers=UA, timeout=60).json()
        return {v["ticker"]: int(v["cik_str"]) for v in j.values()}
    except Exception as e:
        print("SEC list failed:", e)
        return {}


def edgar_offerings(cik):
    if not cik:
        return None
    try:
        j = requests.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", headers=UA, timeout=30).json()
        rec = j["filings"]["recent"]
        cut = (dt.date.today() - dt.timedelta(days=90)).isoformat()
        time.sleep(0.15)
        return sum(1 for f, d in zip(rec["form"], rec["filingDate"]) if f in OFFERINGS and d >= cut)
    except Exception:
        return None


def finra_short_volume(days=5):
    """FINRA daily short sale volume: symbol -> short volume / total volume, newest day first."""
    out, got = {}, 0
    for back in range(0, 14):
        day = dt.date.today() - dt.timedelta(days=back)
        if day.weekday() >= 5:
            continue
        try:
            r = requests.get(f"https://cdn.finra.org/equity/regsho/daily/CNMSshvol{day:%Y%m%d}.txt", headers=UA, timeout=60)
            if r.status_code != 200 or not r.text.startswith("Date"):
                continue
        except Exception:
            continue
        for ln in r.text.splitlines()[1:]:
            p = ln.split("|")
            if len(p) >= 5:
                try:
                    tv = float(p[4])
                    if tv > 0:
                        out.setdefault(p[1], []).append(float(p[2]) / tv)
                except ValueError:
                    pass
        got += 1
        if got >= days:
            break
    print("FINRA short volume days", got)
    return out


def yahoo_info(t):
    i = yf.Ticker(t).info or {}
    sf = i.get("shortPercentOfFloat")
    ssd = i.get("dateShortInterest")
    ts = [x for x in (i.get("earningsTimestamp"), i.get("earningsTimestampStart")) if x]
    ed = [(x - time.time()) / 86400 for x in ts if x - time.time() > -86400]
    ocf, cash = i.get("operatingCashflow"), i.get("totalCash")
    runway = None if ocf is None or cash is None else (99.0 if ocf >= 0 else round(cash / (-ocf / 4), 1))
    sh, ss = i.get("sharesOutstanding"), i.get("sharesShort")
    return {"t": t, "name": i.get("shortName") or t, "price": i.get("currentPrice") or i.get("regularMarketPrice"),
            "shares": sh, "flt": i.get("floatShares"), "ins": i.get("heldPercentInsiders"),
            "sf": None if sf is None else sf * 100, "dtc": i.get("shortRatio"), "ss": ss, "ssp": i.get("sharesShortPriorMonth"),
            "ssd": dt.datetime.fromtimestamp(ssd, dt.timezone.utc).date().isoformat() if ssd else None,
            "siso": (ss / sh * 100) if ss and sh else None, "avgvol": i.get("averageVolume"),
            "avgvol10": i.get("averageVolume10days") or i.get("averageDailyVolume10Day"),
            "bid": i.get("bid"), "ask": i.get("ask"), "runway": runway,
            "earn": round(min(ed)) if ed else None}


def lists(df):
    d = df.dropna()
    if len(d) == 0:
        return None
    return {"o": [float(x) for x in d["Open"]], "h": [float(x) for x in d["High"]], "l": [float(x) for x in d["Low"]],
            "c": [float(x) for x in d["Close"]], "v": [float(x) for x in d["Volume"]], "t": [ts.date().isoformat() for ts in d.index]}


def bars(syms, period, interval, prepost=False):
    out = {}
    for i in range(0, len(syms), 150):
        ch = syms[i:i + 150]
        try:
            df = yf.download(ch, period=period, interval=interval, group_by="ticker", threads=True,
                             progress=False, auto_adjust=False, prepost=prepost)
        except Exception as e:
            print("download failed", e)
            continue
        for s in ch:
            try:
                b = lists(df[s] if len(ch) > 1 else df)
                if b:
                    out[s] = b
            except Exception:
                pass
    return out


def news_flags(t):
    titles = []
    try:
        for it in (yf.Ticker(t).news or [])[:8]:
            tt = (it.get("content") or {}).get("title") or it.get("title")
            if tt:
                titles.append(tt.lower())
    except Exception:
        return None
    pos = sorted({w for w in POS for x in titles if w in x})[:4]
    neg = sorted({w for w in NEG for x in titles if w in x})[:4]
    return {"pos": pos, "neg": neg, "severe": [w for w in neg if w in SEVERE]}


def options_stats(t):
    try:
        tk = yf.Ticker(t)
        cv = pv = coi = 0.0
        ivs = []
        for e in tk.options[:2]:
            ch = tk.option_chain(e)
            cv += float(ch.calls["volume"].fillna(0).sum())
            pv += float(ch.puts["volume"].fillna(0).sum())
            coi += float(ch.calls["openInterest"].fillna(0).sum())
            ivs += [float(x) for x in ch.calls["impliedVolatility"].dropna()]
        if cv + pv == 0:
            return None
        return {"cp": cv / pv if pv else None, "cvoi": cv / coi if coi else None, "iv": mean(ivs)}
    except Exception:
        return None


def recent_split(t):
    """Describe a stock split in the last 120 days (share counts and short data lag behind splits)."""
    try:
        sp = yf.Ticker(t).splits
        cut = dt.date.today() - dt.timedelta(days=120)
        for ts, r in zip(sp.index, sp.values):
            if ts.date() >= cut and r and r != 1:
                return ("Reverse split" if r < 1 else "Stock split") + f" on {ts.date().isoformat()}"
    except Exception:
        pass
    return None


def data_checks(x, f, split):
    """Sanity checks on Yahoo data. Returns (unreliable groups, messages, fixed values)."""
    bad, notes, fix = set(), [], {}
    flt, sh, ss = x["flt"], x["shares"], x["ss"]
    av = x.get("avgvol10") or x["avgvol"]
    if flt and av and av / flt > 1.0:
        bad.add("float")
        notes.append(f"Data check: Average daily volume is {av / flt:.1f}x the float, so the float looks out of date")
    if flt and sh and flt > sh * 1.05:
        bad.add("float")
        notes.append("Data check: Float is larger than shares outstanding")
    if ss and flt and ss > flt:
        bad.update({"float", "si"})
        notes.append("Data check: Shares short are more than the float")
    if split:
        bad.update({"float", "si"})
        notes.append(f"Data check: {split}: share counts changed, so short and float data are likely out of date")
    sf = x["sf"]
    if ss and flt and sf is not None and "float" not in bad and abs(ss / flt * 100 - sf) > 10:
        fix["sf"] = ss / flt * 100
        notes.append(f"Data note: Short float recalculated as shares short divided by the current float ({fix['sf']:.1f}%). Yahoo showed {sf:.1f}%")
        sf = fix["sf"]
    if sf is not None and sf > 60:
        bad.add("si")
        notes.append(f"Data check: A short float of {sf:.0f}% is not plausible")
    if x["dtc"] is not None and ss and x["avgvol"] and abs(x["dtc"] - ss / x["avgvol"]) > max(1.0, 0.5 * x["dtc"]):
        notes.append("Data note: Days to cover does not match shares short divided by volume")
    return bad, notes, fix


def peer_rank(v, peers):
    """Share of similar stocks in this scan with a smaller value (None if too few peers)."""
    if v is None or len(peers) < 15:
        return None
    return sum(1 for p in peers if p < v) / len(peers)


# ---------- features ----------
def daily_features(b, iw):
    c, h, l, o, v = b["c"], b["h"], b["l"], b["o"], b["v"]
    if len(c) < 60:
        return None
    p, a, avgv = c[-1], atr(h, l, c), mean(v[-21:-1])
    if not a or not avgv or p <= 0:
        return None
    s20, s50 = sma(c, 20), sma(c, 50)
    hi20, hi20b = max(h[-21:-1]), max(h[-22:-2])
    broke = c[-1] > hi20
    L = max(h[-25:-5])
    Lr = max(h[-40:-10])
    avg_dv = mean([c[i] * v[i] for i in range(-21, -1)])
    vw = sum(c[i] * v[i] for i in range(-60, 0)) / max(1, sum(v[-60:]))
    roc5, roc5p = c[-1] / c[-6] - 1, c[-6] / c[-11] - 1
    gap = o[-1] / c[-2] - 1
    return {
        "p": p, "atr": a, "avgv": avgv, "rvol": v[-1] / avgv, "vol": v[-1], "sma20": s20, "sma50": s50,
        "hi20": hi20, "broke": broke, "hold": broke and c[-2] > hi20b, "high60": max(h[-61:-1]), "swing5": min(l[-5:]),
        "failed": any(c[i] > L for i in range(-5, -1)) and c[-1] < L,
        "retest": any(x > Lr for x in c[-10:-1]) and c[-1] > Lr and l[-1] <= Lr * 1.03,
        "dvx": (p * v[-1]) / avg_dv if avg_dv else None,
        "vol_acc": v[-1] > v[-2] > v[-3] and c[-1] > c[-2] > c[-3],
        "hhhl": h[-1] > h[-2] > h[-3] and l[-1] > l[-2] > l[-3],
        "persist": sum(1 for i in range(-5, 0) if h[i] > l[i] and (c[i] - l[i]) / (h[i] - l[i]) > 0.5 and c[i] > c[i - 1]),
        "roc5": roc5, "mom": "Accelerating" if roc5 > roc5p > 0 else "Steady" if roc5 > 0 else "Fading",
        "gap": gap, "gap_hold": gap >= 0.03 and c[-1] >= o[-1],
        "rs": (p / c[-21] - 1) - (iw[-1] / iw[-21] - 1) if iw and len(iw) >= 21 else None,
        "ext": (p - s20) / a if s20 else None, "spike5": roc5, "vwap60": vw, "shortloss": p / vw - 1,
        "diverge": p >= max(c[-20:-1]) and v[-1] < 0.8 * avgv,
        "dollarvol": avgv * p,
    }


def intraday(ib):
    if not ib or not ib["c"]:
        return None
    vwap = None
    for d in sorted(set(ib["t"]), reverse=True):      # latest session with trading (pre-market bars are often empty)
        idx = [i for i, t in enumerate(ib["t"]) if t == d]
        vv = sum(ib["v"][i] for i in idx)
        if vv > 0:
            vwap = sum(((ib["h"][i] + ib["l"][i] + ib["c"][i]) / 3) * ib["v"][i] for i in idx) / vv
            break
    return {"vwap": vwap, "last": ib["c"][-1]}


def hist_trend(fh, run, sym, k, cur):     # k 0 = fee, 1 = availability: change versus about 10 saved runs ago
    vals = [fh[r][sym][k] for r in sorted(fh) if r != run and sym in fh[r] and fh[r][sym][k] is not None]
    if cur is None or not vals:
        return None
    base = vals[max(0, len(vals) - 10)]
    return None if base == 0 else cur / base - 1


def si_info(symh, x):
    pts = dict(symh.get("ss", {}))
    if x["ss"] and x["ssd"]:
        pts[x["ssd"]] = x["ss"]
    ser = [pts[k] for k in sorted(pts)]
    if len(ser) < 2 and x["ss"] and x["ssp"]:
        ser = [x["ssp"], x["ss"]]
    symh["ss"] = {k: pts[k] for k in sorted(pts)[-24:]}
    r = {"trend": None, "acc": None, "near": None}
    if len(ser) >= 2:
        r["trend"] = "Up" if ser[-1] > ser[-2] else "Down" if ser[-1] < ser[-2] else "Flat"
    if len(ser) >= 3 and ser[-2] > 0 and ser[-3] > 0:
        r["acc"] = ser[-1] / ser[-2] - 1 > ser[-2] / ser[-3] - 1 and ser[-1] > ser[-2]
    if len(ser) >= 4:
        r["near"] = ser[-1] >= 0.9 * max(ser)
    return r


# ---------- stages ----------
def stage1(x, f, fee, fee_ch, av, av_ch, si, peers, sv=None):
    flt = x["flt"]
    avp = (av / flt) if av is not None and flt else None
    htb = None if fee is None else fee >= 20
    trend = None if fee_ch is None else ("Up" if fee_ch > 0.1 else "Down" if fee_ch < -0.1 else "Flat")
    pct = peer_rank(flt, peers)
    fscore = (grade_low(pct, [(.2, 1), (.35, .8), (.5, .5), (.7, .2)]) if pct is not None
              else grade_low(flt, [(10e6, 1), (20e6, .8), (50e6, .5), (100e6, .2)]))
    g = {
        "short": (combine([(grade(x["sf"], [(30, 1), (20, .6), (15, .3)]), .5), (grade(x["dtc"], [(5, 1), (3, .6), (2, .3)]), .3),
                           (grade(x["siso"], [(15, 1), (10, .6)]), .2)]), 30),
        "dynamics": (combine([(None if si["trend"] is None else float(si["trend"] == "Up"), .5),
                              (None if si["acc"] is None else float(si["acc"]), .25), (None if si["near"] is None else float(si["near"]), .25)]), 15),
        "borrow": (combine([(grade(fee, [(50, 1), (20, .7), (5, .3)]), .4),
                            (None if fee_ch is None else (1.0 if fee_ch >= .5 else .6 if fee_ch > .1 else .2 if fee_ch >= -.1 else 0.0), .3),
                            (grade_low(avp, [(.005, 1), (.01, .7), (.03, .3)]), .3)]), 30),
        "float": (fscore, 15),
        "shortvol": (grade(sv[0], [(.6, 1), (.55, .7), (.5, .4)]) if sv else None, 5),
        "shorts_underwater": (grade(f["shortloss"], [(.3, 1), (.2, .8), (.1, .5), (0, .2)]), 10),
    }
    score, cov = total(g)
    if flt is None:
        fl = line("Free float", "?", -1)
    elif pct is None:
        fl = line("Free float", short_n(flt) + " shares", int(flt < 20e6))
    else:
        fl = line("Free float", f"{short_n(flt)} shares (smaller than {round((1 - pct) * 100)}% of similar stocks)", int(pct <= .35))
    lines = [
        line("Short float", "?" if x["sf"] is None else f"{x['sf']:.1f}%", -1 if x["sf"] is None else int(x["sf"] > 20)),
        line("Days to cover", fnum(x["dtc"]), -1 if x["dtc"] is None else int(x["dtc"] > 3)),
        line("Short interest", si["trend"] or "?", -1 if si["trend"] is None else int(si["trend"] == "Up")),
        line("Short interest acceleration", "?" if si["acc"] is None else ("Yes" if si["acc"] else "No"), -1 if si["acc"] is None else int(si["acc"])),
        line("Short interest history", "?" if si["near"] is None else ("Near its highest stored reading" if si["near"] else "Below its highest stored reading"),
             -1 if si["near"] is None else int(si["near"])),
        line("Borrow fee", "?" if fee is None else f"{fee:.1f}%" + (f" ({trend})" if trend else ""),
             -1 if fee is None else int(fee >= 20 or (trend == "Up" and fee >= 5))),
        line("Shares available to borrow", "?" if av is None else short_n(av) + (f" ({avp * 100:.1f}% of float)" if avp is not None else ""),
             -1 if avp is None else int(avp < 0.01)),
        line("Hard to borrow", "?" if htb is None else ("Likely" if htb else "No"), -1 if htb is None else int(htb)),
        fl,
        line("Short sale volume", "?" if not sv else f"{sv[0] * 100:.0f}% of volume (5-day average {sv[1] * 100:.0f}%)", -1 if not sv else int(sv[0] >= .55)),
        line("Short sellers’ estimated loss", f"{f['shortloss'] * 100:+.0f}% versus the 60-day average price", int(f["shortloss"] > 0.1)),
    ]
    return score, cov, lines, avp


def stage2(x, news, mkt, f, offerings):
    e = None if x["earn"] is None else float(0 <= x["earn"] <= 14)
    hp = None if news is None else float(bool(news["pos"]))
    mk = None if mkt is None else float(mkt["ok"])
    rs = None if f["rs"] is None else float(f["rs"] > 0)
    base = combine([(e, .3), (hp, .3), (mk, .2), (rs, .2)])
    neg, severe = [], False
    if offerings:
        neg.append(f"Share offering filings in the last 90 days: {offerings}")
        severe = severe or offerings >= 3
    if news and news["neg"]:
        neg.append("Negative headline words (unverified): " + ", ".join(news["neg"]))
        severe = severe or bool(news["severe"])
    if x["runway"] is not None and x["runway"] < 2:
        neg.append(f"Cash runway under 2 quarters: {x['runway']}")
        severe = severe or x["runway"] < 1
    score = max(0, round(100 * (0.4 if base is None else base)) - 25 * len(neg))
    lines = [
        line("Earnings", "?" if x["earn"] is None else ("In %d days" % x["earn"] if x["earn"] >= 0 else "Just reported"), -1 if e is None else int(e)),
        line("Positive headlines (unverified)", "?" if news is None else (", ".join(w.title() for w in news["pos"]) or "None"), -1 if hp is None else int(hp)),
        line("Share offerings (90 days)", "?" if offerings is None else str(offerings), -1 if offerings is None else int(offerings == 0)),
        line("Cash runway", "?" if x["runway"] is None else ("No cash burn" if x["runway"] >= 99 else f"{x['runway']} quarters"),
             -1 if x["runway"] is None else int(x["runway"] >= 4)),
        line("Relative strength versus small caps", "?" if f["rs"] is None else f"{f['rs'] * 100:+.0f}% over 20 days", -1 if rs is None else int(rs)),
        line("Market", "?" if mkt is None else ("Supportive" if mkt["ok"] else "Weak") + f" (VIX {mkt['vix']:.0f})", -1 if mk is None else int(mk)),
    ]
    return score, neg, severe, lines


def stage3(x, f, intra, price, opt, iv_up):
    above = None if not intra or intra["vwap"] is None else price >= intra["vwap"]
    ma = 1.0 if f["sma50"] and f["p"] > f["sma20"] and f["p"] > f["sma50"] else .5 if f["p"] > f["sma20"] else 0.0
    ft = f["vol"] / x["flt"] if x["flt"] else None
    g = {
        "volume": (combine([(grade(f["rvol"], [(2, 1), (1.5, .6), (1.2, .25)]), .3), (grade(f["vol"] / f["avgv"], [(2, 1), (1.5, .6)]), .25),
                            (float(f["vol_acc"]), .15), (grade(ft, [(.35, 1), (.2, .8), (.1, .4)]), .2),
                            (grade(f["dvx"], [(2, 1), (1.5, .7), (1.2, .3)]), .1)]), 35),
        "price": (combine([(1.0 if f["hold"] else .7 if f["broke"] else 0.0, .2), (None if above is None else float(above), .12), (ma, .12),
                           (float(f["hhhl"]), .1), (grade(f["rs"], [(.15, 1), (.05, .6), (0, .3)]), .12),
                           (1.0 if f["mom"] == "Accelerating" else .5 if f["mom"] == "Steady" else 0.0, .1),
                           (float(f["gap_hold"]) if f["gap"] >= .03 else None, .05), (1.0 if f["retest"] else None, .04),
                           (1.0 if f["persist"] >= 4 else .6 if f["persist"] == 3 else 0.0, .15)]), 50),
        "options": (None if not opt else combine([(grade(opt["cp"], [(3, 1), (2, .7), (1.2, .3)]), .4),
                                                  (grade(opt["cvoi"], [(1, 1), (.5, .6), (.2, .3)]), .3),
                                                  (None if iv_up is None else float(iv_up), .3)]), 15),
    }
    score, cov = total(g)
    lines = [
        line("Relative volume", f"{f['rvol']:.1f}x", int(f["rvol"] >= 1.5)),
        line("Volume versus 20-day average", f"{f['vol'] / f['avgv']:.1f}x", int(f["vol"] > 2 * f["avgv"])),
        line("Rising volume with rising price", "Yes" if f["vol_acc"] else "No", int(f["vol_acc"])),
        line("Float turnover", "?" if ft is None else f"{ft * 100:.0f}% of float", -1 if ft is None else int(ft >= .2)),
        line("Dollar volume", "?" if f["dvx"] is None else f"{f['dvx']:.1f}x its 20-day average", -1 if f["dvx"] is None else int(f["dvx"] >= 1.5)),
        line("Resistance breakout", "Yes, and holding" if f["hold"] else "Yes" if f["broke"] else "No", int(f["broke"])),
        line("VWAP", "?" if above is None else ("Above" if above else "Below"), -1 if above is None else int(above)),
        line("Moving averages", "Above the 20 and 50-day" if ma == 1 else "Above the 20-day only" if ma == .5 else "Below", int(ma >= .5)),
        line("Price structure", "Higher highs and higher lows" if f["hhhl"] else "Mixed", int(f["hhhl"])),
        line("Momentum", f["mom"], int(f["mom"] != "Fading")),
        line("Buying pressure persistence", f"{f['persist']} of 5 days", int(f["persist"] >= 3)),
    ]
    if f["gap"] >= .03:
        lines.append(line("Gap-up", "Holding" if f["gap_hold"] else "Faded", int(f["gap_hold"])))
    if f["retest"]:
        lines.append(line("Breakout retest", "Old resistance is holding as support", 1))
    if opt:
        lines.append(line("Call to put volume", fnum(opt["cp"]), -1 if opt["cp"] is None else int(opt["cp"] >= 2)))
        lines.append(line("Call volume to open interest", fnum(opt["cvoi"], 2), -1 if opt["cvoi"] is None else int(opt["cvoi"] >= .5)))
        if iv_up is not None:
            lines.append(line("Implied volatility", f"{opt['iv'] * 100:.0f}% ({'Up' if iv_up else 'Not rising'})", int(iv_up)))
    else:
        lines.append(line("Options activity", "No usable options data", -1))
    return score, cov, lines


def plan(f, price, dtc):
    stop = max(min(f["swing5"], f["hi20"]) * 0.98, price - 2.5 * f["atr"])
    stop = min(max(stop, price * 0.75), price * 0.97)
    r = price - stop
    res = [v for v in (f["high60"], f["hi20"]) if v > price * 1.01]
    t1 = price + 2 * r
    if res:
        t1 = min(t1, min(res))
    t2 = max(price + 3.5 * r, f["high60"])
    return {"entry": round(price, 4), "t1": round(t1, 4), "t2": round(t2, 4), "stop": round(stop, 4),
            "t1_pct": round((t1 / price - 1) * 100, 1), "t2_pct": round((t2 / price - 1) * 100, 1),
            "stop_pct": round((stop / price - 1) * 100, 1), "rr": round((t1 - price) / r, 2),
            "hold_days": int(min(10, max(2, round(dtc or 3)))), "size_per_10k": int(100 // r) if r > 0 else None}


def stage4(x, f, pl, neg_severe, mkt, V, E, C, bad):
    flags, q = [], 100.0
    ext = f["ext"] or 0
    if ext > 2:
        q -= 15 * (ext - 2)
        flags.append(f"Extended: {ext:.1f} ATR above the 20-day average")
    if pl["rr"] < 2:
        q -= 20 * (2 - pl["rr"])
        flags.append(f"Resistance close above: reward to risk {pl['rr']:.1f}")
    if x["bid"] and x["ask"] and x["ask"] > 0:
        spread = (x["ask"] - x["bid"]) / x["ask"]
        if spread > .02:
            q -= 10
            flags.append(f"Wide spread: {spread * 100:.1f}%")
    thin = f["dollarvol"] < 300_000
    if thin:
        q -= 30
        flags.append("Thin trading: under $300K a day")
    if x["earn"] is not None and 0 <= x["earn"] <= 3:
        q -= 15
        flags.append("Earnings within 3 days: event risk")
    q = max(0, round(q))
    hostile = mkt is not None and not mkt["ok"] and mkt["vix"] > 30
    block = []
    if V < 60:
        block.append(f"Vulnerability score is {V}, needs 60")
    if E < 55:
        block.append(f"Confirmation score is {E}, needs 55")
    if C < 40:
        block.append(f"Catalyst and market score is {C}, needs 40")
    if pl["rr"] < 1.5:
        block.append("Resistance is too close above for the risk")
    if ext > 3.5:
        block.append("Price is extended above its 20-day average")
    if thin:
        block.append("Trading is thin")
    if hostile:
        block.append("Market conditions are hostile")
    rej = []
    if neg_severe:
        rej.append("A serious risk was flagged (see warnings)")
    if f["dollarvol"] < 150_000:
        rej.append("Trading is under $150K a day")
    if V < 45:
        rej.append(f"Vulnerability score is {V}, below 45")
    if bad:
        d, why = "Data check failed", ["The data looks unreliable (see warnings)"]
    elif rej:
        d, why = "Reject", rej
    elif not block:
        d, why = "Qualified entry", []
    elif V >= 55 and (E >= 35 or C >= 50):
        d, why = "Watchlist", block
    else:
        d, why = "Wait", block
    return q, d, flags, why


def stage5(f, intra, price, fee_ch):
    below = bool(intra and intra["vwap"] and price < intra["vwap"])
    if (f["ext"] or 0) > 4 or f["diverge"] or f["failed"] or (f["spike5"] > .4 and below) or (fee_ch is not None and fee_ch < -.3):
        return "Exhaustion risk"
    if below or (f["p"] < (f["sma20"] or 0) and f["rvol"] < 1):
        return "Weakening"
    if f["rvol"] >= 1.5 and f["broke"] and f["roc5"] > 0 and not below:
        return "Active"
    return "Developing"


def market_context():
    b = bars(["SPY", "IWM", "^VIX"], "1y", "1d")
    if "SPY" not in b or "^VIX" not in b:
        return None, None
    spy = b["SPY"]["c"]
    vix = b["^VIX"]["c"][-1]
    s50 = sma(spy, 50)
    return {"ok": bool(s50 and spy[-1] > s50 and vix < 28), "vix": vix}, (b["IWM"]["c"] if "IWM" in b else None)


# ---------- main ----------
UNREL_SI = {"Short float", "Days to cover", "Short interest", "Short interest acceleration", "Short interest history"}
UNREL_FLOAT = {"Free float", "Shares available to borrow", "Float turnover"}
RANK = {"Qualified entry": 0, "Watchlist": 1, "Wait": 2, "Data check failed": 3, "Reject": 4}


def recently_ran(minutes=120):
    """True when a scheduled run finds data that is already fresh (the backup schedule fired after the main one)."""
    if os.environ.get("GITHUB_EVENT_NAME") != "schedule" and os.environ.get("RUN_SOURCE") != "external":
        return False
    try:
        a = open(f"{DOCS}/last_scan.txt").read().strip()
        t = dt.datetime.strptime(a, "%Y-%m-%d %H:%M UTC").replace(tzinfo=dt.timezone.utc)
        return (dt.datetime.now(dt.timezone.utc) - t).total_seconds() < minutes * 60
    except Exception:
        return False


def main():
    if recently_ran():
        print("Skipped: the data is already less than 2 hours old")
        return
    now = dt.datetime.now(dt.timezone.utc)
    run = now.strftime("%Y-%m-%dT%H:%MZ")
    session = "Pre-market" if now.hour < 14 else "After-hours" if now.hour >= 20 else "Regular hours"
    fees, avail = ib_fees()
    print("IBKR rows with a borrow fee:", len(fees), "(0 means the download or parsing failed)")
    fh = load(FEES_H, {})
    if not fh:                                            # carry over the older daily fee history if present
        for d, m in load(OLD_H, {}).items():
            fh[d + "T00:00Z"] = {s: [f, None] for s, f in m.items()}
    sh = load(SYM_H, {})
    model = learn.load_model()            # trained weights from the private data repo (None until it exists)
    mkt, iw = market_context()
    ciks = sec_ciks()
    print("SEC tickers loaded:", len(ciks), "(0 means the SEC request was blocked or failed)")
    svr = finra_short_volume()

    try:
        uni = tv_universe()
    except Exception as e:
        print("TradingView failed, using IBKR list:", e)
        uni = {s: {"rv": None} for s, f in fees.items() if f >= MIN_FEE}
    keep = set(uni) | {s for s, f in fees.items() if f >= 20}      # the scan universe plus any heavily borrowed symbol
    fh[run] = {s: [fees[s], avail.get(s)] for s in keep if s in fees}
    for r in sorted(fh)[:-KEEP_RUNS]:
        del fh[r]
    order = sorted(uni, key=lambda s: (-(fees.get(s, 0) >= MIN_FEE), -fees.get(s, 0), -(uni[s]["rv"] or 0)))[:MAX_CHECK]

    infos = []
    for s in order:
        try:
            x = yahoo_info(s)
        except Exception:
            continue
        if x["price"] and MIN_PRICE <= x["price"] <= MAX_PRICE and (x["sf"] or 0) >= PRE_SF and (x["avgvol"] or 0) >= MIN_AVG_VOL:
            infos.append(x)
        time.sleep(0.3)
    print("stage 1 candidates", len(infos))
    syms = [x["t"] for x in infos]
    daily, intr = bars(syms, "1y", "1d"), bars(syms, "5d", "5m", prepost=True)
    peers = [x["flt"] for x in infos if x["flt"]
             and not ((x.get("avgvol10") or x["avgvol"] or 0) / x["flt"] > 1.0 or (x["shares"] and x["flt"] > x["shares"] * 1.05))]

    out, counts, today, logrows = [], {k: 0 for k in RANK}, dt.date.today(), []
    cov, deep_n, why_counts = {k: 0 for k in ("borrow fee", "shares available", "short sale volume", "earnings date", "offerings", "news", "options")}, 0, {}
    for x in infos:
        s = x["t"]
        try:
            f = daily_features(daily[s], iw) if s in daily else None
            if not f:
                continue
            bad, notes, fix = data_checks(x, f, recent_split(s))
            if (today - dt.date.fromisoformat(daily[s]["t"][-1])).days > 6:
                bad.add("price")
                notes.append("Data check: Price history is out of date")
            for n in notes:
                k = re.sub(r"\d+(\.\d+)?", "#", n)
                why_counts[k] = why_counts.get(k, 0) + 1
            x2 = dict(x)
            if "sf" in fix:
                x2["sf"] = fix["sf"]
            if "float" in bad:
                x2["flt"] = None
            if "si" in bad:
                x2.update(sf=None, dtc=None, siso=None, ss=None, ssp=None)
            it = intraday(intr.get(s))
            price = it["last"] if it else f["p"]
            symh = sh.setdefault(s, {})
            fee, av = fees.get(s), avail.get(s)
            fee_ch, av_ch = hist_trend(fh, run, s, 0, fee), hist_trend(fh, run, s, 1, av)
            si = si_info(symh, x2)
            rs_ = svr.get(s)
            V, vcov, l1, avp = stage1(x2, f, fee, fee_ch, av, av_ch, si, peers, (rs_[0], mean(rs_)) if rs_ else None)
            V = V or 0
            news = opt = off = None
            deep = V >= 45 and not bad
            if deep:
                deep_n += 1
                news, opt, off = news_flags(s), options_stats(s), edgar_offerings(ciks.get(s))
                cov["offerings"] += off is not None
                cov["news"] += news is not None
                cov["options"] += opt is not None
            iv_up = None
            if opt and opt["iv"]:
                ivh = symh.setdefault("iv", {})
                prev = [ivh[k] for k in sorted(ivh)][-10:]
                iv_up = None if len(prev) < 3 else opt["iv"] > mean(prev) * 1.05
                ivh[run] = round(opt["iv"], 3)
                symh["iv"] = {k: ivh[k] for k in sorted(ivh)[-KEEP_RUNS:]}
            C, neg, severe, l2 = stage2(x2, news, mkt, f, off)
            E, ecov, l3 = stage3(x2, f, it, price, opt, iv_up)
            E = E or 0
            if not deep:
                for ln in l2 + l3:
                    if ln[2] == -1 and ln[0] in ("Options activity", "Positive headlines (unverified)", "Share offerings (90 days)"):
                        ln[1] = "Not checked"
            pl = plan(f, price, x2["dtc"])
            Q, dec, flags, why = stage4(x2, f, pl, severe, mkt, V, E, C, bad)
            counts[dec] += 1
            score_total = round(.4 * V + .15 * C + .3 * E + .15 * Q)
            fl_ = x2["flt"]
            feat = {"sf": x2["sf"], "dtc": x2["dtc"], "siso": x2["siso"], "si_trend": {"Up": 1, "Down": -1, "Flat": 0}.get(si["trend"]),
                    "fee": fee, "fee_ch": fee_ch, "avail_pct": (av / fl_) if av is not None and fl_ else None,
                    "flt_m": fl_ / 1e6 if fl_ else None, "sv": rs_[0] if rs_ else None, "shortloss": f["shortloss"], "rvol": f["rvol"],
                    "ft": (f["vol"] / fl_) if fl_ else None, "dvx": f["dvx"], "brk": 2 if f["hold"] else 1 if f["broke"] else 0,
                    "vwap": None if not it or it["vwap"] is None else float(price >= it["vwap"]),
                    "ma": 1.0 if f["sma50"] and f["p"] > f["sma20"] and f["p"] > f["sma50"] else .5 if f["p"] > f["sma20"] else 0.0,
                    "mom": {"Accelerating": 1, "Steady": 0, "Fading": -1}[f["mom"]], "persist": f["persist"], "rs": f["rs"],
                    "ext": f["ext"], "ret5": f["roc5"], "earn": x2["earn"], "off": off, "runway": x2["runway"],
                    "mkt": None if mkt is None else float(mkt["ok"]), "price": price, "dollarvol_m": f["dollarvol"] / 1e6}
            feat = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in feat.items()}
            est = learn.predict_all(model, feat)
            logrows.append({"t": s, "price": round(price, 4), "decision": dec, "score": score_total, "feat": feat,
                            "plan": {"entry": pl["entry"], "t1": pl["t1"], "stop": pl["stop"], "rr": pl["rr"]}})
            cov["borrow fee"] += fee is not None
            cov["shares available"] += av is not None
            cov["short sale volume"] += bool(rs_)
            cov["earnings date"] += x["earn"] is not None
            for ln in l1 + l3:
                if ln[2] == -1 and ((ln[0] in UNREL_SI and "si" in bad) or (ln[0] in UNREL_FLOAT and "float" in bad)):
                    ln[1] = "Unreliable"
            hr = symh.setdefault("run", {})
            hr[run] = {"p": round(price, 4), "vol": f["vol"], "rvol": round(f["rvol"], 2), "fee": fee, "avail": av}
            symh["run"] = {k: hr[k] for k in sorted(hr)[-KEEP_RUNS:]}
            out.append({"t": s, "name": x["name"], "price": round(price, 4), "decision": dec, "why": why,
                        "progress": stage5(f, it, price, fee_ch),
                        "score": score_total, "est": est,
                        "scores": {"vulnerability": V, "catalyst": C, "confirmation": E, "entry": Q},
                        "coverage": {"vulnerability": vcov, "confirmation": ecov}, "plan": pl, "setup": l1, "confirm": l3, "context": l2,
                        "warnings": notes + neg + flags})
        except Exception as e:
            print("skipped", s, e)
    out.sort(key=lambda r: (RANK[r["decision"]], -r["score"]))
    out = [r for r in out if RANK[r["decision"]] <= 2] + [r for r in out if RANK[r["decision"]] > 2][:300]
    save(FEES_H, fh)
    save(SYM_H, sh)
    try:
        print("Logged for learning:", learn.log_run(run, session, logrows), len(logrows), "rows")
    except Exception as e:
        print("Logging failed:", e)
    secure.write_public(DOCS, "data", {"asof": now.strftime("%Y-%m-%d %H:%M UTC"), "session": session,
                                       "market": mkt, "counts": counts,
                                       "model": None if not model else {k: model.get(k) for k in ("ready", "n", "pos", "trained")},
                                       "stocks": out})
    open(f"{DOCS}/last_scan.txt", "w").write(now.strftime("%Y-%m-%d %H:%M UTC"))
    try:
        if os.path.isdir(learn.DATA):
            save(os.path.join(learn.DATA, "squeeze_list.json"), {"asof": now.strftime("%Y-%m-%d %H:%M UTC"),
                 "stocks": {r["t"]: {"decision": r["decision"], "score": r["score"], "progress": r["progress"]} for r in out if RANK[r["decision"]] <= 1}})
    except Exception as e:
        print("squeeze_list failed:", e)
    print("saved", len(out), counts)
    n_rated = sum(counts.values())
    print(f"Values found, out of {n_rated} rated stocks:", {k: v for k, v in cov.items() if k not in ("offerings", "news", "options")})
    print(f"Values found, out of {deep_n} stocks checked in depth:", {k: cov[k] for k in ("offerings", "news", "options")})
    print("Data check reasons:", dict(sorted(why_counts.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()

"""Outcome tracker and squeeze model. Pure Python, no extra packages.

python learn.py outcomes   fills in what happened 10 trading days after each logged scan
python learn.py train      trains the model, writes model.json, report.json and docs/performance.json

Logs, outcomes, model and your trades live in the private data repo (folder "data" in the workflow)."""
import datetime as dt, glob, json, math, os, sys

DATA = os.environ.get("DATA_DIR", "data")
PUBLIC = "docs"
HORIZON = 10
LABELS = {"sq25": 0.25, "sq50": 0.50}          # a squeeze = the high reaches +25% / +50% within 10 trading days
MIN_ROWS, MIN_POS, MIN_AUC = 500, 25, 0.60
TRADE_UP, TRADE_DN = 0.25, -0.10               # tradable label: the high reaches +25% before the low reaches -10% (same day counts as the stop first)
MODEL_LABELS = ["sq25", "sq50", "win25"]       # sq25/sq50 are kept for continuity; win25 is the one that can actually be traded
FOLDS = 5
LAMS = (0.01, 0.1)                             # regularization strengths compared by cross-validation
# A short list picked for what a squeeze needs (short supply, a small float, volume arriving, price strength, room to run). The full list is
# compared against it by cross-validation and the better one is used, because ~130 weights on ~110 squeezing tickers over-fits.
CORE = ["sf", "dtc", "siso", "fee", "avail_pct", "flt_m", "rvol", "ft", "brk", "vwap", "ext", "off", "runway", "ret5"]

# Bucket edges: a value below edges[0] is bucket 0, below edges[1] is bucket 1, and so on.
BINS = {
    "sf": [20, 25, 30, 40], "dtc": [3, 5, 8, 12], "siso": [8, 12, 18], "si_trend": [-0.5, 0.5],
    "fee": [1, 5, 20, 50], "fee_ch": [-0.1, 0.1, 0.5], "avail_pct": [0.002, 0.005, 0.01, 0.03],
    "flt_m": [10, 20, 50, 100, 300], "sv": [0.45, 0.5, 0.55, 0.6], "shortloss": [-0.2, -0.05, 0.05, 0.2],
    "rvol": [0.8, 1.2, 1.5, 2, 3], "ft": [0.05, 0.1, 0.2, 0.35], "dvx": [0.8, 1.2, 1.5, 2],
    "brk": [0.5, 1.5], "vwap": [0.5], "ma": [0.25, 0.75], "mom": [-0.5, 0.5], "persist": [2, 3, 4],
    "rs": [-0.1, 0, 0.1], "ext": [0, 1, 2, 3.5], "ret5": [-0.1, 0, 0.1, 0.3], "earn": [3, 14, 45],
    "off": [0.5, 1.5], "runway": [1, 2, 4, 8], "mkt": [0.5], "price": [0.5, 1, 2, 5],
    "dollarvol_m": [0.3, 1, 3, 10],
}
SCORE_BUCKETS = [(70, 101, "70 and above"), (60, 70, "60 to 69"), (50, 60, "50 to 59"), (40, 50, "40 to 49"), (0, 40, "Below 40")]


# ---------- features and model ----------
def encode(feat, keys=None):
    cols = []
    for k, edges in BINS.items():
        if keys is not None and k not in keys:
            continue
        v = feat.get(k)
        if v is None:
            cols.append(f"{k}|na")
            continue
        i = 0
        while i < len(edges) and v >= edges[i]:
            i += 1
        cols.append(f"{k}|{i}")
    return cols


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def fit_py(rows, y, lam=0.01, iters=300, lr=0.5):
    """Regularized logistic regression with AdaGrad. rows: lists of column names; y: 0/1."""
    idx, X = {}, []
    for cols in rows:
        X.append([idx.setdefault(c, len(idx)) for c in cols])
    n, m = len(y), len(idx)
    w, G = [0.0] * m, [1e-8] * m
    p0 = min(1 - 1e-4, max(1e-4, sum(y) / n))
    b, Gb = math.log(p0 / (1 - p0)), 1e-8
    for _ in range(iters):
        g, gb = [0.0] * m, 0.0
        for r, yy in zip(X, y):
            e = sigmoid(b + sum(w[i] for i in r)) - yy
            gb += e
            for i in r:
                g[i] += e
        gb /= n
        Gb += gb * gb
        b -= lr * gb / math.sqrt(Gb)
        for i in range(m):
            gi = g[i] / n + lam * w[i]
            G[i] += gi * gi
            w[i] -= lr * gi / math.sqrt(G[i])
    return {c: round(w[i], 4) for c, i in idx.items() if abs(w[i]) > 1e-3}, round(b, 4)


def fit(rows, y, lam=0.01, iters=300, lr=0.5):
    """Regularized logistic regression with AdaGrad (uses numpy when available, otherwise plain Python)."""
    try:
        import numpy as np
    except ImportError:
        return fit_py(rows, y, lam, iters, lr)
    idx = {}
    pos = [[idx.setdefault(c, len(idx)) for c in cols] for cols in rows]
    n, m = len(y), len(idx)
    X = np.zeros((n, m), dtype=np.float32)
    for r, ci in enumerate(pos):
        X[r, ci] = 1.0
    yv = np.asarray(y, dtype=np.float64)
    w, G = np.zeros(m), np.full(m, 1e-8)
    p0 = min(1 - 1e-4, max(1e-4, float(yv.mean())))
    b, Gb = math.log(p0 / (1 - p0)), 1e-8
    for _ in range(iters):
        e = 1.0 / (1.0 + np.exp(-np.clip(X @ w + b, -30, 30))) - yv
        gb = float(e.mean())
        g = X.T @ e / n + lam * w
        Gb += gb * gb
        b -= lr * gb / math.sqrt(Gb)
        G += g * g
        w -= lr * g / np.sqrt(G)
    return {c: round(float(w[i]), 4) for c, i in idx.items() if abs(w[i]) > 1e-3}, round(b, 4)


def predict_one(w, b, feat, keys=None):
    return sigmoid(b + sum(w.get(c, 0.0) for c in encode(feat, keys)))


def predict_all(model, feat):
    """Estimated chance of a +25% and a +50% squeeze within 10 trading days, or None without a model."""
    if not model or "w" not in model:
        return None
    out, keys = {}, model.get("keys")                       # "keys" is absent in models trained before the feature list was reduced
    for name, key in (("sq25", "p25"), ("sq50", "p50"), ("win25", "pw")):
        if name in model["w"]:
            out[key] = round(predict_one(model["w"][name], model["bias"][name], feat, keys), 4)
    return out or None


def auc(y, p):
    order = sorted(range(len(p)), key=lambda i: p[i])
    ranks, i = [0.0] * len(p), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and p[order[j + 1]] == p[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    n1 = sum(y)
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return None
    return (sum(r for r, yy in zip(ranks, y) if yy) - n1 * (n1 + 1) / 2) / (n1 * n0)


# ---------- logs, outcomes ----------
def load_json(path, default):
    try:
        return json.load(open(path))
    except Exception:
        return default


def save_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    json.dump(obj, open(path, "w"), separators=(",", ":"))


def load_model():
    return load_json(os.path.join(DATA, "model.json"), None) if os.path.isdir(DATA) else None


def log_run(run, session, rows):
    """Save every rated stock of this scan (raw feature values) for later learning."""
    if not os.path.isdir(DATA):
        return False
    save_json(os.path.join(DATA, "logs", run.replace(":", "") + ".json"), {"run": run, "session": session, "rows": rows})
    return True


def outcome_from_bars(p0, plan, bars):
    """bars: (date, open, high, low, close) for the trading days after the scan."""
    if len(bars) < HORIZON or not p0 or p0 <= 0:
        return None
    b = bars[:HORIZON]
    o = {"ret1": b[0][4] / p0 - 1, "ret5": b[4][4] / p0 - 1, "ret10": b[9][4] / p0 - 1,
         "maxg": max(x[2] for x in b) / p0 - 1, "maxdd": min(x[3] for x in b) / p0 - 1}
    for name, thr in LABELS.items():
        o[name] = int(o["maxg"] >= thr)
    fx = "none"                                                # +25% before -10%, judged day by day (a day that touches both counts as the stop)
    for x in b:
        if x[3] / p0 - 1 <= TRADE_DN:
            fx = "stop"
            break
        if x[2] / p0 - 1 >= TRADE_UP:
            fx = "target"
            break
    o["win25"] = int(fx == "target")
    o["Rf"] = -1.0 if fx == "stop" else (TRADE_UP / -TRADE_DN) if fx == "target" else (b[9][4] / p0 - 1) / -TRADE_DN
    stop, t1 = (plan or {}).get("stop"), (plan or {}).get("t1")
    first, R = "none", None
    risk = (p0 - stop) if stop else None
    if stop and t1 and risk and risk > 0:
        for x in b:
            if x[3] <= stop:                       # if both levels were touched the same day, count the stop first
                first = "stop"
                break
            if x[2] >= t1:
                first = "target"
                break
        R = -1.0 if first == "stop" else (t1 - p0) / risk if first == "target" else (b[9][4] - p0) / risk
    o["first"], o["R"] = first, R
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()}


def fetch_bars(tickers):
    import yfinance as yf
    out = {}
    tickers = sorted(tickers)
    for i in range(0, len(tickers), 100):
        ch = tickers[i:i + 100]
        try:
            df = yf.download(ch, period="3mo", interval="1d", group_by="ticker", auto_adjust=False, progress=False, threads=True)
        except Exception as e:
            print("download failed", e)
            continue
        for t in ch:
            try:
                d = (df[t] if len(ch) > 1 else df).dropna()
                out[t] = [(ts.date().isoformat(), float(r.Open), float(r.High), float(r.Low), float(r.Close)) for ts, r in d.iterrows()]
            except Exception:
                pass
    return out


def fill_outcomes(bars_fn=fetch_bars, today=None):
    today = today or dt.date.today()
    outs = load_json(os.path.join(DATA, "outcomes.json"), {})
    pending = []
    for path in sorted(glob.glob(os.path.join(DATA, "logs", "*.json"))):
        lg = load_json(path, None)
        if not lg:
            continue
        rd = dt.date.fromisoformat(lg["run"][:10])
        if (today - rd).days < 15:
            continue
        for r in lg["rows"]:
            k = f"{lg['run']}|{r['t']}"
            if k not in outs or ("win25" not in outs[k] and (today - rd).days <= 75):      # older outcomes get the new tradable label added (bars go back 3 months)
                pending.append((lg, rd, r))
    print("outcomes pending:", len(pending))
    if not pending:
        return 0
    bars = bars_fn({r["t"] for _, _, r in pending})
    done = 0
    for lg, rd, r in pending:
        seq = bars.get(r["t"]) or []
        pre = lg.get("session") == "Pre-market"
        after = [b for b in seq if (b[0] >= rd.isoformat() if pre else b[0] > rd.isoformat())]
        o = outcome_from_bars(r["price"], r.get("plan"), after)
        if o:
            k = f"{lg['run']}|{r['t']}"
            if k in outs:
                outs[k].update({x: o[x] for x in ("win25", "Rf")})      # existing numbers are never overwritten, only the new fields are added
            else:
                outs[k] = o
            done += 1
    save_json(os.path.join(DATA, "outcomes.json"), outs)
    print("outcomes filled:", done)
    return done


def load_dataset():
    outs = load_json(os.path.join(DATA, "outcomes.json"), {})
    rows = []
    for path in sorted(glob.glob(os.path.join(DATA, "logs", "*.json"))):
        lg = load_json(path, None)
        for r in (lg or {}).get("rows", []):
            o = outs.get(f"{lg['run']}|{r['t']}")
            if o:
                rows.append({"run": lg["run"], "t": r["t"], "score": r.get("score"), "decision": r.get("decision"), "feat": r["feat"], "o": o})
    return rows


# ---------- reports ----------
def summarize(rows):
    n = len(rows)
    if not n:
        return {"n": 0}
    def vals(k):
        return [r["o"][k] for r in rows if r["o"].get(k) is not None]
    def mean(k):
        v = vals(k)
        return round(sum(v) / len(v), 4) if v else None
    def med(k):
        v = sorted(vals(k))
        return round(v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2, 4) if v else None
    w = vals("win25")
    return {"n": n, "sq25": round(sum(r["o"]["sq25"] for r in rows) / n, 4), "sq50": round(sum(r["o"]["sq50"] for r in rows) / n, 4),
            "ret5": mean("ret5"), "ret10": mean("ret10"), "maxg": mean("maxg"),
            "target_first": round(sum(r["o"]["first"] == "target" for r in rows) / n, 4),
            "stop_first": round(sum(r["o"]["first"] == "stop" for r in rows) / n, 4), "avgR": mean("R"),
            "win25": round(sum(w) / len(w), 4) if w else None, "avgRf": mean("Rf"), "med_ret10": med("ret10")}


def tables(rows):
    by_score = {lab: summarize([r for r in rows if r["score"] is not None and lo <= r["score"] < hi]) for lo, hi, lab in SCORE_BUCKETS}
    by_dec = {d: summarize([r for r in rows if r["decision"] == d]) for d in sorted({r["decision"] for r in rows if r["decision"]})}
    return by_score, by_dec


def realized_trades():
    tr = load_json(os.path.join(DATA, "trades.json"), [])
    closed = [t for t in tr if t.get("sell") and t.get("bp")]
    res = []
    for t in closed:
        ret = t["sell"] / t["bp"] - 1
        res.append({"score": t.get("score"), "ret": ret, "R": (t["sell"] - t["bp"]) / (t["bp"] - t["stop"]) if t.get("stop") and t["bp"] > t["stop"] else None})
    out = {}
    for lo, hi, lab in SCORE_BUCKETS:
        g = [x for x in res if x["score"] is not None and lo <= x["score"] < hi]
        if g:
            out[lab] = {"n": len(g), "win_rate": round(sum(x["ret"] > 0 for x in g) / len(g), 3), "avg_ret": round(sum(x["ret"] for x in g) / len(g), 4)}
    return {"closed": len(closed), "by_score": out}


def dedupe(rows):
    """One row per stock per day (the earliest scan of that day). The same stock scanned 5 times in a day is one situation, not five."""
    seen, out = set(), []
    for r in sorted(rows, key=lambda r: r["run"]):
        k = (r["t"], r["run"][:10])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def fold_of(t):
    import zlib
    return zlib.crc32(t.encode()) % FOLDS


def grouped_cv(X, y, tick, lam):
    """Cross-validation where all rows of a stock are on the same side: the model is always scored on stocks it never saw. Returns the
    out-of-fold chances, in the order of the rows, or None if some fold cannot be fitted."""
    p = [None] * len(y)
    for f in range(FOLDS):
        tr = [i for i in range(len(y)) if fold_of(tick[i]) != f]
        te = [i for i in range(len(y)) if fold_of(tick[i]) == f]
        ytr = [y[i] for i in tr]
        if not te or sum(ytr) < 3 or sum(ytr) == len(ytr):
            return None
        w, b = fit([X[i] for i in tr], ytr, lam=lam)
        for i in te:
            p[i] = sigmoid(b + sum(w.get(c, 0.0) for c in X[i]))
    return p


def cv_report(y, p, tick):
    a = auc(y, p)
    top = sorted(range(len(p)), key=lambda i: -p[i])[:max(1, len(p) // 10)]
    folds = []
    for f in range(FOLDS):
        ix = [i for i in range(len(y)) if fold_of(tick[i]) == f]
        af = auc([y[i] for i in ix], [p[i] for i in ix]) if ix else None
        folds.append(None if af is None else round(af, 3))
    return {"auc": None if a is None else round(a, 3), "base": round(sum(y) / len(y), 4), "top10": round(sum(y[i] for i in top) / len(top), 4), "n": len(y), "folds": folds}


def train():
    rows = load_dataset()
    rows.sort(key=lambda r: r["run"])
    raw_n = len(rows)
    rows = dedupe(rows)                                        # the model learns from one row per stock per day
    n = len(rows)
    print("labeled rows:", raw_n, "| one per stock per day:", n, "| stocks:", len({r["t"] for r in rows}))
    model = {"trained": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "n": n, "n_raw": raw_n, "pos": {}, "val": {}, "w": {}, "bias": {}, "ready": False}
    tick = [r["t"] for r in rows]
    # a label is learned from the rows that have it (older outcomes get the tradable label added by "learn.py outcomes")
    idx = {nm: [i for i, r in enumerate(rows) if r["o"].get(nm) is not None] for nm in MODEL_LABELS}
    labels = [nm for nm in MODEL_LABELS if len(idx[nm]) >= min(30, n)]
    for nm in labels:
        model["pos"][nm] = sum(rows[i]["o"][nm] for i in idx[nm])
        if len(idx[nm]) < n:
            print(nm, "available for", len(idx[nm]), "of", n, "rows: trained on those only")
    sub = lambda nm, M: [M[i] for i in idx[nm]]
    # choose how big the model is by honest validation: all features or the short list, weaker or stronger regularization
    configs = [(None, lam) for lam in LAMS] + [(CORE, lam) for lam in LAMS]
    best = (None, LAMS[0])
    if n >= 200 and model["pos"].get("sq25", 0) >= 10:
        key_labels = [nm for nm in ("sq25", "win25") if nm in labels and model["pos"][nm] >= 10]
        cmp_, scores = [], []
        for keys, lam in configs:
            Xc = [encode(r["feat"], keys) for r in rows]
            aucs = []
            for nm in key_labels:
                yy = [rows[i]["o"][nm] for i in idx[nm]]
                pp = grouped_cv(sub(nm, Xc), yy, sub(nm, tick), lam)
                aucs.append(auc(yy, pp) if pp else None)
            sc = sum(a for a in aucs if a is not None) / max(1, sum(a is not None for a in aucs)) if any(a is not None for a in aucs) else 0
            cmp_.append({"features": "all" if keys is None else "short list", "lam": lam, "auc": round(sc, 3)})
            scores.append((sc, keys, lam))
        sc, keys, lam = max(scores, key=lambda x: x[0])
        best = (keys, lam)
        model["cv_compare"] = cmp_
        print("model size compared by stock-grouped validation:", cmp_)
    keys, lam = best
    model["keys"], model["lam"] = keys, lam
    X = [encode(r["feat"], keys) for r in rows]
    for nm in labels:
        y, Xn, tn = [rows[i]["o"][nm] for i in idx[nm]], sub(nm, X), sub(nm, tick)
        if len(y) < 30 or sum(y) < 3 or sum(y) == len(y):
            continue
        if len(y) >= 200 and sum(y) >= 10:
            pp = grouped_cv(Xn, y, tn, lam)
            if pp:
                model["val"][nm] = cv_report(y, pp, tn)
        model["w"][nm], model["bias"][nm] = fit(Xn, y, lam=lam)                          # final model uses all data
    # the older time-ordered check, kept only for comparison: its validation rows are mostly stocks the model has already seen
    cut = int(n * 0.8)
    yo = [r["o"]["sq25"] for r in rows] if "sq25" in labels and len(idx["sq25"]) == n else None
    if yo and n >= 200 and 0 < sum(yo[:cut]) < cut and sum(yo[cut:]) > 0:
        w, b = fit(X[:cut], yo[:cut], lam=lam)
        p = [sigmoid(b + sum(w.get(c, 0.0) for c in X[i])) for i in range(cut, n)]
        a = auc(yo[cut:], p)
        seen = {t for t in tick[:cut]}
        model["val_time"] = {"auc": None if a is None else round(a, 3), "n": n - cut, "share_seen_stocks": round(sum(t in seen for t in tick[cut:]) / (n - cut), 2)}
    v = model["val"].get("sq25", {})
    model["ready"] = bool(n >= MIN_ROWS and model["pos"].get("sq25", 0) >= MIN_POS and (v.get("auc") or 0) >= MIN_AUC)
    save_json(os.path.join(DATA, "model.json"), model)
    by_score, by_dec = tables(rows)
    allrows = load_dataset()
    report = {"asof": model["trained"], "labeled": n, "labeled_raw": raw_n, "all": summarize(rows), "by_score": by_score, "by_decision": by_dec,
              "all_scans": summarize(allrows), "model": {k: model.get(k) for k in ("n", "n_raw", "pos", "val", "val_time", "ready", "lam", "cv_compare")}, "your_trades": realized_trades()}
    save_json(os.path.join(DATA, "report.json"), report)
    import secure
    secure.write_public(PUBLIC, "performance", {k: report[k] for k in ("asof", "labeled", "all", "by_score", "by_decision", "model")})
    print("trained:", {k: model.get(k) for k in ("n", "n_raw", "pos", "val", "val_time", "lam", "ready")})


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "outcomes":
        fill_outcomes()
    elif cmd == "train":
        train()
    else:
        print(__doc__)

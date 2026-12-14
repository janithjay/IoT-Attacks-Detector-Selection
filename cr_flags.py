"""Build window flags on the 48 h session for every detector / feature set / calibration variant / seed.
Saves flags.pkl: {key: dict(f8=int8 flags, score=float32 scores (pooled only), thr, cost)}."""
import pickle, time, sys, numpy as np, pandas as pd
import cr_lib as L

D = L.Data()
te, tr, Ftr, Fte = D.te, D.tr, D.Ftr, D.Fte
SEEDS = [0, 1, 2, 3, 4]
OUT = {}
t0 = time.time()


def log(*a):
    print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)


def node_offsets(cols_mean=("c_mean", "c_max")):
    """Per-node baseline offset from the node's training normal data (median c_mean minus pooled median)."""
    idx = D.train_idx(lo=0.0, hi=1.0)
    s = Ftr.loc[idx, "c_mean"]; n = D.trn.loc[idx, "node_id"]
    pooled = float(np.nanmedian(s))
    return {int(k): float(np.nanmedian(v)) - pooled for k, v in s.groupby(n)}, pooled


OFF, POOLED_MED = node_offsets()


def apply_offset(F, nodes, off, cols, drift=None):
    X = F[cols].copy()
    o = np.array([off[int(k)] for k in nodes])
    if drift is not None:
        o = o + drift
    for c in ("c_mean", "c_max", "e_mean"):
        if c in X:
            X[c] = X[c].values - o
    return X


def flags_for(det, Xt):
    ok = Xt.notna().all(axis=1).values
    f = np.full(len(Xt), np.nan); s = np.full(len(Xt), np.nan, np.float32)
    sc = det.score(Xt.values[ok]); s[ok] = sc; f[ok] = sc > det.thr
    return f, s


def run_cfg(kind, cols, mode, seed, **kw):
    """Return dict(f8, score, thr, cost) for one configuration on the whole 48 h session."""
    detkw = {k: v for k, v in kw.items() if k in ("nu", "gmul", "nsub", "k", "act")}
    rule = kw.get("rule", "p99"); kmad = kw.get("kmad", 5.0)
    f = np.full(len(te), np.nan); s = np.full(len(te), np.nan, np.float32); thr = {}; cost = None
    if mode in ("pooled", "offset", "offset_adapt") or mode.startswith("loo"):
        nodes_fit = None
        test_nodes = D.nodes
        if mode.startswith("loo"):
            held = int(mode.split(":")[1]); nodes_fit = [n for n in D.nodes if n != held]; test_nodes = [held]
        ifit, ical = D.train_idx(nodes_fit, 0, 0.75), D.train_idx(nodes_fit, 0.75, 1.0)
        use_off = mode in ("offset", "offset_adapt") or kw.get("loo_offset", False)
        if use_off:
            Xf = apply_offset(Ftr.loc[ifit], D.trn.loc[ifit, "node_id"].values, OFF, cols)
            Xc = apply_offset(Ftr.loc[ical], D.trn.loc[ical, "node_id"].values, OFF, cols)
        else:
            Xf, Xc = Ftr.loc[ifit, cols], Ftr.loc[ical, cols]
        det = L.Det(kind, seed, **detkw).fit(Xf.dropna().values).calibrate(Xc.dropna().values, rule, kmad)
        cost = det.cost(len(cols)); thr["all"] = det.thr
        rows = np.where(np.isin(D.node_te, test_nodes))[0]
        Ft = Fte.iloc[rows]
        if use_off:
            Xt = apply_offset(Ft, D.node_te[rows], OFF, cols)
        else:
            Xt = Ft[cols]
        ff, ss = flags_for(det, Xt)
        if mode == "offset_adapt":
            # slow baseline adaptation: drift estimate from windows judged normal in a first pass
            alpha = kw.get("alpha", 1e-3)
            drift = np.zeros(len(rows))
            cm = Xt["c_mean"].values
            base = np.nanmedian(apply_offset(Ftr.loc[ical], D.trn.loc[ical, "node_id"].values, OFF, ["c_mean"])["c_mean"].values)
            for n in test_nodes:
                ii = np.where(D.node_te[rows] == n)[0]
                d = 0.0
                for j in ii:
                    drift[j] = d
                    if ff[j] == 0 and not np.isnan(cm[j]):
                        d += alpha * ((cm[j] - d) - base)
            Xt = apply_offset(Ft, D.node_te[rows], OFF, cols, drift=drift)
            ff, ss = flags_for(det, Xt)
        f[rows], s[rows] = ff, ss
    else:  # per-node variants
        for n in D.nodes:
            lo_fit, hi_fit, lo_cal = (0, 0.5, 0.5) if mode == "pernode_long" else (0, 0.75, 0.75)
            ifit, ical = D.train_idx([n], lo_fit, hi_fit), D.train_idx([n], lo_cal, 1.0)
            Xf, Xc = Ftr.loc[ifit, cols].dropna(), Ftr.loc[ical, cols].dropna()
            if mode == "pernode_clean":
                sd = Ftr.loc[ifit, "c_std"].dropna()
                lim = sd.median() + 5 * 1.4826 * (sd - sd.median()).abs().median()
                Xf = Xf[Ftr.loc[Xf.index, "c_std"] <= lim]; Xc = Xc[Ftr.loc[Xc.index, "c_std"] <= lim]
            r_ = "mad" if mode == "pernode_mad" else rule
            det = L.Det(kind, seed, **detkw).fit(Xf.values).calibrate(Xc.values, r_, kmad)
            thr[int(n)] = det.thr
            if n == D.nodes[0]:
                cost = det.cost(len(cols))
            rows = np.where(D.node_te == n)[0]
            ff, ss = flags_for(det, Fte.iloc[rows][cols]); f[rows], s[rows] = ff, ss
    return dict(f8=L.to_i8(f), score=s, thr=thr, cost=cost)


def hybrid(a, b):
    fa, fb = a["f8"].astype(int), b["f8"].astype(int)
    f8 = np.where((fa < 0) | (fb < 0), -1, np.maximum(fa, fb)).astype(np.int8)
    return dict(f8=f8, score=None, thr=None, cost=None)


def ewma_cfg(mode, lam=0.1):
    """EWMA of the per-reading current; threshold = 99th pct on calibration normal rows."""
    def ew(df):
        return df.groupby("seg")["absolute_current_ma"].transform(lambda x: x.ewm(alpha=lam, adjust=False).mean())
    etr, ete = ew(tr), ew(te)
    f = np.full(len(te), np.nan)
    groups = [None] if mode == "pooled" else D.nodes
    for g in groups:
        ical = D.train_idx(None if g is None else [g], 0.75, 1.0)
        thr = float(np.percentile(etr.loc[ical].values, 99))
        rows = np.arange(len(te)) if g is None else np.where(D.node_te == g)[0]
        f[rows] = ete.values[rows] > thr
    return dict(f8=L.to_i8(f), score=ete.values.astype(np.float32), thr=None, cost=dict(params=2, bytes=8, work="2 MAC"))


def cusum_z(mode):
    """Standardised per-reading current for CUSUM (median / MAD from calibration normal rows)."""
    z = np.full(len(te), np.nan)
    cur_tr = tr["absolute_current_ma"]; cur = te["absolute_current_ma"].values
    groups = [None] if mode == "pooled" else D.nodes
    for g in groups:
        ical = D.train_idx(None if g is None else [g], 0.0, 1.0)
        v = cur_tr.loc[ical].values
        med = np.median(v); sd = 1.4826 * np.median(np.abs(v - med))
        rows = np.arange(len(te)) if g is None else np.where(D.node_te == g)[0]
        z[rows] = (cur[rows] - med) / sd
    return z


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "main"
    if part == "main":
        for seed in SEEDS:
            for kind in ["AE", "OCSVM", "IF", "MEAN", "GAUSS", "KNN", "LOF"]:
                if kind in ("MEAN", "GAUSS") and seed > 0:
                    OUT[("C", "pooled", kind, seed)] = OUT[("C", "pooled", kind, 0)]; continue
                OUT[("C", "pooled", kind, seed)] = run_cfg(kind, L.COLS_C, "pooled", seed)
            OUT[("C", "pooled", "HYBRID", seed)] = hybrid(OUT[("C", "pooled", "AE", seed)], OUT[("C", "pooled", "MEAN", seed)])
            for kind in ["AE", "OCSVM", "IF", "GAUSS"]:
                OUT[("E", "pooled", kind, seed)] = run_cfg(kind, L.COLS_E, "pooled", seed)
            log("main seed", seed)
        OUT[("C", "pooled", "EWMA", 0)] = ewma_cfg("pooled")
        OUT[("C", "pernode", "EWMA", 0)] = ewma_cfg("pernode")
        pickle.dump(OUT, open("flags_main.pkl", "wb"))
    elif part == "calib":
        for seed in SEEDS:
            for kind in ["OCSVM", "AE", "MEAN"]:
                if kind == "MEAN" and seed > 0:
                    continue
                for mode in ["pernode", "pernode_clean", "pernode_long", "offset"]:
                    OUT[("C", mode, kind, seed)] = run_cfg(kind, L.COLS_C, mode, seed)
                for km in [3, 5, 8, 12]:
                    OUT[("C", f"pernode_mad{km}", kind, seed)] = run_cfg(kind, L.COLS_C, "pernode_mad", seed, kmad=km)
                for al in [1e-4, 1e-3, 1e-2]:
                    OUT[("C", f"offset_adapt{al:g}", kind, seed)] = run_cfg(kind, L.COLS_C, "offset_adapt", seed, alpha=al)
            for mode in ["pernode", "offset"]:
                OUT[("C", mode, "HYBRID", seed)] = hybrid(OUT[("C", mode, "AE", seed)], OUT[("C", mode, "MEAN", 0)])
            log("calib seed", seed)
        pickle.dump(OUT, open("flags_calib.pkl", "wb"))
    elif part == "loo":
        for seed in SEEDS:
            for kind in ["OCSVM", "AE", "MEAN"]:
                if kind == "MEAN" and seed > 0:
                    continue
                for held in D.nodes:
                    for off in (False, True):
                        r = run_cfg(kind, L.COLS_C, f"loo:{held}", seed, loo_offset=off)
                        OUT[("C", f"loo{'_off' if off else ''}:{held}", kind, seed)] = r
            log("loo seed", seed)
        pickle.dump(OUT, open("flags_loo.pkl", "wb"))
    elif part == "sens":
        for seed in SEEDS:
            for nu in [0.005, 0.01, 0.02, 0.05]:
                for gm in [0.5, 1.0, 2.0]:
                    OUT[("C", "pooled", f"OCSVM_nu{nu}_g{gm}", seed)] = run_cfg("OCSVM", L.COLS_C, "pooled", seed, nu=nu, gmul=gm)
            for ns in [2000, 8000]:
                OUT[("C", "pooled", f"OCSVM_n{ns}", seed)] = run_cfg("OCSVM", L.COLS_C, "pooled", seed, nsub=ns)
            # feature ablation inside set C (OCSVM): single features and drop-one
            for c in L.COLS_C:
                OUT[("abl", "only", c, seed)] = run_cfg("OCSVM", [c], "pooled", seed)
                OUT[("abl", "drop", c, seed)] = run_cfg("OCSVM", [x for x in L.COLS_C if x != c], "pooled", seed)
            # AE with tanh hidden layers (tests the ReLU-extrapolation explanation)
            OUT[("C", "pooled", "AE_tanh", seed)] = run_cfg("AE", L.COLS_C, "pooled", seed, act="tanh")
            log("sens seed", seed)
        for seed in [5, 6, 7, 8, 9]:   # extra seeds for the AE stability check
            OUT[("C", "pooled", "AE", seed)] = run_cfg("AE", L.COLS_C, "pooled", seed)
            OUT[("C", "pooled", "AE_tanh", seed)] = run_cfg("AE", L.COLS_C, "pooled", seed, act="tanh")
        pickle.dump(OUT, open("flags_sens.pkl", "wb"))

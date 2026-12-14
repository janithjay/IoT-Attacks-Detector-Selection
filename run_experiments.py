#!/usr/bin/env python3
"""ICISE 2026 study: lightweight one-class power side-channel detectors on PowerTrace-IoT.
Session-disjoint: train on the 12 h session, test on the separate 48 h session.
All numbers in the paper come from results.json written by this script."""
import json, time, warnings, itertools, sys
import numpy as np, pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPRegressor
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
import os
HERE = os.path.dirname(os.path.abspath(__file__))

warnings.filterwarnings("ignore")

ROOT = os.path.join(HERE, "data", "PowerTrace-IoT_dataset") + os.sep
W = 5              # readings per window (2 s per reading -> 10 s)
GAP = 10.0         # seconds; a larger gap starts a new segment
VAL_FRAC = 0.25    # last 25 % (by time) of each node's training normal data = validation
SEEDS = [0, 1, 2, 3, 4]
K_DEFAULT = 10     # persistence: counter >= 10 windows (20 s of sustained anomaly)
K_SWEEP = [1, 3, 5, 10, 15, 20, 30]
GRACE_S = 60       # trigger within this many s after an episode ends still counts for it
EXCLUDE = {"kamikaze", "disconnect"}   # single-reading labels: not sustained episodes
CLASSES = ["ddos", "exhaustion", "tampering", "spoofing_dht", "spoofing_mpu"]

def load(f):
    d = pd.read_csv(ROOT + f, parse_dates=["event_time"])
    if d["event_time"].dt.tz is not None:
        d["event_time"] = d["event_time"].dt.tz_convert(None)
    d["event_time"] = d["event_time"].astype("datetime64[ns]")
    d = d.sort_values(["node_id", "event_time"]).reset_index(drop=True)
    d["dt"] = d.groupby("node_id")["event_time"].diff().dt.total_seconds()
    d["seg"] = ((d["dt"].isna()) | (d["dt"] > GAP)).cumsum()
    return d

def features(d):
    g = d.groupby("seg")
    cur = d["absolute_current_ma"]
    r = lambda s: s.groupby(d["seg"]).rolling(W, min_periods=W)
    F = pd.DataFrame(index=d.index)
    # Set C: what a plain current sensor gives (current only)
    F["c_mean"] = r(cur).mean().reset_index(level=0, drop=True)
    F["c_std"] = r(cur).std().reset_index(level=0, drop=True)
    mx = r(cur).max().reset_index(level=0, drop=True); mn = r(cur).min().reset_index(level=0, drop=True)
    F["c_ptp"] = mx - mn
    F["c_max"] = mx
    F["c_mad"] = r(cur.groupby(d["seg"]).diff().abs()).mean().reset_index(level=0, drop=True)
    # Set E: statistics the node computes on the edge over each 2 s / 1000-sample window
    F["e_mean"] = F["c_mean"]
    F["e_sigma"] = r(d["current_variance_sigma_ma"]).mean().reset_index(level=0, drop=True)
    F["e_peak"] = r(d["peak_current_ma"]).mean().reset_index(level=0, drop=True)
    F["e_std"] = F["c_std"]
    return F

FSETS = {"C": ["c_mean", "c_std", "c_ptp", "c_mad", "c_max"],
         "E": ["e_mean", "e_sigma", "e_peak", "e_std"]}

def ae_model(d_in, seed):
    hid = (8, max(2, d_in - 2), 8)
    return MLPRegressor(hidden_layer_sizes=hid, activation="relu", solver="adam", batch_size=32,
                        learning_rate_init=1e-3, max_iter=60, early_stopping=True, validation_fraction=0.1,
                        n_iter_no_change=6, random_state=seed)

class Det:
    """One-class detector wrapper: fit on normal windows, score (higher = more anomalous)."""
    def __init__(self, kind, cols, seed):
        self.kind, self.cols, self.seed = kind, cols, seed
    def fit(self, Xtr, Xval):
        rng = np.random.default_rng(self.seed)
        self.sc = MinMaxScaler().fit(Xtr)
        A = self.sc.transform(Xtr)
        if self.kind == "AE":
            self.m = ae_model(A.shape[1], self.seed).fit(A, A)
        elif self.kind == "OCSVM":
            idx = rng.choice(len(A), size=min(4000, len(A)), replace=False)
            self.m = OneClassSVM(kernel="rbf", nu=0.01, gamma="scale").fit(A[idx])
        elif self.kind == "IF":
            self.m = IsolationForest(n_estimators=100, max_samples=256, random_state=self.seed).fit(A)
        elif self.kind == "MEAN":
            self.m = None
        self.thr = float(np.percentile(self.score(Xval), 99))
        return self
    def score(self, X):
        if self.kind == "MEAN":
            return X[:, 0].astype(float)          # first column is always the mean current
        A = self.sc.transform(X)
        if self.kind == "AE":
            return np.mean((A - self.m.predict(A)) ** 2, axis=1)
        if self.kind == "OCSVM":
            return -self.m.decision_function(A)
        if self.kind == "IF":
            return -self.m.score_samples(A)
    def flag(self, X):
        return self.score(X) > self.thr
    def cost(self):
        d = len(self.cols)
        if self.kind == "AE":
            p = sum(w.size for w in self.m.coefs_) + sum(b.size for b in self.m.intercepts_)
            return dict(params=int(p), bytes=int(4 * p), ops=f"{int(sum(w.size for w in self.m.coefs_))} MAC")
        if self.kind == "OCSVM":
            nsv = self.m.support_vectors_.shape[0]
            return dict(params=int(nsv * (d + 1)), bytes=int(4 * nsv * (d + 1) + 8), ops=f"{nsv*d} MAC + {nsv} exp", nsv=int(nsv))
        if self.kind == "IF":
            nodes = sum(t.tree_.node_count for t in self.m.estimators_)
            depth = np.mean([t.tree_.max_depth for t in self.m.estimators_])
            return dict(params=int(nodes), bytes=int(nodes * 8), ops=f"≤{int(round(100*depth))} comparisons", nodes=int(nodes))
        return dict(params=1, bytes=4, ops="1 comparison")

def episodes(d):
    lab = d["attack_state"].values
    out = []
    for node, sub in d.groupby("node_id"):
        s = sub["attack_state"]
        grp = (s != s.shift()).cumsum()
        for _, e in sub.groupby(grp):
            a = e["attack_state"].iloc[0]
            if a == "none" or a in EXCLUDE: continue
            out.append(dict(node=node, cls=a, t0=e["event_time"].iloc[0], t1=e["event_time"].iloc[-1], n=len(e)))
    return pd.DataFrame(out)

def triggers(d, flags, K):
    """Counter +1 on flagged window, -1 (floor 0) on normal window; trigger at K, then reset."""
    trig = []
    for node, idx in d.groupby("node_id").indices.items():
        c = 0
        f = flags[idx]; t = d["event_time"].values[idx]; seg = d["seg"].values[idx]
        prev_seg = None
        for i in range(len(idx)):
            if seg[i] != prev_seg: c = 0; prev_seg = seg[i]   # new segment after a gap: restart
            if np.isnan(f[i]): continue
            c = c + 1 if f[i] else max(c - 1, 0)
            if c >= K:
                trig.append((node, pd.Timestamp(t[i]))); c = 0
    return pd.DataFrame(trig, columns=["node", "t"])

def event_metrics(d, ep, flags, K):
    tr = triggers(d, flags, K)
    hours = d.groupby("node_id")["event_time"].agg(lambda s: (s.max() - s.min()).total_seconds() / 3600).sum()
    det, delay = {c: [] for c in CLASSES}, {c: [] for c in CLASSES}
    used = np.zeros(len(tr), bool)
    for _, e in ep.iterrows():
        m = (tr["node"] == e.node) & (tr["t"] >= e.t0) & (tr["t"] <= e.t1 + pd.Timedelta(seconds=GRACE_S))
        hit = m.any(); det[e.cls].append(hit)
        if hit:
            delay[e.cls].append((tr.loc[m, "t"].min() - e.t0).total_seconds())
        used |= m.values
    # triggers inside excluded short events or not linked to any episode are false alarms
    fa = int((~used).sum())
    return dict(recall={c: float(np.mean(det[c])) if det[c] else None for c in CLASSES},
                delay={c: float(np.median(delay[c])) if delay[c] else None for c in CLASSES},
                fa=fa, fa_per_day=fa / hours * 24, node_hours=float(hours))

def window_metrics(d, flags):
    lab = d["attack_state"].values; ok = ~np.isnan(flags)
    r = {c: float(np.mean(flags[ok & (lab == c)])) for c in CLASSES}
    r["none_fpr"] = float(np.mean(flags[ok & (lab == "none")]))
    return r

def run():
    t0 = time.time()
    tr, te = load("train_12h/power_readings_train.csv"), load("test_48h/power_readings_trimmed.csv")
    Ftr, Fte = features(tr), features(te)
    ep = episodes(te)
    res = dict(meta=dict(W=W, K_default=K_DEFAULT, seeds=SEEDS, grace_s=GRACE_S,
                         train_rows=len(tr), test_rows=len(te),
                         episodes={c: int((ep.cls == c).sum()) for c in CLASSES},
                         episode_median_s={c: float((ep[ep.cls == c].t1 - ep[ep.cls == c].t0).dt.total_seconds().median()) for c in CLASSES},
                         excluded_events={c: int((te.attack_state == c).sum()) for c in EXCLUDE},
                         class_mean_current_test={c: float(te[te.attack_state == c].absolute_current_ma.mean()) for c in CLASSES + ["none"]},
                         class_mean_current_train={c: float(tr[tr.attack_state == c].absolute_current_ma.mean()) for c in CLASSES + ["none"]},
                         node_normal_mean_train={int(k): float(v) for k, v in tr[tr.attack_state == "none"].groupby("node_id").absolute_current_ma.mean().items()},
                         node_normal_mean_test={int(k): float(v) for k, v in te[te.attack_state == "none"].groupby("node_id").absolute_current_ma.mean().items()}),
               runs=[])
    # normal training rows, split by time per node into fit / validation
    trn = tr[(tr.attack_state == "none")].copy()
    trn["rank"] = trn.groupby("node_id")["event_time"].rank(pct=True)
    fit_mask = (trn["rank"] <= 1 - VAL_FRAC); val_mask = ~fit_mask
    kinds = ["AE", "OCSVM", "IF", "MEAN"]
    for fs, cols in FSETS.items():
        for mode in ["pooled", "per-node"]:
            for seed in SEEDS:
                flags_by = {}
                costs = {}
                for kind in kinds:
                    if kind == "MEAN" and fs == "E":   # identical to set C (same mean current)
                        continue
                    flags = np.full(len(te), np.nan)
                    groups = [None] if mode == "pooled" else sorted(tr.node_id.unique())
                    for g in groups:
                        sel_tr = trn.index if g is None else trn.index[trn.node_id == g]
                        Xf = Ftr.loc[sel_tr[fit_mask.loc[sel_tr].values], cols].dropna().values
                        Xv = Ftr.loc[sel_tr[val_mask.loc[sel_tr].values], cols].dropna().values
                        det = Det(kind, cols, seed).fit(Xf, Xv)
                        te_idx = te.index if g is None else te.index[te.node_id == g]
                        Xt = Fte.loc[te_idx, cols]
                        okr = Xt.notna().all(axis=1).values
                        f = np.full(len(te_idx), np.nan); f[okr] = det.flag(Xt.values[okr])
                        flags[te_idx] = f
                        if g is None or g == 1: costs[kind] = det.cost()
                    flags_by[kind] = flags
                if fs == "C":
                    a, m = flags_by["AE"], flags_by["MEAN"]
                    flags_by["HYBRID"] = np.where(np.isnan(a) | np.isnan(m), np.nan, np.maximum(np.nan_to_num(a), np.nan_to_num(m)))
                for kind, flags in flags_by.items():
                    if (kind == "MEAN" or kind == "HYBRID") and seed != SEEDS[0] and kind == "MEAN":
                        pass
                    row = dict(fset=fs, mode=mode, seed=seed, det=kind, cost=costs.get(kind),
                               window=window_metrics(te, flags),
                               event={K: event_metrics(te, ep, flags, K) for K in K_SWEEP})
                    res["runs"].append(row)
                    e = row["event"][K_DEFAULT]
                    print(f"[{time.time()-t0:6.0f}s] {fs} {mode:8s} s{seed} {kind:6s} "
                          + " ".join(f"{c[:5]}={e['recall'][c]:.2f}" for c in CLASSES)
                          + f" FA/day={e['fa_per_day']:.2f} fpr={row['window']['none_fpr']:.4f}", flush=True)
    json.dump(res, open(os.path.join(HERE, "results", "results_submitted_version.json"), "w"), default=str, indent=1)
    print("saved results.json")

if __name__ == "__main__":
    run()

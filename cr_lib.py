"""Camera-ready analysis library for the ICISE 2026 paper (PowerTrace-IoT).
Protocol: models fitted on the 12 h training session (normal rows only, first 75 % by time per node),
thresholds from the last 25 %. The 48 h session is split at its midpoint: day 1 = validation (every
design choice is fixed here), day 2 = test (reported once)."""
import ctypes, numpy as np, pandas as pd
from scipy.stats import chi2
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPRegressor
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
import run_experiments as R
import os
HERE = os.path.dirname(os.path.abspath(__file__))


_lib = ctypes.CDLL(os.path.join(HERE, "counter.dll" if os.name == "nt" else "libcounter.so"))
_lib.counter.restype = ctypes.c_int64
_lib.cusum.restype = ctypes.c_int64
SUST = ["ddos", "exhaustion", "tampering"]
SPOOF = ["spoofing_dht", "spoofing_mpu"]
COLS_C = R.FSETS["C"]
COLS_E = R.FSETS["E"]
GRACE = pd.Timedelta(seconds=60)

# ---------------------------------------------------------------- data
class Data:
    def __init__(self):
        tr = R.load("train_12h/power_readings_train.csv")
        te = R.load("test_48h/power_readings_trimmed.csv")
        self.tr, self.te = tr, te
        self.Ftr, self.Fte = R.features(tr), R.features(te)
        ep = R.episodes(te)
        self.mid = te.event_time.min() + pd.Timedelta(hours=24)
        ep["day"] = np.where(ep.t0 < self.mid, 1, 2)
        ep["dur"] = (ep.t1 - ep.t0).dt.total_seconds()
        self.ep = ep
        te_day = np.where(te.event_time < self.mid, 1, 2)
        self.te_day = te_day
        # segment id that also breaks at the day boundary
        seg = te["seg"].values.astype(np.int64) * 2 + (te_day - 1)
        self.seg = seg
        trn = tr[tr.attack_state == "none"].copy()
        trn["rank"] = trn.groupby("node_id")["event_time"].rank(pct=True)
        self.trn = trn
        self.nodes = sorted(tr.node_id.unique())
        self.node_te = te.node_id.values
        self.t_te = te.event_time.values
        self.hours = {d: te[te_day == d].groupby("node_id").event_time.agg(
            lambda s: (s.max() - s.min()).total_seconds() / 3600).sum() for d in (1, 2)}
        self.hours_node = {d: te[te_day == d].groupby("node_id").event_time.agg(
            lambda s: (s.max() - s.min()).total_seconds() / 3600).to_dict() for d in (1, 2)}

    def train_idx(self, nodes=None, lo=0.0, hi=0.75):
        t = self.trn
        m = (t["rank"] > lo) & (t["rank"] <= hi)
        if nodes is not None:
            m &= t.node_id.isin(nodes)
        return t.index[m]


# ---------------------------------------------------------------- detectors
def ae_model(d_in, seed, act="relu"):
    return MLPRegressor(hidden_layer_sizes=(8, max(2, d_in - 2), 8), activation=act, solver="adam",
                        batch_size=32, learning_rate_init=1e-3, max_iter=60, early_stopping=True,
                        validation_fraction=0.1, n_iter_no_change=6, random_state=seed)


class Det:
    """Fit on normal windows; score() higher = more anomalous; threshold set by calibrate()."""
    def __init__(self, kind, seed=0, nu=0.01, gmul=1.0, nsub=4000, k=5, act="relu"):
        self.kind, self.seed, self.nu, self.gmul, self.nsub, self.k, self.act = kind, seed, nu, gmul, nsub, k, act

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        self.sc = MinMaxScaler().fit(X)
        A = self.sc.transform(X)
        sub = A[rng.choice(len(A), size=min(self.nsub, len(A)), replace=False)]
        kd = self.kind
        if kd == "AE":
            self.m = ae_model(A.shape[1], self.seed, self.act).fit(A, A)
        elif kd == "OCSVM":
            g = 1.0 / (A.shape[1] * sub.var()) * self.gmul      # sklearn "scale" times a multiplier
            self.gamma = g
            self.m = OneClassSVM(kernel="rbf", nu=self.nu, gamma=g).fit(sub)
        elif kd == "IF":
            self.m = IsolationForest(n_estimators=100, max_samples=256, random_state=self.seed).fit(A)
        elif kd == "GAUSS":
            self.mu = A.mean(0); self.P = np.linalg.pinv(np.cov(A.T))
        elif kd == "KNN":
            self.m = NearestNeighbors(n_neighbors=self.k).fit(sub)
        elif kd == "LOF":
            self.m = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(sub)
        return self

    def score(self, X):
        if self.kind == "MEAN":
            return X[:, 0].astype(float)
        A = self.sc.transform(X)
        kd = self.kind
        if kd == "AE":
            return np.mean((A - self.m.predict(A)) ** 2, axis=1)
        if kd == "OCSVM":
            return -self.m.decision_function(A)
        if kd == "IF":
            return -self.m.score_samples(A)
        if kd == "GAUSS":
            D = A - self.mu
            return np.einsum("ij,jk,ik->i", D, self.P, D)
        if kd == "KNN":
            out = np.empty(len(A))
            for i in range(0, len(A), 50000):
                dist, _ = self.m.kneighbors(A[i:i + 50000]); out[i:i + 50000] = dist.mean(1)
            return out
        if kd == "LOF":
            return -self.m.score_samples(A)

    def calibrate(self, Xc, rule="p99", kmad=5.0):
        s = self.score(Xc)
        if rule == "p99":
            self.thr = float(np.percentile(s, 99))
        else:
            med = np.median(s); mad = 1.4826 * np.median(np.abs(s - med))
            self.thr = float(med + kmad * mad)
        return self

    def cost(self, d):
        kd = self.kind
        if kd == "AE":
            p = sum(w.size for w in self.m.coefs_) + sum(b.size for b in self.m.intercepts_)
            return dict(params=int(p), bytes=4 * int(p), work=f"{sum(w.size for w in self.m.coefs_)} MAC")
        if kd == "OCSVM":
            n = self.m.support_vectors_.shape[0]
            return dict(params=n * (d + 1), bytes=4 * n * (d + 1) + 8, work=f"{n*d} MAC + {n} exp", nsv=int(n))
        if kd == "IF":
            nodes = sum(t.tree_.node_count for t in self.m.estimators_)
            return dict(params=int(nodes), bytes=8 * int(nodes), work="<=800 comparisons")
        if kd == "GAUSS":
            return dict(params=d + d * d, bytes=4 * (d + d * d), work=f"{d*d+d} MAC")
        if kd in ("KNN", "LOF"):
            return dict(params=self.nsub * d, bytes=4 * self.nsub * d, work=f"{self.nsub*d} sub/MAC")
        return dict(params=1, bytes=4, work="1 comparison")


# ---------------------------------------------------------------- evaluation
def to_i8(flags):
    f = np.full(len(flags), -1, np.int8)
    ok = ~np.isnan(flags)
    f[ok] = flags[ok].astype(np.int8)
    return f


def trigger_rows(D, f8, K, rows=None):
    """Return trigger row indices (into D.te) for the rows given (default all)."""
    if rows is None:
        rows = np.arange(len(f8))
    ff = np.ascontiguousarray(f8[rows]); sg = np.ascontiguousarray(D.seg[rows])
    out = np.empty(len(rows), np.int64)
    m = _lib.counter(ff.ctypes.data_as(ctypes.c_void_p), sg.ctypes.data_as(ctypes.c_void_p),
                     ctypes.c_int64(len(rows)), ctypes.c_int(K), out.ctypes.data_as(ctypes.c_void_p))
    return rows[out[:m]]


def cusum_rows(D, z, k, h, rows):
    zz = np.ascontiguousarray(z[rows].astype(np.float64)); sg = np.ascontiguousarray(D.seg[rows])
    out = np.empty(len(rows), np.int64)
    m = _lib.cusum(zz.ctypes.data_as(ctypes.c_void_p), sg.ctypes.data_as(ctypes.c_void_p),
                   ctypes.c_int64(len(rows)), ctypes.c_double(k), ctypes.c_double(h), out.ctypes.data_as(ctypes.c_void_p))
    return rows[out[:m]]


def score_triggers(D, trig, day, nodes=None):
    """Event metrics for one day from trigger row indices."""
    ep = D.ep[D.ep.day == day]
    if nodes is not None:
        ep = ep[ep.node.isin(nodes)]
    tn = D.node_te[trig]; tt = D.t_te[trig]
    used = np.zeros(len(trig), bool)
    res = {"hit": {}, "delay": {}}
    hits, delays = {c: [] for c in SUST + SPOOF}, {c: [] for c in SUST + SPOOF}
    for e in ep.itertuples():
        m = (tn == e.node) & (tt >= np.datetime64(e.t0)) & (tt <= np.datetime64(e.t1 + GRACE))
        h = bool(m.any()); hits[e.cls].append(h)
        if h:
            delays[e.cls].append((pd.Timestamp(tt[m].min()) - e.t0).total_seconds())
        used |= m
    fa = int((~used).sum())
    hours = D.hours[day] if nodes is None else sum(D.hours_node[day][n] for n in nodes)
    sust = sum(hits[c].count(True) for c in SUST); nsust = sum(len(hits[c]) for c in SUST)
    return dict(det={c: (sum(hits[c]), len(hits[c])) for c in SUST + SPOOF},
                sust=(sust, nsust), fa=fa, node_days=hours / 24, fa_day=fa / hours * 24,
                delay={c: (float(np.median(delays[c])) if delays[c] else None) for c in SUST + SPOOF},
                fa_upper=poisson_upper(fa) / (hours / 24))


def poisson_upper(n, conf=0.95):
    """Exact one-sided 95 % upper limit for a Poisson count (n=0 -> 3.0, the rule of three)."""
    return float(chi2.ppf(conf, 2 * (n + 1)) / 2)


def poisson_ci(n, conf=0.95):
    a = 1 - conf
    lo = 0.0 if n == 0 else chi2.ppf(a / 2, 2 * n) / 2
    hi = chi2.ppf(1 - a / 2, 2 * (n + 1)) / 2
    return float(lo), float(hi)


def day_rows(D, day, nodes=None):
    m = D.te_day == day
    if nodes is not None:
        m &= np.isin(D.node_te, nodes)
    return np.where(m)[0]


def select_K(D, f8, Ks=range(1, 31), day=1):
    """Smallest K with zero false alarms on the validation day; returns (K, metrics at K)."""
    rows = day_rows(D, day)
    for K in Ks:
        r = score_triggers(D, trigger_rows(D, f8, K, rows), day)
        if r["fa"] == 0:
            return K, r
    return None, r

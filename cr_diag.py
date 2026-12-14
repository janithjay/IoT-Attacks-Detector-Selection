"""Diagnostics asked for by Reviewer 3: node 3 spikes, pooled-threshold dilution, isolation forest and
autoencoder behaviour on inputs shifted beyond the training range."""
import json, numpy as np, pandas as pd
import cr_lib as L
from cr_flags import D

tr, Ftr = D.tr, D.Ftr
OUT = {}
cols = L.COLS_C

# 1. node 3 calibration spikes: where, how big, labelled what, near which attack labels
t3 = tr[tr.node_id == 3].copy()
cal3 = D.train_idx([3], 0.75, 1.0)
big = t3.loc[t3.index.isin(cal3) & (t3.absolute_current_ma > 150)]
att = t3[t3.attack_state != "none"]
near = []
for t in big.event_time:
    dmin = (att.event_time - t).abs().min().total_seconds() if len(att) else None
    near.append(dmin)
OUT["node3"] = dict(n_spikes=int(len(big)), max_ma=float(t3.loc[t3.index.isin(cal3)].absolute_current_ma.max()),
                    spike_times=[str(x) for x in big.event_time.head(20)],
                    labels=big.attack_state.value_counts().to_dict(),
                    nearest_attack_s=dict(min=float(np.min(near)) if near else None, median=float(np.median(near)) if near else None),
                    std_p99_cal=float(np.nanpercentile(Ftr.loc[cal3, "c_std"], 99)),
                    std_p99_rest=float(np.nanpercentile(Ftr.loc[D.train_idx([3], 0, 0.75), "c_std"], 99)),
                    other_nodes_spikes={int(n): int(((tr.node_id == n) & (tr.attack_state == "none") & (tr.absolute_current_ma > 150)).sum()) for n in D.nodes})
# spike timeline per 10-min bin for node 3 (whole training session)
t3n = t3[t3.attack_state == "none"].set_index("event_time")["absolute_current_ma"]
OUT["node3_bins"] = {str(k): int(v) for k, v in (t3n > 150).resample("30min").sum().items()}

# 2. pooled threshold with and without node 3's calibration windows (OCSVM seed 0)
ifit, ical = D.train_idx(None, 0, 0.75), D.train_idx(None, 0.75, 1)
det = L.Det("OCSVM", 0).fit(Ftr.loc[ifit, cols].dropna().values)
sc = det.score(Ftr.loc[ical, cols].dropna().values)
nodes_cal = D.trn.loc[Ftr.loc[ical, cols].dropna().index, "node_id"].values
OUT["dilution"] = dict(thr_all=float(np.percentile(sc, 99)), thr_no3=float(np.percentile(sc[nodes_cal != 3], 99)),
                       thr_node3_only=float(np.percentile(sc[nodes_cal == 3], 99)),
                       share_top1pct_from_node3=float(np.mean(nodes_cal[sc > np.percentile(sc, 99)] == 3)))

# 3. shift test: normal calibration windows with +delta mA on c_mean and c_max (others unchanged)
Xc = Ftr.loc[ical, cols].dropna().values
deltas = [0, 10, 20, 30, 40, 60, 80, 120]
def shifted(dl):
    X = Xc.copy(); X[:, 0] += dl; X[:, 4] += dl; return X
train_max = float(Ftr.loc[ifit, "c_mean"].max())
res = {"train_max_c_mean": train_max, "calib_median_c_mean": float(np.median(Xc[:, 0])), "deltas": deltas}
for kind, act, seeds in (("IF", "relu", [0, 1, 2]), ("OCSVM", "relu", [0]), ("AE", "relu", [0, 1, 2, 3, 4]), ("AE", "tanh", [0, 1, 2, 3, 4])):
    for s in seeds:
        d = L.Det(kind, s, act=act).fit(Ftr.loc[ifit, cols].dropna().values).calibrate(Xc)
        res[f"{kind}_{act}_{s}"] = [float(np.mean(d.score(shifted(dl)) > d.thr)) for dl in deltas]
        if kind == "IF":
            res[f"IF_score_{s}"] = [float(np.mean(d.score(shifted(dl)))) for dl in deltas] + [d.thr]
OUT["shift"] = res
# real flood windows: how far beyond the training range and how steady
te, Fte = D.te, D.Fte
fl = Fte[(te.attack_state == "ddos").values][cols].dropna()
nm = Ftr.loc[ifit, cols].dropna()
OUT["flood_vs_train"] = dict(flood_median={c: float(fl[c].median()) for c in cols},
                             train_p99={c: float(nm[c].quantile(.99)) for c in cols},
                             train_max={c: float(nm[c].max()) for c in cols})
json.dump(OUT, open("results/diag.json", "w"), indent=1, default=str)
print(json.dumps(OUT, indent=1, default=str)[:6000])

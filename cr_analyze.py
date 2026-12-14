"""Selection on day 1 (validation), single evaluation on day 2 (test). Writes results_cr.json."""
import pickle, json, sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
import cr_lib as L
from cr_flags import D, cusum_z

FL = {}
for p in ["flags_main.pkl", "flags_calib.pkl", "flags_loo.pkl", "flags_sens.pkl"]:
    try:
        FL.update(pickle.load(open(p, "rb")))
    except FileNotFoundError:
        print("missing", p)
SEEDS = [0, 1, 2, 3, 4]
KS = list(range(1, 31))
R1, R2 = L.day_rows(D, 1), L.day_rows(D, 2)
OUT = {}


def seeds_of(fs, mode, det):
    return [s for s in SEEDS if (fs, mode, det, s) in FL]


def ev(f8, K, day, nodes=None):
    rows = L.day_rows(D, day, nodes)
    return L.score_triggers(D, L.trigger_rows(D, f8, K, rows), day, nodes)


def choose_K(keys):
    """Smallest K with zero false alarms on day 1 in every seed."""
    for K in KS:
        if all(ev(FL[k]["f8"], K, 1)["fa"] == 0 for k in keys):
            return K
    return None


def summarise(keys, K, day, nodes=None):
    rs = [ev(FL[k]["f8"], K, day, nodes) for k in keys]
    out = {}
    for c in L.SUST + L.SPOOF:
        v = [100 * r["det"][c][0] / r["det"][c][1] for r in rs if r["det"][c][1]]
        out[c] = (float(np.mean(v)), float(np.std(v))) if v else None
    sus = [100 * r["sust"][0] / r["sust"][1] for r in rs]
    out["sust"] = (float(np.mean(sus)), float(np.std(sus)), float(np.min(sus)))
    fa = [r["fa"] for r in rs]
    out["fa_mean"] = float(np.mean(fa)); out["fa_max"] = int(np.max(fa))
    nd = rs[0]["node_days"]
    out["node_days"] = nd
    out["fa_day"] = float(np.mean(fa)) / nd
    out["fa_day_ci"] = [x / nd for x in L.poisson_ci(int(round(np.mean(fa))))]
    out["fa_upper"] = L.poisson_upper(int(np.max(fa))) / nd
    out["delay"] = {c: (float(np.nanmedian([r["delay"][c] for r in rs if r["delay"][c] is not None]))
                        if any(r["delay"][c] is not None for r in rs) else None) for c in L.SUST}
    return out


def auc(keys, day=2):
    rows = L.day_rows(D, day)
    lab = D.te.attack_state.values[rows]
    a, p = [], []
    for k in keys:
        s = FL[k]["score"]
        if s is None:
            return None
        s = s[rows]
        m = ~np.isnan(s) & np.isin(lab, ["none"] + L.SUST)
        y = np.isin(lab[m], L.SUST)
        a.append(roc_auc_score(y, s[m])); p.append(average_precision_score(y, s[m]))
    return dict(auroc=(float(np.mean(a)), float(np.std(a))), auprc=(float(np.mean(p)), float(np.std(p))),
                prevalence=float(y.mean()))


def block(fs, mode, det, nodes=None):
    keys = [(fs, mode, det, s) for s in seeds_of(fs, mode, det)]
    if not keys:
        return None
    K = choose_K(keys)
    if K is None:
        return dict(K=None)
    b = dict(K=K, val=summarise(keys, K, 1), test=summarise(keys, K, 2), seeds=len(keys))
    c = FL[keys[0]].get("cost")
    if c:
        b["cost"] = c
    return b


# ---------------- pooled detectors, set C and E
dets_C = ["AE", "OCSVM", "IF", "MEAN", "HYBRID", "GAUSS", "KNN", "LOF", "EWMA"]
OUT["pooled_C"] = {}
for d in dets_C:
    b = block("C", "pooled", d)
    if b and b.get("K"):
        a = auc([("C", "pooled", d, s) for s in seeds_of("C", "pooled", d)])
        if a:
            b["auc"] = a
    OUT["pooled_C"][d] = b
    print("C pooled", d, b and b.get("K"), b and b.get("val", {}).get("sust"), b and b.get("test", {}).get("sust"),
          b and b.get("test", {}).get("fa_mean"), flush=True)
OUT["pooled_E"] = {}
for d in ["AE", "OCSVM", "IF", "GAUSS"]:
    b = block("E", "pooled", d)
    if b and b.get("K"):
        b["auc"] = auc([("E", "pooled", d, s) for s in seeds_of("E", "pooled", d)])
    OUT["pooled_E"][d] = b
b = block("C", "pooled", "AE_tanh")
if b and b.get("K"):
    b["auc"] = auc([("C", "pooled", "AE_tanh", s) for s in SEEDS])
OUT["pooled_C"]["AE_tanh"] = b
print("AE_tanh", b.get("K"), b.get("val", {}).get("sust"), b.get("test", {}).get("sust"), b.get("test", {}).get("fa_mean"), flush=True)
OUT["pernode_EWMA"] = block("C", "pernode", "EWMA")

# ---------------- CUSUM on standardised readings: k and h chosen on day 1
OUT["cusum"] = {}
HS = np.unique(np.round(np.geomspace(2, 20000, 120), 1))
for mode in ["pooled", "pernode"]:
    z = cusum_z(mode)
    best = None
    for k in [0.5, 1, 2, 4, 8]:
        for h in HS:
            r1 = L.score_triggers(D, L.cusum_rows(D, z, k, h, R1), 1)
            if r1["fa"] == 0:
                cand = (r1["sust"][0], -np.nanmedian([v for v in r1["delay"].values() if v is not None] or [1e9]), k, h, r1)
                if best is None or cand[:2] > best[:2]:
                    best = cand
                break
    k, h = best[2], best[3]
    r2 = L.score_triggers(D, L.cusum_rows(D, z, k, h, R2), 2)
    OUT["cusum"][mode] = dict(k=k, h=float(h), val_sust=best[4]["sust"], test=r2)
    print("CUSUM", mode, k, h, best[4]["sust"], r2["sust"], r2["fa"], flush=True)

# ---------------- calibration variants (OCSVM, AE, MEAN, HYBRID): choose kmad / alpha on day 1
OUT["calib"] = {}
for det in ["OCSVM", "AE", "MEAN", "HYBRID"]:
    row = {"pooled": OUT["pooled_C"][det]}
    for mode in ["pernode", "pernode_clean", "pernode_long", "offset"]:
        row[mode] = block("C", mode, det)
    for fam, opts in (("pernode_mad", [3, 5, 8, 12]), ("offset_adapt", [1e-4, 1e-3, 1e-2])):
        cands = []
        for o in opts:
            m = f"{fam}{o:g}" if fam == "offset_adapt" else f"{fam}{o}"
            b = block("C", m, det)
            if b and b.get("K"):
                cands.append((b["val"]["sust"][0], -b["K"], o, b))
        if cands:
            cands.sort(key=lambda x: x[:2], reverse=True)
            row[fam] = dict(choice=cands[0][2], **cands[0][3])
    OUT["calib"][det] = row
    print("calib", det, {m: (v.get("K"), v.get("test", {}).get("sust"), v.get("test", {}).get("fa_mean")) for m, v in row.items() if v}, flush=True)

# ---------------- leave-one-node-out (K from the pooled detector's day-1 choice)
OUT["loo"] = {}
for det in ["OCSVM", "AE", "MEAN"]:
    K = OUT["pooled_C"][det]["K"]
    for off in ("", "_off"):
        per = {}
        for n in D.nodes:
            keys = [("C", f"loo{off}:{n}", det, s) for s in SEEDS if ("C", f"loo{off}:{n}", det, s) in FL]
            if not keys:
                continue
            rs = [ev(FL[k]["f8"], K, 2, [n]) for k in keys]
            per[int(n)] = dict(det=float(np.mean([r["sust"][0] for r in rs])), n=rs[0]["sust"][1],
                               fa=float(np.mean([r["fa"] for r in rs])))
        if per:
            tot = sum(v["det"] for v in per.values()); nn = sum(v["n"] for v in per.values())
            OUT["loo"][det + off] = dict(K=K, per_node=per, sust_pct=100 * tot / nn,
                                         fa_day=sum(v["fa"] for v in per.values()) / (D.hours[2] / 24))
            print("LOO", det + off, round(100 * tot / nn, 1), per, flush=True)

# ---------------- per-node results and persistence sweep for pooled set C (test day)
OUT["per_node"] = {}
for det in ["OCSVM", "AE", "MEAN", "HYBRID"]:
    K = OUT["pooled_C"][det]["K"]
    keys = [("C", "pooled", det, s) for s in seeds_of("C", "pooled", det)]
    OUT["per_node"][det] = {int(n): summarise(keys, K, 2, [n]) for n in D.nodes}
OUT["sweep"] = {}
for det in ["AE", "OCSVM", "IF", "MEAN", "HYBRID", "GAUSS", "KNN", "LOF"]:
    keys = [("C", "pooled", det, s) for s in seeds_of("C", "pooled", det)]
    sw = {}
    for K in KS:
        r = summarise(keys, K, 2); r1 = summarise(keys, K, 1)
        sw[K] = dict(sust=r["sust"][0], fa_day=r["fa_day"], fa_ci=r["fa_day_ci"], delay=r["delay"]["exhaustion"],
                     val_fa=r1["fa_mean"], val_sust=r1["sust"][0])
    OUT["sweep"][det] = sw

# ---------------- sensitivity and ablation (OCSVM), AE relu vs tanh
OUT["sens"] = {}
for nu in [0.005, 0.01, 0.02, 0.05]:
    for gm in [0.5, 1.0, 2.0]:
        b = block("C", "pooled", f"OCSVM_nu{nu}_g{gm}")
        if b:
            OUT["sens"][f"nu{nu}_g{gm}"] = b
for ns in [2000, 8000]:
    b = block("C", "pooled", f"OCSVM_n{ns}")
    if b:
        OUT["sens"][f"n{ns}"] = b
OUT["ablation"] = {}
for kind in ("only", "drop"):
    for c in L.COLS_C:
        b = block("abl", kind, c)
        if b:
            OUT["ablation"][f"{kind}_{c}"] = b
for d in ["AE", "AE_tanh"]:
    keys = [("C", "pooled", d, s) for s in range(10) if ("C", "pooled", d, s) in FL]
    if keys:
        K = OUT["pooled_C"]["AE"]["K"]
        rs = [ev(FL[k]["f8"], K, 2) for k in keys]
        dd = [100 * r["det"]["ddos"][0] / r["det"]["ddos"][1] for r in rs]
        OUT.setdefault("ae_act", {})[d] = dict(K=K, seeds=len(keys), ddos=dd,
                                               sust=[100 * r["sust"][0] / r["sust"][1] for r in rs],
                                               fa=[r["fa"] for r in rs])
        print("AE act", d, dd, flush=True)

# ---------------- episode facts
ep = D.ep
OUT["episodes"] = dict(by_day=pd.crosstab(ep.cls, ep.day).to_dict(),
                       min_dur={c: float(ep[ep.cls == c].dur.min()) for c in L.SUST + L.SPOOF},
                       median_dur={c: float(ep[ep.cls == c].dur.median()) for c in L.SUST + L.SPOOF},
                       node_days={1: D.hours[1] / 24, 2: D.hours[2] / 24})
json.dump(OUT, open("results/results_cr.json", "w"), indent=1, default=str)
print("saved results/results_cr.json")

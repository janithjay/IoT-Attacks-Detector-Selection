"""LaTeX table bodies for the camera-ready paper, straight from results_cr.json / extra_e.json."""
import json
import os
HERE = os.path.dirname(os.path.abspath(__file__))

R = json.load(open(os.path.join(HERE, "results", "results_cr.json")))
E = json.load(open(os.path.join(HERE, "results", "extra_e.json")))
OUT = os.path.join(HERE, "figures") + os.sep


def pm(t, nd=0):
    if t is None:
        return "--"
    m, s = t[0], t[1]
    return f"{m:.{nd}f}" if s < 0.5 else f"{m:.{nd}f}$\\pm${s:.{nd}f}"


def fa(b):
    t = b["test"]
    m = t["fa_mean"]
    return "0" if m == 0 else f"{m:.1f}"


def dl(b):
    d = b["test"]["delay"]
    return "/".join("--" if d[c] is None else f"{d[c]:.0f}" for c in ("ddos", "exhaustion", "tampering"))


def size(b):
    c = b.get("cost") or {}
    by = c.get("bytes")
    if by is None:
        return "--"
    return f"{by/1000:.0f} KB" if by >= 10000 else (f"{by/1000:.1f} KB" if by >= 1000 else f"{by} B")


def aucs(b):
    a = b.get("auc")
    if not a:
        return "--", "--"
    return f"{a['auroc'][0]:.3f}", f"{a['auprc'][0]:.2f}"


NAMES = [("AE", "Autoencoder, ReLU"), ("AE_tanh", "Autoencoder, tanh"), ("OCSVM", "One-class SVM"),
         ("IF", "Isolation forest"), ("KNN", "kNN distance"), ("LOF", "Local outlier factor"),
         ("GAUSS", "Gaussian (Mahalanobis)"), ("MEAN", "Mean-current rule"), ("EWMA", "EWMA of current"),
         ("HYBRID", "Hybrid (AE + mean)")]
rows = []
for k, nm in NAMES:
    b = R["pooled_C"][k]
    t = b["test"]
    au, ap = aucs(b)
    rows.append(f"{nm} & {b['K']} & {pm(b['val']['sust'])} & {pm(t['ddos'])} & {pm(t['exhaustion'])} & {pm(t['tampering'])} & {fa(b)} & {dl(b)} & {au} & {ap} & {size(b)} \\\\")
c = R["cusum"]["pooled"]; t = c["test"]
rows.append("CUSUM on readings & $h$=%g & %.0f & %.0f & %.0f & %.0f & %d & %s & -- & -- & 8 B \\\\" % (
    c["h"], 100 * c["val_sust"][0] / c["val_sust"][1], 100 * t["det"]["ddos"][0] / t["det"]["ddos"][1],
    100 * t["det"]["exhaustion"][0] / t["det"]["exhaustion"][1], 100 * t["det"]["tampering"][0] / t["det"]["tampering"][1],
    t["fa"], "/".join(f"{t['delay'][x]:.0f}" for x in ("ddos", "exhaustion", "tampering"))))
rows.append("\\midrule")
rows.append("\\multicolumn{11}{l}{\\textit{Feature set E (needs within-reading spread and peak from a fast-sampling sensor)}} \\\\")
for k, nm in [("GAUSS", "Gaussian (Mahalanobis)"), ("OCSVM", "One-class SVM"), ("IF", "Isolation forest"), ("AE", "Autoencoder, ReLU")]:
    b = R["pooled_E"][k]; t = b["test"]; au, ap = aucs(b)
    rows.append(f"{nm} & {b['K']} & {pm(b['val']['sust'])} & {pm(t['ddos'])} & {pm(t['exhaustion'])} & {pm(t['tampering'])} & {fa(b)} & {dl(b)} & {au} & {ap} & {size(b)} \\\\")
open(OUT + "tab_main.tex", "w").write("\n".join(rows))

# calibration and generalisation table: detected (of 25) and false alarms on the test day
CAL = [("pooled", "One shared model (submitted setting)"), ("pernode", "Per node, 99th percentile"),
       ("pernode_clean", "Per node, spikes removed"), ("pernode_long", "Per node, 6 h calibration"),
       ("pernode_mad", "Per node, median + $k$ MAD"), ("offset", "Shared model + node offset"),
       ("offset_adapt", "\\quad + slow drift adaptation")]
rows = []
def cell(b):
    if not b or not b.get("K"):
        return "\\multicolumn{2}{c}{no $K\\le30$}"
    t = b["test"]
    return f"{pm(t['sust'])} & {('0' if t['fa_mean']==0 else f'{t['fa_mean']:.1f}')}"
for m, nm in CAL:
    cs = []
    for d in ("OCSVM", "AE", "MEAN"):
        cs.append(cell(R["calib"][d].get(m)))
    rows.append(f"{nm} & " + " & ".join(cs) + " \\\\")
rows.append("\\midrule")
for off, nm in (("", "Leave one node out"), ("_off", "\\quad + node offset")):
    cs = []
    for d in ("OCSVM", "AE", "MEAN"):
        L_ = R["loo"][d + off]
        cs.append(f"{L_['sust_pct']:.0f} & {L_['fa_day']*R['episodes']['node_days']['2']:.1f}")
    rows.append(f"{nm} & " + " & ".join(cs) + " \\\\")
open(OUT + "tab_calib.tex", "w").write("\n".join(rows))
print(open(OUT + "tab_main.tex").read()); print(open(OUT + "tab_calib.tex").read())
print({d: (R['calib'][d].get('pernode_mad', {}).get('choice'), R['calib'][d].get('offset_adapt', {}).get('choice'),
           {m: R['calib'][d].get(m, {}).get('K') if R['calib'][d].get(m) else None for m, _ in CAL}) for d in ("OCSVM", "AE", "MEAN")})

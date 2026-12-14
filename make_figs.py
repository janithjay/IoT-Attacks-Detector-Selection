"""Figures for the camera-ready paper, from results_cr.json and flags_main.pkl."""
import json, pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cr_lib as L
from cr_flags import D
import os
HERE = os.path.dirname(os.path.abspath(__file__))


R = json.load(open(os.path.join(HERE, "results", "results_cr.json")))
OUT = os.path.join(HERE, "figures") + os.sep
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"], "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "stix",
                     "font.size": 7.5, "axes.linewidth": 0.6, "lines.linewidth": 1.1, "lines.markersize": 3})
NAMES = {"AE": "Autoencoder (ReLU)", "OCSVM": "One-class SVM", "IF": "Isolation forest", "MEAN": "Mean-current rule",
         "HYBRID": "Hybrid (AE + mean)", "KNN": "kNN distance"}
STY = {"AE": ("#1f77b4", "o"), "OCSVM": ("#2ca02c", "s"), "IF": ("#9467bd", "^"), "MEAN": ("#7f7f7f", "D"),
       "HYBRID": ("#d62728", "v"), "KNN": ("#ff7f0e", "x")}

# ---------------- Fig. 3: persistence sweep on the test day
fig, ax = plt.subplots(1, 3, figsize=(7.16, 1.9))
for d in ["AE", "OCSVM", "IF", "MEAN", "HYBRID", "KNN"]:
    sw = R["sweep"][d]; Ks = sorted(int(k) for k in sw)
    c, m = STY[d]
    ax[0].plot(Ks, [sw[str(k)]["sust"] for k in Ks], color=c, marker=m, markevery=3, label=NAMES[d])
    ax[1].plot(Ks, [sw[str(k)]["fa_day"] for k in Ks], color=c, marker=m, markevery=3)
    ax[2].plot(Ks, [sw[str(k)]["delay"] for k in Ks], color=c, marker=m, markevery=3)
sw = R["sweep"]["OCSVM"]; Ks = sorted(int(k) for k in sw)
ax[1].fill_between(Ks, [sw[str(k)]["fa_ci"][0] for k in Ks], [sw[str(k)]["fa_ci"][1] for k in Ks],
                   color="#2ca02c", alpha=0.15, lw=0, label="95 % interval (SVM)")
kv = R["pooled_C"]["OCSVM"]["K"]
for a in ax:
    a.axvline(kv, color="k", lw=0.6, ls=":")
    a.set_xlabel("Persistence K (windows)"); a.grid(alpha=0.3, lw=0.4); a.set_xlim(0.5, 30.5)
ax[0].set_ylabel("Episodes detected (%)"); ax[0].set_ylim(45, 102)
ax[1].set_ylabel("False alarms per node-day"); ax[1].set_yscale("symlog", linthresh=0.1); ax[1].set_ylim(0, 40)
ax[2].set_ylabel("Delay, CPU exhaustion (s)")
for a, t in zip(ax, "abc"):
    a.text(0.97, 0.93, f"({t})", transform=a.transAxes, ha="right", va="top", fontsize=7.5)
h, l = ax[0].get_legend_handles_labels(); h2, l2 = ax[1].get_legend_handles_labels()
fig.legend(h + h2, l + l2, loc="upper center", ncol=7, frameon=False, fontsize=6.8, bbox_to_anchor=(0.5, 1.09))
fig.tight_layout(pad=0.3, w_pad=1.0)
fig.savefig(OUT + "fig_persistence.pdf", bbox_inches="tight")

# ---------------- Fig. 4: (a) node 3 training session, (b) one node-day of the test with the chosen detector
FL = pickle.load(open(os.path.join(HERE, "flags_main.pkl"), "rb"))
fig, ax = plt.subplots(3, 1, figsize=(7.16, 2.25), gridspec_kw=dict(height_ratios=[1, 1, 0.7]))
tr = D.tr
t3 = tr[tr.node_id == 3]
cal_start = D.trn[(D.trn.node_id == 3) & (D.trn["rank"] > 0.75)].event_time.min()
ax[0].plot(t3.event_time, t3.absolute_current_ma, lw=0.35, color="#444")
ax[0].axvspan(cal_start, t3.event_time.max(), color="#ffbb78", alpha=0.35, lw=0)
att = t3[t3.attack_state != "none"]
ax[0].scatter(att.event_time, np.full(len(att), 60), s=1, color="#d62728", lw=0)
ax[0].set_ylabel("Node 3 (mA)"); ax[0].set_ylim(50, 260)
ax[0].text(0.005, 0.82, "(a) Node 3, training session",
           transform=ax[0].transAxes, fontsize=6.8)
node, day = 1, 2
rows = np.where((D.node_te == node) & (D.te_day == day))[0]
key = ("C", "pooled", "OCSVM", 0)
sc = FL[key]["score"][rows]; thr = FL[key]["thr"]["all"]; f8 = FL[key]["f8"][rows]
t = D.te.event_time.values[rows]; cur = D.te.absolute_current_ma.values[rows]; lab = D.te.attack_state.values[rows]
ax[1].plot(t, cur, lw=0.35, color="#444")
cols = {"ddos": "#d62728", "exhaustion": "#ff7f0e", "tampering": "#9467bd", "spoofing_dht": "#17becf", "spoofing_mpu": "#17becf"}
ep = D.ep[(D.ep.node == node) & (D.ep.day == day)]
for e in ep.itertuples():
    for a in ax[1:]:
        a.axvspan(e.t0, e.t1, color=cols[e.cls], alpha=0.18, lw=0)
ax[1].set_ylabel("Node 1 (mA)")
ax[1].text(0.005, 0.82, "(b) Node 1, test day",
           transform=ax[1].transAxes, fontsize=6.8)
# counter value through the day and the alarms
K = R["pooled_C"]["OCSVM"]["K"]
cval = np.zeros(len(rows)); c = 0; prev = None; seg = D.seg[rows]; alarms = []
for i in range(len(rows)):
    if seg[i] != prev: c = 0; prev = seg[i]
    if f8[i] >= 0:
        c = c + 1 if f8[i] else max(c - 1, 0)
        if c >= K: alarms.append(t[i]); c = 0
    cval[i] = c
ax[2].plot(t, cval, lw=0.5, color="#2ca02c")
ax[2].axhline(K, color="k", lw=0.5, ls=":")
first = [a_ for i_, a_ in enumerate(alarms) if i_ == 0 or (a_ - alarms[i_ - 1]) > np.timedelta64(120, "s")]
ax[2].scatter(first, np.full(len(first), K + 0.9), marker="v", s=14, color="k", zorder=5)
ax[2].set_ylabel("Counter"); ax[2].set_ylim(0, K + 2)
ax[2].text(0.005, 0.55, "(c) SVM counter",
           transform=ax[2].transAxes, fontsize=6.8, bbox=dict(fc="white", ec="none", pad=0.5))
import matplotlib.dates as mdates
for a in ax:
    a.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M")); a.grid(alpha=0.25, lw=0.4)
    a.margins(x=0.003)
fig.tight_layout(pad=0.2, h_pad=0.3)
fig.savefig(OUT + "fig_timeline.pdf", bbox_inches="tight")
print("bursts", len(first), "alarms", len(alarms), "episodes", len(ep), "spike-free share", 1)

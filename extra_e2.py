import pickle, json, numpy as np
import cr_lib as L
from cr_flags import D, run_cfg
from sklearn.metrics import roc_auc_score, average_precision_score
out={}
K=7
g=run_cfg("GAUSS", L.COLS_E, "pooled", 0)
f8=g["f8"]
for day in (1,2):
    r=L.score_triggers(D,L.trigger_rows(D,f8,K,L.day_rows(D,day)),day); out[f"day{day}"]=r
out["per_node"]={int(n):L.score_triggers(D,L.trigger_rows(D,f8,K,L.day_rows(D,2,[n])),2,[n]) for n in D.nodes}
rows=L.day_rows(D,2); lab=D.te.attack_state.values[rows]; s=g["score"][rows]; m=~np.isnan(s)&np.isin(lab,["none"]+L.SUST); y=np.isin(lab[m],L.SUST)
out["auroc"]=roc_auc_score(y,s[m]); out["auprc"]=average_precision_score(y,s[m]); out["cost"]=g["cost"]
loo={}
for off in (False,True):
  for n in D.nodes:
    r=run_cfg("GAUSS", L.COLS_E, f"loo:{n}", 0, loo_offset=off)
    loo[f"{off}_{n}"]=L.score_triggers(D,L.trigger_rows(D,r["f8"],K,L.day_rows(D,2,[n])),2,[n])
out["loo"]=loo
# GAUSS on set C per-node offset? and pooled C was 64%. Also day-1 FA by K for per-node-clean
fl=pickle.load(open("flags_calib.pkl","rb"))
for key in [("C","pernode_clean","OCSVM",0),("C","pernode","MEAN",0),("C","offset","MEAN",0),("C","pernode_clean","MEAN",0)]:
    out[str(key)]={K_:L.score_triggers(D,L.trigger_rows(D,fl[key]["f8"],K_,L.day_rows(D,1)),1)["fa"] for K_ in (10,20,30)}
json.dump(out,open("results/extra_e.json","w"),indent=1,default=str)
print(json.dumps({k:(v if not isinstance(v,dict) or k in ('cost',) else {kk:(vv.get('sust'),vv.get('fa'),vv.get('delay')) if isinstance(vv,dict) else vv for kk,vv in v.items()}) for k,v in out.items() if k not in('day1','day2')},default=str,indent=0)[:3000])
print(out["day1"]["sust"],out["day1"]["fa"],out["day2"]["sust"],out["day2"]["fa"],out["day2"]["delay"])

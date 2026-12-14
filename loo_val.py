import json, numpy as np, cr_lib as L
from cr_flags import D, run_cfg
R=json.load(open("results/results_cr.json"))
cands={"OCSVM_C":("OCSVM",L.COLS_C,{},R["pooled_C"]["OCSVM"]["K"],5),
       "AEtanh_C":("AE",L.COLS_C,{"act":"tanh"},R["pooled_C"]["AE_tanh"]["K"],5),
       "GAUSS_E":("GAUSS",L.COLS_E,{},R["pooled_E"]["GAUSS"]["K"],1),
       "KNN_C":("KNN",L.COLS_C,{},R["pooled_C"]["KNN"]["K"],5)}
out={}
for name,(kind,cols,kw,K,ns) in cands.items():
    res={1:[],2:[]}
    for s in range(ns):
        tot={1:[0,0,0],2:[0,0,0]}
        for n in D.nodes:
            r=run_cfg(kind,cols,f"loo:{n}",s,**kw)
            for day in (1,2):
                m=L.score_triggers(D,L.trigger_rows(D,r["f8"],K,L.day_rows(D,day,[n])),day,[n])
                tot[day][0]+=m["sust"][0]; tot[day][1]+=m["sust"][1]; tot[day][2]+=m["fa"]
        for day in (1,2): res[day].append(tot[day])
    out[name]={day:dict(det=float(np.mean([100*a/b for a,b,_ in res[day]])),det_min=float(min(100*a/b for a,b,_ in res[day])),fa=float(np.mean([c for *_,c in res[day]]))) for day in (1,2)}
    out[name]["K"]=K
    print(name,K,out[name],flush=True)
json.dump(out,open("results/loo_val.json","w"),indent=1)

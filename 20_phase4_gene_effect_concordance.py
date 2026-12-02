from pathlib import Path
import json, re
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[1]; PER=ROOT/"data_raw"/"rat_liver_unified_zenodo"/"extracted"/"per_source"
OUT3=ROOT/"phase3_baseline_generalization"; OUT=ROOT/"phase4_robustness"; OUT.mkdir(exist_ok=True)
RNG=np.random.default_rng(20261029)
def key(x): return re.sub(r"[^a-z0-9%+]","",str(x).casefold())
lab=pd.read_csv(ROOT/"phase0_feasibility_audit"/"compound_endpoint_matrix.csv"); lab["key"]=lab.COMPOUND_NAME.map(key)

def tg_time(time):
    z=np.load(PER/"tggates_repeat_expr.npz",allow_pickle=False); E=z["expr"].T; genes=z["gene_ids"].astype(str)
    m=pd.read_csv(PER/"tggates_repeat_metadata.tsv",sep="\t"); m["row"]=np.arange(len(m)); m["key"]=m.drug.map(key)
    rows=[]; X=[]
    for k,g in m.loc[m.time.eq(time)].groupby("key"):
        c=g.loc[g.dose_level.eq("Control")]; h=g.loc[g.dose_level.eq("High")]
        if len(c)==1 and len(h)==1: rows.append({"key":k,"row":len(X)}); X.append(E[h.row.iloc[0]]-E[c.row.iloc[0]])
    q=pd.DataFrame(rows).merge(lab,on="key",validate="one_to_one")
    return q,np.asarray(X,np.float32)[q.row],genes

def effect(X,y):
    y=np.asarray(y,int); pooled=np.sqrt((X[y==1].var(0,ddof=1)+X[y==0].var(0,ddof=1))/2)
    return (X[y==1].mean(0)-X[y==0].mean(0))/np.where(pooled>1e-6,pooled,np.nan)

datasets={}
for t in ["4 day","15 day","29 day"]:
    datasets["TG "+t]=tg_time(t)
dmz=np.load(OUT3/"drugmatrix_strict_control_log2fc.npz",allow_pickle=True); D=dmz["X"]; dg=dmz["genes"].astype(str)
dm=pd.read_csv(OUT3/"drugmatrix_strict_control_signature_metadata.csv"); dm["row"]=np.arange(len(dm))
dm=dm.loc[dm.duration.eq("5 d")]
rows=[]; DX=[]
for k,g in dm.groupby("key"):
    rows.append({"key":k,"row":len(DX),"hypertrophy":int(g.hypertrophy.iloc[0]),"necrosis":int(g.necrosis.iloc[0])}); DX.append(D[g.row].mean(0))
datasets["DM 5 d"]=(pd.DataFrame(rows),np.asarray(DX,np.float32),dg)

comparisons=[("TG 4 day","TG 29 day"),("TG 15 day","TG 29 day"),("TG 29 day","DM 5 d")]
out=[]
for endpoint in ["hypertrophy","necrosis"]:
    effects={}
    for name,(m,X,g) in datasets.items(): effects[name]=(effect(X,m[endpoint]),g,m[endpoint].to_numpy(),X)
    for a,b in comparisons:
        ea,ga,_,_=effects[a]; eb,gb,yb,Xb=effects[b]
        common=sorted(set(ga)&set(gb)); ia=pd.Index(ga).get_indexer(common); ib=pd.Index(gb).get_indexer(common)
        ok=np.isfinite(ea[ia])&np.isfinite(eb[ib]); x,y=ea[ia][ok],eb[ib][ok]
        rho,_=spearmanr(x,y); topa=np.argsort(np.abs(x))[-200:]; topb=np.argsort(np.abs(y))[-200:]
        inter=set(topa)&set(topb); direction=np.mean([np.sign(x[i])==np.sign(y[i]) for i in inter]) if inter else np.nan
        perm=[]
        for _ in range(200):
            ep=effect(Xb,RNG.permutation(yb))[ib][ok]; perm.append(spearmanr(x,ep).statistic)
        p=(1+np.sum(np.abs(perm)>=abs(rho)))/(len(perm)+1)
        out.append({"endpoint":endpoint,"dataset_a":a,"dataset_b":b,"n_genes":len(x),
                    "spearman_effect_correlation":rho,"permutation_p":p,"top200_overlap":len(inter),
                    "top200_jaccard":len(inter)/len(set(topa)|set(topb)),"direction_concordance_in_overlap":direction})
res=pd.DataFrame(out); res.to_csv(OUT/"gene_effect_concordance.csv",index=False)
audit={"effect_size":"standardized mean difference positive minus negative","permutations":200,"top_k":200}
(OUT/"gene_effect_concordance_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
print(json.dumps(audit,indent=2)); print(res.to_string(index=False))

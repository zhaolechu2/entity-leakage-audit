from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import cohen_kappa_score

ROOT=Path(__file__).resolve().parents[1]
P0=ROOT/"phase0_feasibility_audit"; OUT=ROOT/"phase4_robustness"; OUT.mkdir(exist_ok=True)
def key(x): return re.sub(r"[^a-z0-9%+]","",str(x).casefold())
tg=pd.read_csv(P0/"compound_endpoint_matrix.csv"); tg["key"]=tg.COMPOUND_NAME.map(key)
dm=pd.read_csv(P0/"drugmatrix_compound_endpoint_matrix.csv"); dm["key"]=dm.CHEMICAL.map(key)
shared=tg.merge(dm,on="key",suffixes=("_tg","_dm"),validate="one_to_one")
strict=set(pd.read_csv(ROOT/"phase3_baseline_generalization"/"drugmatrix_strict_control_signature_metadata.csv").key)

rows=[]; tables=[]
for subset,z in [("all_shared",shared),("strict_expression_shared",shared.loc[shared.key.isin(strict)])]:
    for endpoint in ["hypertrophy","necrosis"]:
        a=z[f"{endpoint}_tg"].astype(int).to_numpy(); b=z[f"{endpoint}_dm"].astype(int).to_numpy()
        tab=pd.crosstab(pd.Series(a,name="TG"),pd.Series(b,name="DM")).reindex(index=[0,1],columns=[0,1],fill_value=0)
        odds,p=fisher_exact(tab.to_numpy())
        rows.append({"subset":subset,"endpoint":endpoint,"n_shared":len(z),
                     "tg_prevalence":a.mean(),"dm_prevalence":b.mean(),
                     "overall_agreement":(a==b).mean(),"positive_agreement":(2*((a==1)&(b==1)).sum()/(a.sum()+b.sum())) if a.sum()+b.sum() else np.nan,
                     "cohen_kappa":cohen_kappa_score(a,b),"fisher_odds_ratio":odds,"fisher_p":p,
                     "both_negative":int(tab.loc[0,0]),"tg_negative_dm_positive":int(tab.loc[0,1]),
                     "tg_positive_dm_negative":int(tab.loc[1,0]),"both_positive":int(tab.loc[1,1])})
        t=tab.reset_index().melt(id_vars="TG",var_name="DM",value_name="n"); t["subset"],t["endpoint"]=subset,endpoint; tables.append(t)
res=pd.DataFrame(rows); res.to_csv(OUT/"cross_database_label_concordance.csv",index=False)
pd.concat(tables,ignore_index=True).to_csv(OUT/"cross_database_label_contingency.csv",index=False)
audit={"shared_compounds_all":len(shared),"shared_compounds_with_strict_expression":int(shared.key.isin(strict).sum()),
       "interpretation":"Low kappa means external performance conflates model transport with endpoint/protocol non-equivalence."}
(OUT/"cross_database_label_concordance_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
print(json.dumps(audit,indent=2)); print(res.to_string(index=False))

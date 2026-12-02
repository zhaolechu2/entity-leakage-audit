from pathlib import Path
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
OUT3 = ROOT / "phase3_baseline_generalization"
OUT = ROOT / "phase4_robustness"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(20261029)

def calibration(y, p, bins=5):
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-5, 1-1e-5)
    logit = np.log(p / (1-p))
    fit = sm.GLM(y, sm.add_constant(logit), family=sm.families.Binomial()).fit(disp=0)
    order = np.argsort(p); chunks = np.array_split(order, min(bins, len(order)))
    ece = sum(len(ix) / len(y) * abs(y[ix].mean() - p[ix].mean()) for ix in chunks if len(ix))
    return {"prevalence": y.mean(), "mean_probability": p.mean(),
            "calibration_in_large": p.mean() - y.mean(),
            "calibration_intercept": fit.params[0], "calibration_slope": fit.params[1],
            "adaptive_ece": ece, "brier": brier_score_loss(y, p)}

def bootstrap(z, n=2000):
    point = calibration(z.y, z.p); pos = np.flatnonzero(z.y.to_numpy()==1); neg=np.flatnonzero(z.y.to_numpy()==0)
    vals = []
    for _ in range(n):
        ix=np.r_[RNG.choice(pos,len(pos),True),RNG.choice(neg,len(neg),True)]
        try: vals.append(calibration(z.y.to_numpy()[ix],z.p.to_numpy()[ix]))
        except Exception: pass
    out = dict(point)
    for k in ["calibration_in_large","calibration_intercept","calibration_slope","adaptive_ece","brier"]:
        a=np.array([v[k] for v in vals if np.isfinite(v[k])]); out[k+"_lo"]=np.quantile(a,.025); out[k+"_hi"]=np.quantile(a,.975)
    out["successful_bootstraps"] = len(vals)
    return out

rows=[]
# Nested-tuned DILImap external predictions.
d=pd.read_csv(OUT / "dilimap_nested_external_predictions.csv")
for representation,z in d.groupby("representation"):
    rows.append({"benchmark":"DILImap strict external","endpoint":"DILI","representation":representation,
                 "subset":"strict_unseen","aggregation":"compound_mean","n_compounds":len(z),**bootstrap(z)})

# Rat external predictions, primary mean aggregation and unseen compounds.
pred=pd.read_csv(OUT3 / "tggates_to_drugmatrix_condition_predictions.csv")
meta=pd.read_csv(OUT3 / "drugmatrix_strict_control_signature_metadata.csv").reset_index(names="condition_index")
tgkeys=set(pd.read_csv(OUT3 / "tggates_highdose_signature_metadata.csv").key)
for (endpoint,representation),q in pred.groupby(["endpoint","representation"]):
    q=q.merge(meta[["condition_index","key",endpoint]],on=["condition_index","key"],validate="one_to_one")
    z=q.groupby("key",as_index=False).agg(y=(endpoint,"first"),p=("probability","mean"))
    z=z.loc[~z.key.isin(tgkeys)]
    rows.append({"benchmark":"TG-GATEs to DrugMatrix","endpoint":endpoint,"representation":representation,
                 "subset":"unseen_name","aggregation":"condition_mean","n_compounds":len(z),**bootstrap(z)})

res=pd.DataFrame(rows); res.to_csv(OUT / "external_calibration_metrics.csv",index=False)
audit={"bootstrap_unit":"compound","bootstrap_replicates":2000,"ece_bins":"5 equal-frequency bins"}
(OUT / "external_calibration_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
print(json.dumps(audit,indent=2)); print(res.to_string(index=False))

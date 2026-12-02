from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]; O3=ROOT/"phase3_baseline_generalization"; O4=ROOT/"phase4_robustness"; O5=ROOT/"phase5_final_robustness"; O5.mkdir(exist_ok=True)
rows=[]
def add(section,analysis,metric,estimate,lo=None,hi=None,n=None,note=""):
    rows.append({"section":section,"analysis":analysis,"metric":metric,"estimate":estimate,"lower_95":lo,"upper_95":hi,"n":n,"note":note})

p=pd.read_csv(O4/"compound_identity_permutation_summary.csv")
for _,r in p.iterrows(): add("Leakage","%s | %s | %s"%(r.analysis,r.representation,r.split),"AUROC",r.auroc_mean,r.auroc_q025,r.auroc_q975,r.n_runs)
n=pd.read_csv(O4/"dilimap_nested_summary.csv")
for _,r in n.iterrows(): add("DILImap nested","%s | %s"%(r.representation,r.evaluation),"AUROC",r.auroc_mean,n=r.n_runs,note="SD %.3f"%r.auroc_sd if pd.notna(r.auroc_sd) else "")
ci=pd.read_csv(O3/"external_bootstrap_confidence_intervals.csv")
for _,r in ci.iterrows(): add("External validation","%s | %s | %s | %s"%(r.benchmark,r.endpoint,r.representation,r["subset"]),"AUROC",r.auroc,r.auroc_lo,r.auroc_hi,r.n_compounds,"aggregation="+str(r.aggregation))
orig=pd.read_csv(O4/"dataset_origin_classifier_summary.csv")
for _,r in orig.iterrows(): add("Dataset shift",r.benchmark+" | "+r.representation,"Origin AUROC",r.auroc_mean,n=r.n_source0+r.n_source1,note="SD %.3f"%r.auroc_sd)
cal=pd.read_csv(O4/"external_calibration_metrics.csv")
for _,r in cal.iterrows():
    name="%s | %s | %s"%(r.benchmark,r.endpoint,r.representation)
    add("Calibration",name,"Calibration slope",r.calibration_slope,r.calibration_slope_lo,r.calibration_slope_hi,r.n_compounds)
    add("Calibration",name,"Adaptive ECE",r.adaptive_ece,r.adaptive_ece_lo,r.adaptive_ece_hi,r.n_compounds)
conf=pd.read_csv(O3/"dilimap_conformal_summary.csv")
for _,r in conf.iterrows():
    add("Conformal",r.representation+" | "+r.cohort,"Coverage",r.coverage_mean,note="nominal=0.90")
    add("Conformal",r.representation+" | "+r.cohort,"Mean set size",r.set_size_mean)
lab=pd.read_csv(O4/"cross_database_label_concordance.csv")
for _,r in lab.iterrows(): add("Endpoint portability",r.subset+" | "+r.endpoint,"Cohen kappa",r.cohen_kappa,n=r.n_shared)
gene=pd.read_csv(O4/"gene_effect_concordance.csv")
for _,r in gene.iterrows(): add("Gene-effect portability",r.endpoint+" | "+r.dataset_a+" vs "+r.dataset_b,"Spearman rho",r.spearman_effect_correlation,n=r.n_genes,note="permutation P=%.4g"%r.permutation_p)
app=pd.read_csv(O5/"dilimap_selective_prediction.csv")
for _,r in app.iterrows(): add("Selective prediction",r.representation+" | retained %.2f"%r.retained_fraction,"Accuracy",r.accuracy,n=r.n,note="AUROC=%.3f"%r.auroc)
pd.DataFrame(rows).to_csv(O5/"FINAL_KEY_RESULTS.csv",index=False)
print(pd.DataFrame(rows).to_string(index=False))

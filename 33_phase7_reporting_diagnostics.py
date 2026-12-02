from pathlib import Path
import json
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore', category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data_raw' / 'dilimap_public'
P4 = ROOT / 'phase4_robustness'
OUT = ROOT / 'phase7_reporting_diagnostics'
OUT.mkdir(exist_ok=True)
SEED = 20261030


def aggregate_structures(path):
    a = ad.read_h5ad(path)
    obs = a.obs.copy().reset_index(drop=True)
    obs['y'] = obs.DILI_label_binary.map({'DILI': 1, 'No DILI': 0})
    obs = obs.loc[obs.y.notna() & obs.smiles.notna() & obs.smiles.astype(str).str.len().gt(0)]
    gen = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
    meta, X, fps = [], [], []
    for compound, g in obs.groupby('compound_name', observed=True):
        mol = Chem.MolFromSmiles(str(g.smiles.iloc[0]))
        if mol is None:
            continue
        can = Chem.MolToSmiles(mol, canonical=True)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        if not scaffold:
            scaffold = 'ACYCLIC::' + can
        meta.append({'compound': str(compound), 'y': int(g.y.iloc[0]), 'smiles': can, 'scaffold': scaffold})
        X.append(gen.GetFingerprintAsNumPy(mol))
        fps.append(gen.GetFingerprint(mol))
    return pd.DataFrame(meta), np.asarray(X, np.float32), fps


def butina_groups(fps, cutoff):
    distances = []
    for i in range(1, len(fps)):
        distances.extend([1 - s for s in DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])])
    clusters = Butina.ClusterData(distances, len(fps), 1 - cutoff, isDistData=True, reordering=True)
    groups = np.empty(len(fps), dtype=int)
    for cid, cluster in enumerate(clusters):
        for idx in cluster:
            groups[idx] = cid
    return groups, clusters


tm, X, fps = aggregate_structures(RAW / 'training_data_pathways.h5ad')
vm, Xv, vfps = aggregate_structures(RAW / 'validation_data_pathways.h5ad')
keep = ~vm.compound.isin(set(tm.compound))
vm, Xv = vm.loc[keep].reset_index(drop=True), Xv[keep]
y = tm.y.to_numpy()

pipe = Pipeline([
    ('scale', StandardScaler()),
    ('clf', LogisticRegression(solver='liblinear', class_weight='balanced', max_iter=3000, random_state=SEED)),
])
grid = {'clf__C': [.001, .01, .1, 1, 10]}

threshold_rows, fold_rows, cluster_rows, cluster_distribution_rows = [], [], [], []
for cutoff in [.30, .40, .50, .60]:
    groups, clusters = butina_groups(fps, cutoff)
    sizes = np.asarray([len(c) for c in clusters])
    cluster_rows.append({
        'similarity_cutoff': cutoff,
        'n_clusters': len(clusters),
        'n_singletons': int((sizes == 1).sum()),
        'median_cluster_size': float(np.median(sizes)),
        'max_cluster_size': int(sizes.max()),
    })
    for cluster_size, count in pd.Series(sizes).value_counts().sort_index().items():
        cluster_distribution_rows.append({
            'similarity_cutoff': cutoff,
            'cluster_size': int(cluster_size),
            'n_clusters': int(count),
        })
    for rep in range(5):
        outer = StratifiedGroupKFold(5, shuffle=True, random_state=SEED + rep)
        oof = np.full(len(y), np.nan)
        for fold, (tr, te) in enumerate(outer.split(X, y, groups)):
            inner = StratifiedGroupKFold(4, shuffle=True, random_state=SEED + 100 + rep * 10 + fold)
            gs = GridSearchCV(pipe, grid, scoring='roc_auc', cv=inner, n_jobs=1, refit=True, error_score=np.nan)
            gs.fit(X[tr], y[tr], groups=groups[tr])
            oof[te] = gs.predict_proba(X[te])[:, 1]
            fold_rows.append({
                'split': 'butina_cluster_grouped', 'similarity_cutoff': cutoff, 'repeat': rep, 'fold': fold,
                'n_train': len(tr), 'n_test': len(te), 'train_positive': int(y[tr].sum()),
                'train_negative': int((1-y[tr]).sum()), 'test_positive': int(y[te].sum()),
                'test_negative': int((1-y[te]).sum()), 'train_groups': int(pd.Series(groups[tr]).nunique()),
                'test_groups': int(pd.Series(groups[te]).nunique()), 'best_C': gs.best_params_['clf__C'],
            })
        threshold_rows.append({
            'similarity_cutoff': cutoff, 'repeat': rep, 'n': int(np.isfinite(oof).sum()),
            'auroc': roc_auc_score(y, oof), 'average_precision': average_precision_score(y, oof),
            'brier': brier_score_loss(y, oof),
        })

# Scaffold fold diagnostics use the identical five-by-five outer design.
scaffold_groups = pd.factorize(tm.scaffold)[0]
for rep in range(5):
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=SEED + rep)
    for fold, (tr, te) in enumerate(outer.split(X, y, scaffold_groups)):
        fold_rows.append({
            'split': 'scaffold_grouped', 'similarity_cutoff': np.nan, 'repeat': rep, 'fold': fold,
            'n_train': len(tr), 'n_test': len(te), 'train_positive': int(y[tr].sum()),
            'train_negative': int((1-y[tr]).sum()), 'test_positive': int(y[te].sum()),
            'test_negative': int((1-y[te]).sum()),
            'train_groups': int(pd.Series(scaffold_groups[tr]).nunique()),
            'test_groups': int(pd.Series(scaffold_groups[te]).nunique()), 'best_C': np.nan,
        })

threshold = pd.DataFrame(threshold_rows)
threshold.to_csv(OUT / 'butina_cutoff_sensitivity_metrics.csv', index=False)
threshold.groupby('similarity_cutoff').agg(
    n_runs=('repeat', 'size'), auroc_mean=('auroc', 'mean'), auroc_sd=('auroc', 'std'),
    ap_mean=('average_precision', 'mean'), ap_sd=('average_precision', 'std'),
    brier_mean=('brier', 'mean'), brier_sd=('brier', 'std'),
).reset_index().to_csv(OUT / 'butina_cutoff_sensitivity_summary.csv', index=False)
pd.DataFrame(fold_rows).to_csv(OUT / 'grouped_fold_diagnostics.csv', index=False)
pd.DataFrame(cluster_rows).to_csv(OUT / 'butina_cluster_size_summary.csv', index=False)
pd.DataFrame(cluster_distribution_rows).to_csv(OUT / 'butina_cluster_size_distribution.csv', index=False)

# Held-out DILImap validation uncertainty with class-stratified compound bootstrap.
pred = pd.read_csv(P4 / 'dilimap_nested_external_predictions.csv')
train_prevalence = float(y.mean())
rng = np.random.default_rng(SEED)
bootstrap_rows, summary_rows = [], []
for representation, g in pred.groupby('representation'):
    g = g.reset_index(drop=True)
    pos = np.flatnonzero(g.y.to_numpy() == 1)
    neg = np.flatnonzero(g.y.to_numpy() == 0)
    point = {
        'auroc': roc_auc_score(g.y, g.p),
        'average_precision': average_precision_score(g.y, g.p),
        'brier': brier_score_loss(g.y, g.p),
        'baseline_brier_train_prevalence': brier_score_loss(g.y, np.repeat(train_prevalence, len(g))),
    }
    point['brier_difference_model_minus_baseline'] = point['brier'] - point['baseline_brier_train_prevalence']
    for b in range(5000):
        idx = np.r_[rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)]
        z = g.iloc[idx]
        bb = brier_score_loss(z.y, np.repeat(train_prevalence, len(z)))
        bootstrap_rows.append({
            'representation': representation, 'bootstrap': b,
            'auroc': roc_auc_score(z.y, z.p),
            'average_precision': average_precision_score(z.y, z.p),
            'brier': brier_score_loss(z.y, z.p),
            'baseline_brier_train_prevalence': bb,
            'brier_difference_model_minus_baseline': brier_score_loss(z.y, z.p) - bb,
        })
    q = pd.DataFrame([r for r in bootstrap_rows if r['representation'] == representation])
    row = {'representation': representation, 'n': len(g), 'n_positive': int(g.y.sum()),
           'n_negative': int((1-g.y).sum()), 'training_prevalence': train_prevalence,
           'validation_prevalence': float(g.y.mean()), 'bootstrap_method': 'class-stratified compound bootstrap',
           'bootstrap_replicates': 5000}
    for metric, value in point.items():
        row[metric] = value
        row[metric + '_lo'] = q[metric].quantile(.025)
        row[metric + '_hi'] = q[metric].quantile(.975)
    summary_rows.append(row)

pd.DataFrame(bootstrap_rows).to_csv(OUT / 'heldout_stratified_bootstrap_replicates.csv', index=False)
pd.DataFrame(summary_rows).to_csv(OUT / 'heldout_stratified_bootstrap_summary.csv', index=False)

# Conditional label-permutation test for held-out ranking. This keeps the fitted
# probabilities and class counts fixed, so it tests whether the observed ranking
# exceeds chance in this cohort; it does not include model-refitting uncertainty.
perm_rng = np.random.default_rng(SEED + 77)
permutation_rows = []
for representation, g in pred.groupby('representation'):
    labels = g.y.to_numpy().copy(); scores = g.p.to_numpy(); observed = roc_auc_score(labels, scores)
    null = np.asarray([roc_auc_score(perm_rng.permutation(labels), scores) for _ in range(20000)])
    p_one_sided = (1 + np.sum(null >= observed)) / (len(null) + 1)
    permutation_rows.append({
        'representation': representation, 'n': len(g), 'n_positive': int(labels.sum()),
        'observed_auroc': observed, 'null_mean_auroc': float(null.mean()),
        'null_sd_auroc': float(null.std(ddof=1)), 'permutations': len(null),
        'p_one_sided_auroc_greater_than_chance': float(p_one_sided),
        'interpretation': 'conditional on fixed held-out predictions and class counts',
    })
pd.DataFrame(permutation_rows).to_csv(OUT / 'heldout_auroc_label_permutation.csv', index=False)

# Reproducible compound-level reporting table.
app = pd.read_csv(ROOT / 'phase5_final_robustness' / 'dilimap_external_predictions_with_applicability.csv')
app['probability_margin'] = np.abs(2 * app.p - 1)
app.to_csv(OUT / 'heldout_compound_predictions_reporting.csv', index=False)

audit = {
    'analysis_role': 'retrospective reporting diagnostics',
    'validation_terminology': 'held-out DILImap validation cohort; not an independent external database',
    'butina_similarity_cutoffs': [.30, .40, .50, .60],
    'repeats_per_cutoff': 5,
    'outer_folds': 5,
    'bootstrap_method': 'class-stratified compound bootstrap',
    'bootstrap_replicates': 5000,
    'heldout_label_permutations': 20000,
    'probability_reference': 'constant probability equal to training-set DILI prevalence',
}
(OUT / 'phase7_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
print(pd.read_csv(OUT / 'butina_cutoff_sensitivity_summary.csv').to_string(index=False))
print(pd.DataFrame(summary_rows).to_string(index=False))

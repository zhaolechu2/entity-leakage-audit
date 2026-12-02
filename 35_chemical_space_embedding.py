from pathlib import Path
import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Draw
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from sklearn.manifold import TSNE
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data_raw" / "dilimap_public"
OUT = ROOT / "phase8_chemical_space"
FIG = ROOT / "journal_of_cheminformatics_submission" / "supplementary_figures"
OUT.mkdir(exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
SEED = 20261030

def load_compounds(path, cohort):
    data = ad.read_h5ad(path); obs = data.obs.copy().reset_index(drop=True)
    obs = obs.loc[obs.smiles.notna() & obs.compound_name.notna()].copy()
    labels = obs[["compound_name", "DILI_label_binary"]].drop_duplicates("compound_name")
    labels["y"] = labels.DILI_label_binary.map({"DILI": 1, "No DILI": 0})
    labels = labels.set_index("compound_name").y.to_dict()
    gen = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
    rows, arrays, fps = [], [], []
    for compound, group in obs.groupby("compound_name", observed=True):
        y = labels.get(compound)
        mol = Chem.MolFromSmiles(str(group.smiles.iloc[0]))
        if pd.isna(y) or mol is None: continue
        rows.append({"compound": str(compound), "cohort": cohort, "y": int(y),
                     "smiles": Chem.MolToSmiles(mol, canonical=True)})
        arrays.append(gen.GetFingerprintAsNumPy(mol)); fps.append(gen.GetFingerprint(mol))
    return pd.DataFrame(rows), np.asarray(arrays, np.float32), fps

tm, tx, tfp = load_compounds(RAW / "training_data_pathways.h5ad", "Training")
vm, vx, vfp = load_compounds(RAW / "validation_data_pathways.h5ad", "Held-out validation")
keep = ~vm.compound.isin(set(tm.compound)).to_numpy(); vm, vx = vm.loc[keep].reset_index(drop=True), vx[keep]
vfp = [fp for fp, flag in zip(vfp, keep) if flag]

x = np.vstack([tx, vx]); meta = pd.concat([tm, vm], ignore_index=True)
z = TSNE(n_components=2, perplexity=25, learning_rate="auto", init="pca",
         max_iter=2000, random_state=SEED).fit_transform(x)
meta["tsne_1"], meta["tsne_2"] = z[:, 0], z[:, 1]
nearest = np.asarray([max(DataStructs.BulkTanimotoSimilarity(fp, tfp)) for fp in vfp])
train_loo = np.asarray([
    max(DataStructs.BulkTanimotoSimilarity(fp, tfp[:i] + tfp[i + 1:]))
    for i, fp in enumerate(tfp)
])
nearest_map = dict(zip(vm.compound, nearest)); meta["maximum_training_tanimoto"] = meta.compound.map(nearest_map)
meta.to_csv(OUT / "dilimap_morgan_tsne_coordinates.csv", index=False)
pd.DataFrame({"cohort": "training_leave_one_out", "maximum_tanimoto": train_loo}).to_csv(
    OUT / "dilimap_training_leave_one_out_similarity.csv", index=False)
ks = ks_2samp(train_loo, nearest, alternative="two-sided", method="auto")
summary = pd.DataFrame({"measure": ["n_training", "n_heldout", "training_loo_max_tanimoto_median",
    "training_loo_max_tanimoto_q1", "training_loo_max_tanimoto_q3", "heldout_max_tanimoto_median",
    "heldout_max_tanimoto_q1", "heldout_max_tanimoto_q3", "heldout_max_tanimoto_min", "heldout_max_tanimoto_max",
    "two_sample_ks_D", "two_sample_ks_p_value"],
    "value": [len(tm), len(vm), np.median(train_loo), np.quantile(train_loo, .25),
              np.quantile(train_loo, .75), np.median(nearest), np.quantile(nearest, .25),
              np.quantile(nearest, .75), np.min(nearest), np.max(nearest), ks.statistic, ks.pvalue]})
summary.to_csv(OUT / "dilimap_chemical_space_summary.csv", index=False)

# Select molecular examples by a prespecified, reproducible rule rather than by visual appeal:
# two lowest-similarity, two highest-similarity, then two largest absolute probability errors
# not already selected. These examples are descriptive and do not define an applicability cutoff.
manifest = pd.read_csv(ROOT / "journal_of_cheminformatics_submission" /
                       "code_and_reproducibility" / "heldout_compound_manifest.csv")
examples = vm[["compound", "smiles", "y"]].copy()
examples["maximum_training_tanimoto"] = examples.compound.map(nearest_map)
examples = examples.merge(manifest[["compound", "p"]], on="compound", how="left")
examples["absolute_probability_error"] = (examples.p - examples.y).abs()
chosen = []
for idx in examples.nsmallest(2, "maximum_training_tanimoto").index: chosen.append(idx)
for idx in examples.nlargest(2, "maximum_training_tanimoto").index:
    if idx not in chosen: chosen.append(idx)
for idx in examples.nlargest(len(examples), "absolute_probability_error").index:
    if idx not in chosen: chosen.append(idx)
    if len(chosen) == 6: break
selected = examples.loc[chosen].copy()
selected["selection_rule"] = (["lowest similarity"] * 2 + ["highest similarity"] * 2 +
                              ["largest probability error"] * 2)[:len(selected)]
selected.to_csv(OUT / "heldout_molecular_examples_prespecified.csv", index=False)

mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":8.2,"axes.titlesize":9,
    "axes.labelsize":8.2,"pdf.fonttype":42,"ps.fonttype":42,
    "axes.spines.top":False,"axes.spines.right":False})
blue, orange, navy, grey, light = "#6F91CA", "#E29E66", "#214C97", "#778795", "#E9EFF4"
fig = plt.figure(figsize=(10.5, 6.3))
gs = fig.add_gridspec(2, 3, height_ratios=[1.0, .92], hspace=.40, wspace=.34)
axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
ax = axes[0]
for cohort, colour, marker, size in [("Training",blue,"o",25),("Held-out validation",orange,"^",42)]:
    q=meta[meta.cohort==cohort]; ax.scatter(q.tsne_1,q.tsne_2,s=size,marker=marker,color=colour,
        alpha=.78,edgecolor="white",linewidth=.35,label=f"{cohort} (n={len(q)})")
ax.text(-.12,1.08,"A",transform=ax.transAxes,fontsize=11,weight="bold",va="top",color="#27343F")
ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2"); ax.legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,fontsize=6.1); ax.grid(color=light,lw=.6)
ax=axes[1]; bins=np.linspace(.10,1.0,19)
ax.hist(train_loo,bins=bins,color=blue,alpha=.58,density=True,edgecolor="white",
        label=f"Training leave-one-out (median {np.median(train_loo):.2f})")
ax.hist(nearest,bins=bins,color=orange,alpha=.72,density=True,edgecolor="white",
        label=f"Held-out to training (median {np.median(nearest):.2f})")
ax.axvline(np.median(train_loo),color=blue,ls="--",lw=1.2)
ax.axvline(np.median(nearest),color=orange,ls="--",lw=1.2)
ax.text(-.12,1.08,"B",transform=ax.transAxes,fontsize=11,weight="bold",va="top",color="#27343F")
ax.set_xlabel("Maximum Morgan Tanimoto similarity"); ax.set_ylabel("Density")
ax.legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,1.01),ncol=1,fontsize=5.8); ax.grid(axis="y",color=light,lw=.6)
ax=axes[2]
for values,colour,label in [(train_loo,blue,"Training leave-one-out"),(nearest,orange,"Held-out to training")]:
    s=np.sort(values); ecdf=np.arange(1,len(s)+1)/len(s)
    ax.step(s,ecdf,where="post",color=colour,lw=1.8,label=label)
ax.text(-.12,1.08,"C",transform=ax.transAxes,fontsize=11,weight="bold",va="top",color="#27343F")
ax.set_xlabel("Maximum Morgan Tanimoto similarity"); ax.set_ylabel("Empirical cumulative probability")
ax.set_xlim(.1,1.0); ax.set_ylim(0,1.02); ax.legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,1.01),ncol=1,fontsize=5.8); ax.grid(color=light,lw=.6)
ax_cards = fig.add_subplot(gs[1, :]); ax_cards.axis("off")
ax_cards.text(-.015,1.02,"D",transform=ax_cards.transAxes,fontsize=11,weight="bold",va="top",color="#27343F")
for i, row in enumerate(selected.itertuples(index=False)):
    x0=(i % 3)/3; y0=.53 if i < 3 else .02
    card=ax_cards.inset_axes([x0+.01,y0,.31,.42]); card.axis("off")
    mol=Chem.MolFromSmiles(row.smiles)
    img=np.asarray(Draw.MolToImage(mol,size=(360,220),kekulize=True))
    card.imshow(img,extent=(.06,.94,.30,.98),aspect="auto"); card.set_xlim(0,1); card.set_ylim(0,1)
    truth="DILI" if int(row.y)==1 else "No DILI"
    card.text(.5,.25,row.compound,transform=card.transAxes,ha="center",va="top",fontsize=7.2,weight="bold",color=navy)
    card.text(.5,.14,f"{row.selection_rule}\ntruth {truth}; p={row.p:.2f}; max Tanimoto={row.maximum_training_tanimoto:.2f}",
              transform=card.transAxes,ha="center",va="top",fontsize=5.6,color=grey,linespacing=1.12)
fig.savefig(FIG/"Supplementary_Figure_S11_chemical_space_and_examples.pdf",bbox_inches="tight")
plt.close(fig); print(summary.to_string(index=False))

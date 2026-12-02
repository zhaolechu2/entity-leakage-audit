from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "journal_of_cheminformatics_submission" / "supplementary_figures"
OUT.mkdir(parents=True, exist_ok=True)
NAVY = "#214C97"; BLUE = "#6F91CA"; TEAL = "#4D8624"; RED = "#F06260"
PURPLE = "#A58BB0"; GREY = "#778795"; LIGHT = "#E9EFF4"; DARK = "#161717"
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.2,
                     "axes.titlesize": 8.5, "axes.labelsize": 8.2,
                     "xtick.labelsize": 7.2, "ytick.labelsize": 7.2,
                     "legend.fontsize": 6.8, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42,
                     "savefig.bbox": "tight", "savefig.pad_inches": .05})


def panel(ax, label):
    ax.text(-.14, 1.08, label, transform=ax.transAxes, fontsize=11,
            weight="bold", color=DARK, va="top")


def title(ax, value):
    return None


meta = pd.read_csv(
    ROOT / "data_raw" / "rat_liver_unified_zenodo" / "extracted" /
    "per_source" / "dm_affy_metadata.tsv", sep="\t"
)
summary = pd.read_csv(
    ROOT / "phase11_drugmatrix_audit" / "drugmatrix_within_resource_audit_summary.csv"
)
diagnostics = pd.read_csv(
    ROOT / "phase11_drugmatrix_audit" /
    "drugmatrix_within_resource_leakage_diagnostics.csv"
)

fig, axs = plt.subplots(2, 2, figsize=(7.8, 6.8),
                        gridspec_kw={"hspace": .44, "wspace": .38})

ax = axs[0, 0]; panel(ax, "A"); title(ax, "Repeated DrugMatrix conditions per compound")
# Use the exact 128-compound eligible set reconstructed from the audit inputs.
endpoints = pd.read_csv(ROOT / "phase0_feasibility_audit" /
                        "drugmatrix_compound_endpoint_matrix.csv")
endpoints["key"] = endpoints["CHEMICAL"].str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
structures = pd.read_csv(ROOT / "phase1_structure_space_audit" / "structure_inventory.csv")
eligible = set(endpoints["key"]) & set(structures.loc[
    structures["dataset"].eq("DrugMatrix") & structures["smiles"].notna(),
    "normalized_name"])
counts = meta.loc[meta["drug_norm"].isin(eligible)].groupby("drug_norm").size()
bins = np.arange(1, counts.max() + 2) - .5
ax.hist(counts, bins=bins, color=PURPLE, edgecolor="white")
ax.axvline(counts.median(), color=GREY, ls="--", lw=1)
ax.set_xlabel("Condition rows per compound"); ax.set_ylabel("Compounds")
ax.grid(axis="y", color=LIGHT); ax.text(.96, .92, f"n = {len(counts)}; median = {counts.median():.0f}",
                                        transform=ax.transAxes, ha="right", color=GREY)

ax = axs[0, 1]; panel(ax, "B"); title(ax, "Pathology class support")
support = summary.loc[summary["analysis"].eq("observed_labels")].groupby("endpoint", as_index=False).first()
support = support.set_index("endpoint").loc[["hypertrophy", "lipid_accumulation", "necrosis"]].reset_index()
y = np.arange(3); pos = support["n_positive"].to_numpy(); neg = support["n_negative"].to_numpy()
ax.barh(y, pos, color=RED, label="Positive"); ax.barh(y, neg, left=pos, color=BLUE, label="Negative")
ax.set_yticks(y, ["Hypertrophy", "Lipid accumulation", "Necrosis"]); ax.invert_yaxis()
ax.set_xlabel("Compounds"); ax.grid(axis="x", color=LIGHT)
ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.01),
          borderaxespad=0)
for yy, p, n in zip(y, pos, neg):
    ax.text(p / 2, yy, f"{int(p)}", ha="center", va="center", color="white", weight="bold")
    ax.text(p + n / 2, yy, f"{int(n)}", ha="center", va="center", color="white", weight="bold")

ax = axs[1, 0]; panel(ax, "C"); title(ax, "Permutation leakage gap by representation")
order = [("hypertrophy", "Hypertrophy"), ("lipid_accumulation", "Lipid"), ("necrosis", "Necrosis")]
positions = []; labels = []
for index, (endpoint, display) in enumerate(order):
    for offset, representation, color in [(-.13, "identity", PURPLE), (.13, "structure", TEAL)]:
        row = diagnostics[(diagnostics["endpoint"].eq(endpoint)) &
                          (diagnostics["representation"].eq(representation))].iloc[0]
        yy = index + offset; positions.append((yy, row, color));
    labels.append(display)
for yy, row, color in positions:
    mean = row["auroc_gap_mean"]
    ax.errorbar(mean, yy,
                xerr=[[mean-row["auroc_gap_q025"]], [row["auroc_gap_q975"]-mean]],
                fmt="o", color=color, capsize=2, ms=4)
ax.axvline(0, color=GREY, ls="--", lw=.8); ax.set_yticks(range(3), labels); ax.invert_yaxis()
ax.set_xlabel("Random-row minus grouped AUROC"); ax.set_xlim(-.03, .62); ax.grid(axis="x", color=LIGHT)
ax.legend([mpl.lines.Line2D([], [], marker="o", ls="", color=PURPLE),
           mpl.lines.Line2D([], [], marker="o", ls="", color=TEAL)],
          ["Identity", "Structure"], frameon=False, loc="lower center", bbox_to_anchor=(.5,1.01), ncol=2)

ax = axs[1, 1]; panel(ax, "D"); title(ax, "Observed-label structure performance")
for endpoint, display in order:
    q = summary[(summary["endpoint"].eq(endpoint)) &
                (summary["representation"].eq("structure")) &
                (summary["analysis"].eq("observed_labels"))]
    random = q.loc[q["split"].eq("random_row"), "auroc_mean"].iloc[0]
    grouped = q.loc[q["split"].eq("entity_grouped"), "auroc_mean"].iloc[0]
    ax.plot([0, 1], [random, grouped], marker="o", lw=1.5, label=display)
ax.axhline(.5, color=GREY, ls="--", lw=.8); ax.set_xticks([0, 1], ["Random\nrow", "Entity\ngrouped"])
ax.set_ylabel("AUROC"); ax.set_ylim(.35, 1.03); ax.grid(axis="y", color=LIGHT); ax.legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,1.01),ncol=3,fontsize=5.8)

fig.savefig(OUT / "Supplementary_Figure_S12_DrugMatrix_within_resource_audit.pdf")
plt.close(fig)
print(OUT / "Supplementary_Figure_S12_DrugMatrix_within_resource_audit.pdf")

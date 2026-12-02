from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "phase10_second_dataset_tggates"
OUT = ROOT / "journal_of_cheminformatics_submission" / "supplementary_figures"
OUT.mkdir(parents=True, exist_ok=True)

NAVY="#214C97"; BLUE="#6F91CA"; TEAL="#4D8624"; ORANGE="#E29E66"
RED="#F06260"; PURPLE="#A58BB0"; GREY="#778795"; LIGHT="#E9EFF4"; DARK="#161717"
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":8.2,"axes.titlesize":9,
    "axes.labelsize":8.2,"xtick.labelsize":7.2,"ytick.labelsize":7.2,
    "legend.fontsize":6.8,"axes.spines.top":False,"axes.spines.right":False,
    "pdf.fonttype":42,"ps.fonttype":42,"savefig.bbox":"tight","savefig.pad_inches":.05})

metrics = pd.read_csv(DATA / "tggates_repeated_measure_audit_metrics.csv")
summary = pd.read_csv(DATA / "tggates_repeated_measure_audit_summary.csv")

def panel(ax, label):
    ax.text(-.12, 1.08, label, transform=ax.transAxes, fontsize=11, weight="bold",
            va="top", color=DARK)

def title(ax, text):
    return None

fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.7), gridspec_kw={"wspace":.36,"hspace":.47})

ax=axes[0,0]; panel(ax,"A"); ax.axis("off"); ax.set_xlim(.04,.96); ax.set_ylim(.26,.88); title(ax,"Open TG-GATEs data topology")
# A compact Figure-1-style topology: line-only molecules, repeated rows and
# outlined endpoints. Text is kept outside data glyphs whenever possible.
def molecule(x,y,kind=0,s=.038,color=BLUE):
    if kind == 0:
        pts=[(x+s*np.cos(np.pi/3*k),y+s*np.sin(np.pi/3*k)) for k in range(6)]
        ax.plot([p[0] for p in pts+[pts[0]]],[p[1] for p in pts+[pts[0]]],color=color,lw=1.0)
        # alternating inner bonds and two substituents make the glyph read as
        # a chemical structure rather than a generic hexagon.
        for a,b in [(0,1),(2,3),(4,5)]:
            p,q=pts[a],pts[b]
            ax.plot([x+.72*(p[0]-x),x+.72*(q[0]-x)],[y+.72*(p[1]-y),y+.72*(q[1]-y)],color=color,lw=.65)
        ax.plot([pts[0][0],pts[0][0]+.95*s],[pts[0][1],pts[0][1]+.18*s],color=color,lw=1.0)
        ax.plot([pts[3][0],pts[3][0]-.75*s],[pts[3][1],pts[3][1]-.42*s],color=color,lw=1.0)
    elif kind == 1:
        # fused bicyclic scaffold.
        for dx in (-.48*s,.48*s):
            pts=[(x+dx+.72*s*np.cos(np.pi/3*k),y+.72*s*np.sin(np.pi/3*k)) for k in range(6)]
            ax.plot([p[0] for p in pts+[pts[0]]],[p[1] for p in pts+[pts[0]]],color=color,lw=1.0)
        ax.plot([x+.96*s,x+1.55*s],[y,y+.42*s],color=color,lw=1.0)
    else:
        pts=[(x+s*np.cos(np.pi/2+2*np.pi*k/5),y+s*np.sin(np.pi/2+2*np.pi*k/5)) for k in range(5)]
        ax.plot([p[0] for p in pts+[pts[0]]],[p[1] for p in pts+[pts[0]]],color=color,lw=1.0)
        ax.text(x-.42*s,y+.18*s,'N',ha='center',va='center',fontsize=4.5,color=color)
        ax.plot([pts[2][0],pts[2][0]-.75*s],[pts[2][1],pts[2][1]-.32*s],color=color,lw=1.0)

# Compact, low-contrast stage labels avoid competing with the data glyphs.
stage_color="#5F7385"
ax.text(.15,.785,"Chemical set",ha="center",color=stage_color,fontsize=6.8)
ax.text(.48,.785,"Exposure duration",ha="center",color=stage_color,fontsize=6.8)
ax.text(.82,.785,"Liver endpoints",ha="center",color=stage_color,fontsize=6.8)
for x0,x1 in [(.08,.24),(.30,.66),(.71,.93)]:
    ax.plot([x0,x1],[.755,.755],color="#C5CDD4",lw=.65)

# Multiple molecular glyphs indicate chemical diversity without decorative fill.
for i,(x,y,c) in enumerate([(.120,.69,NAVY),(.175,.60,BLUE),(.120,.51,TEAL)]):
    molecule(x,y,i,.041,c)
ax.text(.15,.425,"n = 131",ha="center",color=GREY,fontsize=6.1)
ax.annotate("",xy=(.285,.60),xytext=(.235,.60),arrowprops=dict(arrowstyle="-|>",mutation_scale=7,color="#9AA4AE",lw=.7))

# Three study days, each represented by repeated dose/condition rows.
days=[4,15,29]; ypos=[.70,.60,.50]
for day,y in zip(days,ypos):
    ax.text(.385,y,f'{day} days',ha="right",va="center",color=TEAL,fontsize=6.1)
    for k in range(4):
        xx=.423+k*.054
        ax.add_patch(mpl.patches.Rectangle((xx-.020,y-.021),.040,.042,facecolor="white",edgecolor=BLUE,lw=.60))
        if k<3: ax.plot([xx+.020,xx+.034],[y,y],color="#C5CDD4",lw=.55)
ax.text(.48,.425,"1,172 dose-time rows",ha="center",color=GREY,fontsize=6.1)
ax.annotate("",xy=(.685,.60),xytext=(.635,.60),arrowprops=dict(arrowstyle="-|>",mutation_scale=7,color="#9AA4AE",lw=.7))

# The two endpoint boxes form one vertically centred block whose outer edges
# align with the top and bottom repeated-condition rows.
ax.plot([.685,.700],[.60,.60],color="#9AA4AE",lw=.7)
ax.plot([.700,.700],[.515,.685],color="#C5CDD4",lw=.7)
endpoint_specs=[(.685,ORANGE,"Hypertrophy"),(.515,PURPLE,"Any liver\nfinding")]
for y,c,label in endpoint_specs:
    fill="#FBF3EC" if c==ORANGE else "#F4F1F7"
    ax.plot([.700,.715],[y,y],color="#C5CDD4",lw=.7)
    ax.add_patch(mpl.patches.Rectangle((.715,y-.0625),.215,.125,facecolor=fill,edgecolor=c,lw=.80))
    ax.text(.8225,y,label,ha="center",va="center",color=DARK,fontsize=6.3,linespacing=1.05)
ax.text(.820,.425,"Compound-level scoring",ha="center",color=GREY,fontsize=5.9)

ax=axes[0,1]; panel(ax,"B"); title(ax,"Permutation control reproduces identity leakage")
q=metrics[(metrics.representation=="identity")&(metrics.analysis=="compound_label_permutation")].copy()
q["Split"]=q.split.map({"random_condition_row":"Random condition row","compound_grouped":"Compound grouped"})
q["Endpoint"]=q.endpoint.map({"hypertrophy":"Hypertrophy","any_nonspontaneous_29d_liver_finding":"Any liver finding"})
for j,(split,c,marker) in enumerate([("Random condition row",RED,"D"),("Compound grouped",TEAL,"o")]):
    z=q[q.Split==split].groupby("Endpoint",as_index=False).agg(mean=("auroc","mean"),sd=("auroc","std"))
    z=z.set_index("Endpoint").reindex(["Hypertrophy","Any liver finding"])
    x=np.arange(2)+(j-.5)*.16
    ax.errorbar(x,z["mean"],yerr=z["sd"],fmt=marker,color=c,capsize=2.5,ms=6,label=split,zorder=3)
ax.axhline(.5,color="#9AA4AE",ls=(0,(3,2)),lw=.9); ax.set_ylim(.4,1.04); ax.set_xticks(range(2),["Hypertrophy","Any liver finding"]); ax.set_xlabel(""); ax.set_ylabel("Compound-level AUROC"); ax.grid(axis="y",color=LIGHT); ax.legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,fontsize=6.0)

ax=axes[1,0]; panel(ax,"C"); title(ax,"Structure signal collapses after identity separation")
q=summary[(summary.representation=="structure")&(summary.analysis=="observed_labels")].copy()
order=["random_condition_row","compound_grouped","murcko_scaffold_grouped","butina_cluster_grouped"]
labels=["Random\nrow","Compound\ngrouped","Murcko\nscaffold","Butina\ncluster"]
for endpoint,c,marker in [("hypertrophy",BLUE,"o"),("any_nonspontaneous_29d_liver_finding",ORANGE,"D")]:
    z=q[q.endpoint==endpoint].set_index("split").reindex(order)
    ax.errorbar(range(4),z.auroc_mean,yerr=z.auroc_sd,marker=marker,color=c,capsize=2.5,lw=1.5,
                label="Hypertrophy" if endpoint=="hypertrophy" else "Any liver finding")
ax.axhline(.5,color="#9AA4AE",ls=(0,(3,2)),lw=.9); ax.set_xticks(range(4),labels); ax.set_ylim(.45,1.03); ax.set_ylabel("Compound-level AUROC"); ax.grid(axis="y",color=LIGHT); ax.legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,fontsize=6.0)

ax=axes[1,1]; panel(ax,"D"); title(ax,"Row splitting inflates expression performance")
q=summary[(summary.representation=="expression")&(summary.analysis=="observed_labels")].copy()
positions=np.arange(2); width=.32
for j,(endpoint,c) in enumerate([("hypertrophy",BLUE),("any_nonspontaneous_29d_liver_finding",ORANGE)]):
    z=q[q.endpoint==endpoint].set_index("split")
    vals=[z.loc["random_condition_row","auroc_mean"],z.loc["compound_grouped","auroc_mean"]]
    errs=[z.loc["random_condition_row","auroc_sd"],z.loc["compound_grouped","auroc_sd"]]
    ax.bar(positions+(j-.5)*width,vals,width,yerr=errs,color=c,capsize=2.5,label="Hypertrophy" if j==0 else "Any liver finding")
ax.axhline(.5,color="#9AA4AE",ls=(0,(3,2)),lw=.9); ax.set_xticks(positions,["Random condition row","Compound grouped"]); ax.set_ylim(.45,1.03); ax.set_ylabel("Compound-level AUROC"); ax.grid(axis="y",color=LIGHT); ax.legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,fontsize=6.0)

fig.savefig(OUT/"Supplementary_Figure_S13_detailed_tggates_audit.pdf")
plt.close(fig)

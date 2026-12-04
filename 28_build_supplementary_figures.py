from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'journal_of_cheminformatics_submission'/'supplementary_figures'
OUT.mkdir(parents=True,exist_ok=True)
NAVY='#214C97'; BLUE='#6F91CA'; CYAN='#B4CBE2'; TEAL='#4D8624'; ORANGE='#E29E66'; RED='#F06260'; PURPLE='#A58BB0'; GREY='#778795'; LIGHT='#E9EFF4'; DARK='#161717'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.bbox':'tight','savefig.pad_inches':.05})

def panel(ax,s): ax.text(-.12,1.08,s,transform=ax.transAxes,fontsize=11,weight='bold',va='top',color=DARK)
def title(ax,s):
    # Panel titles are intentionally omitted; panel letters, axes and legends
    # carry the hierarchy consistently with the main figures.
    return None
def chance(ax): ax.axhline(.5,color='#9AA4AE',ls=(0,(3,2)),lw=.9,zorder=0)
def save(fig,n):
    fig.savefig(OUT/f'Supplementary_Figure_{n}.pdf')
    plt.close(fig)

def s1():
    layers=pd.read_csv(ROOT/'phase0_feasibility_audit/dataset_layer_counts.csv')
    ints=pd.read_csv(ROOT/'phase0_feasibility_audit/compound_intersection_counts.csv')
    cov=pd.read_csv(ROOT/'phase1_structure_space_audit/structure_coverage_summary.csv')
    fig,axs=plt.subplots(1,3,figsize=(9.2,3.3),gridspec_kw={'wspace':.58,'width_ratios':[1.22,1.10,.82]})
    ax=axs[0]; panel(ax,'A'); y=np.arange(len(layers)); ax.barh(y,layers.n_compounds,color=BLUE); ax.set_yticks(y,layers.data_layer); ax.invert_yaxis(); ax.set_xlabel('Compounds'); title(ax,'Available DILImap data layers'); ax.grid(axis='x',color=LIGHT)
    ax=axs[1]; panel(ax,'B'); y=np.arange(len(ints)); ax.barh(y,ints.n_compounds,color=TEAL); ax.set_yticks(y,ints['set'].str.replace('_',' ')); ax.invert_yaxis(); ax.set_xlabel('Compounds'); title(ax,'Compound intersections'); ax.grid(axis='x',color=LIGHT)
    ax=axs[2]; panel(ax,'C'); x=np.arange(len(cov)); bars=ax.bar(x,cov.structure_coverage*100,color=[BLUE,ORANGE,TEAL]); ax.set_xticks(x,cov.dataset,rotation=18,ha='right'); ax.tick_params(axis='x',labelsize=6.3); ax.set_ylim(85,101); ax.set_ylabel('Structure coverage (%)'); title(ax,'Structure availability'); ax.grid(axis='y',color=LIGHT)
    for b,r in zip(bars,cov.itertuples()): ax.text(b.get_x()+b.get_width()/2,r.structure_coverage*100+.35,f'{r.n_with_structure}/{r.n_compounds}',ha='center',fontsize=7)
    save(fig,'S1_data_inventory')

def s2():
    sim=pd.read_csv(ROOT/'phase1_structure_space_audit/external_max_similarity_to_tggates.csv')
    fig,axs=plt.subplots(1,2,figsize=(7.2,3.4),gridspec_kw={'wspace':.30})
    ax=axs[0]; panel(ax,'A')
    for ds,c in [('DrugMatrix',PURPLE),('DILImap',BLUE)]:
        q=sim[sim.dataset==ds].max_tanimoto_to_TGGATES.dropna();
        if len(q): sns.kdeplot(q,ax=ax,label=f'{ds} (n={len(q)})',color=c,fill=False,lw=1.8)
    ax.axvline(.5,color=GREY,ls='--'); ax.axvline(.7,color=GREY,ls=':'); ax.set_xlim(0,1.02); ax.set_xlabel('Maximum Tanimoto similarity to TG-GATEs'); ax.set_ylabel('Density'); title(ax,'External chemical proximity'); ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,fontsize=6.2)
    ax=axs[1]; panel(ax,'B'); rows=[]
    for ds,g in sim.groupby('dataset'):
        rows.append([ds,(g.max_tanimoto_to_TGGATES<.5).mean(),(g.max_tanimoto_to_TGGATES<.7).mean()])
    q=pd.DataFrame(rows,columns=['dataset','lt05','lt07']).set_index('dataset')
    q.plot(kind='bar',ax=ax,color=[ORANGE,BLUE],width=.72); ax.set_ylabel('Fraction of compounds'); ax.set_xlabel(''); ax.set_ylim(0,1); ax.tick_params(axis='x',rotation=0); title(ax,'Compounds outside similarity thresholds'); ax.legend(['Similarity < 0.5','Similarity < 0.7'],frameon=False,fontsize=6.2,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2)
    save(fig,'S2_chemical_space')

def s3():
    df=pd.read_csv(ROOT/'phase4_robustness/compound_identity_permutation_metrics.csv')
    fig,axs=plt.subplots(1,2,figsize=(7.2,3.5),gridspec_kw={'wspace':.32})
    for ai,(analysis,lab) in enumerate([('observed_labels','Observed labels'),('compound_label_permutation','Permuted labels')]):
        ax=axs[ai]; panel(ax,chr(65+ai)); q=df[df.analysis==analysis].copy(); q['group']=q.split.map({'random_dose_row':'Random row','compound_grouped':'Grouped'})+'\n'+q.representation.map({'structure':'Structure','compound_identity':'Identity'})
        sns.stripplot(data=q,x='group',y='auroc',hue='representation',palette={'structure':BLUE,'compound_identity':PURPLE},jitter=.18,size=3.2,ax=ax,legend=False)
        chance(ax); ax.set_ylim(.3,1.03); ax.set_xlabel(''); ax.set_ylabel('AUROC'); ax.tick_params(axis='x',rotation=0,labelsize=6.3); title(ax,lab); ax.grid(axis='y',color=LIGHT)
    save(fig,'S3_leakage_repeats')

def s4():
    df=pd.read_csv(ROOT/'phase5_final_robustness/model_family_metrics.csv')
    q=df[df.benchmark=='DILImap']
    fig,axs=plt.subplots(1,3,figsize=(8.2,3.5),gridspec_kw={'wspace':.36})
    for pi,(ax,metric,ylab,ttl) in enumerate(zip(axs,['auroc','average_precision','brier'],['AUROC','Average precision','Brier score'],['AUROC across\nmodel families','Average precision across\nmodel families','Brier score across\nmodel families'])):
        panel(ax,chr(65+pi))
        for rep,c,off in [('expression',ORANGE,-.12),('structure',BLUE,.12)]:
            for j,m in enumerate(['logistic','random_forest','extra_trees']):
                a=q[(q.representation==rep)&(q.model==m)&(q.evaluation=='compound_cv')][metric]
                e=q[(q.representation==rep)&(q.model==m)&(q.evaluation=='strict_external')][metric]
                if len(a): ax.errorbar(j+off,a.mean(),yerr=a.std(ddof=1),fmt='o',color=c,capsize=2)
                if len(e): ax.scatter(j+off,e.iloc[0],marker='D',s=42,color=c,edgecolor='white',lw=.5)
        ax.set_xticks(range(3),['Logistic','RF','ET']); ax.set_ylabel(ylab); ax.grid(axis='y',color=LIGHT); title(ax,ttl)
    handles=[mpl.lines.Line2D([],[],marker='o',ls='',color=GREY),mpl.lines.Line2D([],[],marker='D',ls='',color=GREY),mpl.lines.Line2D([],[],lw=2,color=ORANGE),mpl.lines.Line2D([],[],lw=2,color=BLUE)]
    fig.legend(handles,['Compound CV','Held-out validation','Pathway','Structure'],frameon=False,fontsize=6.4,loc='upper center',bbox_to_anchor=(.5,.995),ncol=4,columnspacing=1.3)
    fig.subplots_adjust(top=.86,bottom=.12)
    save(fig,'S4_dilimap_model_families')

def s5():
    df=pd.read_csv(ROOT/'phase4_robustness/external_calibration_metrics.csv')
    labs=[]
    for r in df.itertuples(): labs.append(('DILImap '+r.representation) if r.benchmark.startswith('DILImap') else (r.endpoint+' '+r.representation))
    fig,axs=plt.subplots(1,3,figsize=(8.4,3.8),gridspec_kw={'wspace':.42})
    y=np.arange(len(df)); cols=[BLUE if x=='structure' else ORANGE for x in df.representation]
    ax=axs[0]; panel(ax,'A'); ax.scatter(df.calibration_slope,y,c=cols); [ax.plot([lo,hi],[i,i],color=cols[i]) for i,(lo,hi) in enumerate(zip(df.calibration_slope_lo,df.calibration_slope_hi))]; ax.axvline(1,color=TEAL,ls='--'); ax.set_yticks(y,labs); ax.invert_yaxis(); ax.set_xlabel('Calibration slope'); title(ax,'Held-out / cross-database slope')
    ax=axs[1]; panel(ax,'B'); ax.barh(y,df.adaptive_ece,color=cols); ax.set_yticks(y,[]); ax.invert_yaxis(); ax.set_xlabel('Adaptive ECE'); title(ax,'Expected calibration error'); ax.grid(axis='x',color=LIGHT)
    ax=axs[2]; panel(ax,'C'); ax.barh(y,df.brier,color=cols); ax.set_yticks(y,[]); ax.invert_yaxis(); ax.set_xlabel('Brier score'); title(ax,'Held-out / cross-database error'); ax.grid(axis='x',color=LIGHT)
    save(fig,'S5_external_calibration')

def s6():
    df=pd.read_csv(ROOT/'phase3_baseline_generalization/dilimap_conformal_repeats.csv')
    fig,axs=plt.subplots(2,2,figsize=(7.4,6.2),gridspec_kw={'wspace':.34,'hspace':.43})
    base=df[np.isclose(df.nominal_coverage,.90)].copy(); display=base.copy(); display['cohort']=display.cohort.map({'in_domain_compound_test':'In-domain\ncompound test','external_validation':'Held-out\nvalidation'})
    for pi,(ax,metric,ylab,ttl) in enumerate(zip(axs.flat[:3],['coverage','mean_set_size','singleton_rate'],['Coverage','Mean set size','Singleton rate'],['Coverage at 90% nominal','Set size at 90% nominal','Singleton rate at 90% nominal'])):
        panel(ax,chr(65+pi)); sns.boxplot(data=display,x='cohort',y=metric,hue='representation',palette={'pathway':ORANGE,'structure':BLUE},ax=ax,fliersize=0)
        ax.set_xlabel(''); ax.tick_params(axis='x',rotation=0,labelsize=6.2); ax.set_ylabel(ylab); ax.grid(axis='y',color=LIGHT); title(ax,ttl)
        if metric=='coverage': ax.axhline(.9,color=TEAL,ls='--')
        if ax.legend_: ax.legend_.remove()
    fig.legend([mpl.patches.Patch(color=ORANGE),mpl.patches.Patch(color=BLUE)],['Pathway','Structure'],frameon=False,fontsize=6.5,loc='upper center',bbox_to_anchor=(.5,.995),ncol=2)
    ax=axs.flat[3]; panel(ax,'D'); title(ax,'Coverage-efficiency trade-off')
    styles={'in_domain_compound_test':'--','external_validation':'-'}
    for rep,c in [('pathway',ORANGE),('structure',BLUE)]:
        for cohort,ls in styles.items():
            q=df[(df.representation==rep)&(df.cohort==cohort)].groupby('nominal_coverage',as_index=False).agg(coverage=('coverage','mean'),mean_set_size=('mean_set_size','mean')).sort_values('nominal_coverage')
            cohort_label='In-domain' if cohort.startswith('in_domain') else 'Held-out'
            ax.plot(q.mean_set_size,q.coverage,marker='o',color=c,ls=ls,label=f'{rep.capitalize()} / {cohort_label}')
    ax.set_xlabel('Mean prediction-set size'); ax.set_ylabel('Empirical coverage'); ax.set_xlim(1.0,2.02); ax.set_ylim(.55,1.01); ax.grid(color=LIGHT); ax.legend(frameon=False,fontsize=5.4,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,columnspacing=.7,handlelength=1.4)
    fig.subplots_adjust(top=.91,bottom=.12)
    save(fig,'S6_conformal_repeats')

def s7():
    fam=pd.read_csv(ROOT/'phase5_final_robustness/model_family_metrics.csv')
    perm=pd.read_csv(ROOT/'phase5_final_robustness/tggates_label_permutation_metrics.csv')
    origin=pd.read_csv(ROOT/'phase4_robustness/dataset_origin_classifier_metrics.csv')
    q=fam[fam.benchmark=='TG-GATEs_to_DrugMatrix'].copy()
    fig,axs=plt.subplots(1,3,figsize=(9.5,3.6),gridspec_kw={'wspace':.42})
    ax=axs[0]; panel(ax,'A')
    for ep,c,off in [('hypertrophy',TEAL,-.12),('necrosis',ORANGE,.12)]:
        z=q[q.endpoint==ep]
        for j,m in enumerate(['logistic','random_forest','extra_trees']):
            a=z[(z.model==m)&(z.evaluation=='compound_cv')].auroc
            e=z[(z.model==m)&(z.evaluation=='strict_external')].auroc
            if len(a): ax.errorbar(j+off,a.mean(),yerr=a.std(ddof=1),fmt='o',color=c,capsize=2)
            if len(e): ax.scatter(j+off,e.iloc[0],marker='D',s=42,color=c,edgecolor='white',lw=.5)
    chance(ax); ax.set_xticks(range(3),['Logistic','RF','ET']); ax.set_ylabel('AUROC'); title(ax,'Internal versus external prediction'); ax.grid(axis='y',color=LIGHT)
    ax.legend([mpl.lines.Line2D([],[],lw=2,color=TEAL),mpl.lines.Line2D([],[],lw=2,color=ORANGE),mpl.lines.Line2D([],[],marker='o',ls='',color=GREY),mpl.lines.Line2D([],[],marker='D',ls='',color=GREY)],['Hypertrophy','Necrosis','Compound CV','DrugMatrix'],frameon=False,fontsize=6)
    ax=axs[1]; panel(ax,'B')
    for i,(ep,c) in enumerate([('hypertrophy',TEAL),('necrosis',ORANGE)]):
        obs=perm[(perm.endpoint==ep)&(perm.analysis=='observed')].auroc
        nul=perm[(perm.endpoint==ep)&(perm.analysis!='observed')].auroc
        if len(nul): sns.violinplot(y=nul,x=np.repeat(i,len(nul)),color=c,inner=None,cut=0,ax=ax)
        if len(obs): ax.scatter(i,obs.mean(),marker='D',s=48,color=DARK,zorder=3)
    chance(ax); ax.set_xticks([0,1],['Hypertrophy','Necrosis']); ax.set_ylabel('Compound-CV AUROC'); title(ax,'Label-permutation audit')
    ax=axs[2]; panel(ax,'C')
    z=origin[origin.benchmark.str.contains('TG-GATEs')].groupby('representation',as_index=False).auroc.mean()
    ax.bar(np.arange(len(z)),z.auroc,color=[TEAL if x=='expression' else PURPLE for x in z.representation])
    ax.set_xticks(np.arange(len(z)),z.representation.str.replace('_',' '),rotation=20,ha='right'); ax.set_ylabel('Dataset-origin AUROC'); ax.set_ylim(.45,1.02); title(ax,'Expression retains dataset origin')
    save(fig,'S7_rat_cross_database_stress_test')

def s8():
    df=pd.read_csv(ROOT/'phase4_robustness/time_harmonization_metrics.csv')
    fig,axs=plt.subplots(1,2,figsize=(7.2,3.5),gridspec_kw={'wspace':.32})
    for pi,(ax,window) in enumerate(zip(axs,['5 d','all'])):
        panel(ax,chr(65+pi))
        for ep,c in [('hypertrophy',BLUE),('necrosis',RED)]:
            q=df[(df.dm_window==window)&(df.endpoint==ep)].copy(); q['day']=q.tg_time.str.extract(r'(\d+)').astype(int)
            ax.plot(q.day,q.auroc,marker='o',color=c,label=ep.capitalize())
        chance(ax); ax.set_xticks([4,15,29]); ax.set_xlabel('TG-GATEs day'); ax.set_ylabel('DrugMatrix AUROC'); ax.set_ylim(.25,.65); title(ax,'DrugMatrix '+window+' window'); ax.grid(color=LIGHT)
    axs[0].legend(frameon=False)
    save(fig,'S8_time_harmonization')

def s9():
    df=pd.read_csv(ROOT/'phase4_robustness/cross_database_label_contingency.csv')
    fig,axs=plt.subplots(2,2,figsize=(6.3,5.7),gridspec_kw={'hspace':.56,'wspace':.42})
    for pi,(ax,((subset,ep),g)) in enumerate(zip(axs.flat,df.groupby(['subset','endpoint']))):
        panel(ax,chr(65+pi))
        mat=np.zeros((2,2),int)
        for r in g.itertuples(): mat[int(r.TG),int(r.DM)]=int(r.n)
        sns.heatmap(mat,annot=True,fmt='d',cmap='Blues',cbar=False,ax=ax,square=True,linewidths=1,linecolor='white')
        subset_label='All shared' if subset=='all_shared' else 'Strict expression shared'
        ax.set_xlabel('DrugMatrix label'); ax.set_ylabel('TG-GATEs label'); title(ax,subset_label+'\n'+ep.capitalize())
    save(fig,'S9_pathology_contingency')

def s10():
    df=pd.read_csv(ROOT/'phase4_robustness/gene_effect_concordance.csv')
    fig,axs=plt.subplots(1,3,figsize=(8.2,3.6),gridspec_kw={'wspace':.37})
    x=np.arange(len(df)); labs=[a+' vs '+b for a,b in zip(df.dataset_a,df.dataset_b)]; cols=[BLUE if x=='hypertrophy' else RED for x in df.endpoint]
    ax=axs[0]; panel(ax,'A'); ax.barh(x,df.spearman_effect_correlation,color=cols); ax.axvline(0,color=GREY,lw=.8); ax.set_yticks(x,labs); ax.invert_yaxis(); ax.set_xlabel('Spearman rho'); title(ax,'Gene-effect correlation')
    ax=axs[1]; panel(ax,'B'); ax.barh(x,df.top200_overlap,color=cols); ax.set_yticks(x,[]); ax.invert_yaxis(); ax.set_xlabel('Top-200 overlap'); title(ax,'Top-gene overlap'); ax.grid(axis='x',color=LIGHT)
    ax=axs[2]; panel(ax,'C'); vals=df.direction_concordance_in_overlap.fillna(0); ax.barh(x,vals,color=cols); ax.set_yticks(x,[]); ax.invert_yaxis(); ax.set_xlim(0,1.05); ax.set_xlabel('Directional concordance'); title(ax,'Direction among overlaps'); ax.grid(axis='x',color=LIGHT)
    axs[2].legend([mpl.patches.Patch(color=BLUE),mpl.patches.Patch(color=RED)],['Hypertrophy','Necrosis'],frameon=False,loc='lower right')
    save(fig,'S10_gene_effect_portability')

def s11():
    traj=pd.read_csv(ROOT/'phase5_final_robustness/dilimap_dose_trajectory_metrics.csv')
    mag=pd.read_csv(ROOT/'phase5_final_robustness/dilimap_response_magnitude_by_dose.csv')
    fig,axs=plt.subplots(1,2,figsize=(7.3,3.7),gridspec_kw={'wspace':.34})
    order=['Low','Middle','Mid-High','High','Mean','4-dose trajectory']
    ax=axs[0]; panel(ax,'A')
    for ev,c,m in [('compound_cv',TEAL,'o'),('strict_external',ORANGE,'D')]:
        vals=[]; err=[]
        for rep in order:
            q=traj[(traj.representation==rep)&(traj.evaluation==ev)].auroc; vals.append(q.mean() if len(q) else np.nan); err.append(q.std(ddof=1) if len(q)>1 else 0)
        label='Compound CV' if ev=='compound_cv' else 'Held-out validation'
        ax.errorbar(range(len(order)),vals,yerr=err,color=c,marker=m,label=label,capsize=2)
    chance(ax); ax.set_xticks(range(len(order)),order,rotation=30,ha='right'); ax.set_ylabel('AUROC'); title(ax,'Dose representation'); ax.legend(frameon=False)
    ax=axs[1]; panel(ax,'B')
    for cohort,c in [('training',BLUE),('external',ORANGE)]:
        q=mag[mag.cohort==cohort]; label='Training' if cohort=='training' else 'Held-out validation'; ax.plot(q.dose_level,q.rank_biserial,marker='o',color=c,label=label)
        for i,r in q.iterrows():
            if r.fdr_q<.05: ax.text(list(q.dose_level).index(r.dose_level),r.rank_biserial+.03,'*',ha='center')
    ax.axhline(0,color=GREY,lw=.8); ax.set_ylabel('Rank-biserial effect'); ax.tick_params(axis='x',rotation=25); title(ax,'DILI vs non-DILI response magnitude'); ax.legend(frameon=False)
    save(fig,'S11_dose_sensitivity')

def s12():
    assoc=pd.read_csv(ROOT/'phase5_final_robustness/dilimap_applicability_associations.csv')
    tert=pd.read_csv(ROOT/'phase5_final_robustness/dilimap_similarity_tertile_performance.csv')
    sel=pd.read_csv(ROOT/'phase5_final_robustness/dilimap_selective_prediction.csv')
    fig,axs=plt.subplots(1,3,figsize=(8.4,3.6),gridspec_kw={'wspace':.38})
    ax=axs[0]; panel(ax,'A'); q=assoc.pivot(index='outcome',columns='representation',values='spearman_rho'); q.plot(kind='bar',ax=ax,color=[ORANGE,BLUE]); ax.axhline(0,color=GREY,lw=.8); ax.set_ylabel('Spearman rho'); ax.set_xlabel(''); ax.tick_params(axis='x',rotation=20); title(ax,'Similarity associations'); ax.legend(frameon=False)
    ax=axs[1]; panel(ax,'B');
    for rep,c in [('pathway',ORANGE),('structure',BLUE)]:
        q=tert[tert.representation==rep]; ax.plot(q.similarity_tertile,q.brier,marker='o',color=c,label=rep.capitalize())
    ax.set_ylabel('Brier score'); ax.set_xlabel('Similarity tertile'); title(ax,'Probability error by domain'); ax.legend(frameon=False)
    ax=axs[2]; panel(ax,'C');
    for rep,c in [('pathway',ORANGE),('structure',BLUE)]:
        q=sel[sel.representation==rep]; ax.plot(q.retained_fraction*100,q.brier,marker='o',color=c,label=rep.capitalize())
    ax.set_xlabel('Retained (%)'); ax.set_ylabel('Brier score'); title(ax,'Selective-prediction error'); ax.legend(frameon=False)
    save(fig,'S12_applicability_details')

def s13():
    sens=pd.read_csv(ROOT/'phase7_reporting_diagnostics/butina_cutoff_sensitivity_summary.csv')
    sizes=pd.read_csv(ROOT/'phase7_reporting_diagnostics/butina_cluster_size_summary.csv')
    size_dist=pd.read_csv(ROOT/'phase7_reporting_diagnostics/butina_cluster_size_distribution.csv')
    folds=pd.read_csv(ROOT/'phase7_reporting_diagnostics/grouped_fold_diagnostics.csv')
    held=pd.read_csv(ROOT/'phase7_reporting_diagnostics/heldout_stratified_bootstrap_summary.csv')
    fig,axs=plt.subplots(2,2,figsize=(8.3,6.4),gridspec_kw={'hspace':.48,'wspace':.36})
    ax=axs[0,0]; panel(ax,'A')
    ax.errorbar(sens.similarity_cutoff,sens.auroc_mean,yerr=sens.auroc_sd,marker='o',color=BLUE,capsize=3,label='AUROC')
    ax.errorbar(sens.similarity_cutoff,sens.ap_mean,yerr=sens.ap_sd,marker='o',color=ORANGE,capsize=3,label='Average precision')
    chance(ax); ax.set_xlabel('Butina similarity cutoff'); ax.set_ylabel('Performance'); ax.set_ylim(.45,.90); title(ax,'Cluster-cutoff sensitivity'); ax.grid(color=LIGHT); ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,fontsize=6.2)
    ax=axs[0,1]; panel(ax,'B')
    cuts=sorted(size_dist.similarity_cutoff.unique()); bottom=np.zeros(len(cuts)); colors=[TEAL,BLUE,PURPLE,ORANGE]
    categories=[('Size 1',lambda z:z==1),('Size 2',lambda z:z==2),('Size 3',lambda z:z==3),('Size 4-6',lambda z:z>=4)]
    for (label,fn),color in zip(categories,colors):
        vals=[]
        for c in cuts:
            q=size_dist[(size_dist.similarity_cutoff==c)&fn(size_dist.cluster_size)]
            vals.append(int(q.n_clusters.sum()))
        ax.bar(cuts,vals,bottom=bottom,width=.065,color=color,label=label); bottom+=np.asarray(vals)
    ax.set_xlabel('Butina similarity cutoff'); ax.set_ylabel('Number of clusters'); title(ax,'Full cluster-size distribution'); ax.grid(axis='y',color=LIGHT); ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=4,fontsize=5.7,columnspacing=.8,handletextpad=.35)
    ax=axs[1,0]; panel(ax,'C')
    q=folds[(folds.split=='butina_cluster_grouped')&(folds.similarity_cutoff==.4)].copy()
    rng=np.random.default_rng(20261030)
    jx=rng.normal(0,.025,len(q)); jy=rng.normal(0,.025,len(q))
    sc=ax.scatter(q.test_positive+jx,q.test_negative+jy,c=q.repeat,cmap='viridis',s=36,alpha=.82,edgecolor='white',lw=.4)
    cb=fig.colorbar(sc,ax=ax,fraction=.046,pad=.03); cb.set_label('Repeat',fontsize=7)
    ax.set_xlabel('DILI compounds per test fold'); ax.set_ylabel('No-DILI compounds per test fold'); title(ax,'Fold-level class support at cutoff 0.40'); ax.grid(color=LIGHT)
    ax=axs[1,1]; panel(ax,'D')
    h=held.set_index('representation'); vals=[h.loc['pathway','brier'],h.loc['structure','brier'],h.loc['structure','baseline_brier_train_prevalence']]
    bars=ax.bar(range(3),vals,color=[ORANGE,BLUE,GREY]); ax.set_xticks(range(3),['Pathway','Structure','Prevalence\nbaseline']); ax.set_ylabel('Brier score (lower is better)'); title(ax,'Held-out probability error'); ax.grid(axis='y',color=LIGHT)
    for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v+.006,f'{v:.3f}',ha='center',fontsize=7)
    save(fig,'S10_reporting_diagnostics')

def s7_composite():
    fam=pd.read_csv(ROOT/'phase5_final_robustness/model_family_metrics.csv')
    perm=pd.read_csv(ROOT/'phase5_final_robustness/tggates_label_permutation_metrics.csv')
    origin=pd.read_csv(ROOT/'phase4_robustness/dataset_origin_classifier_metrics.csv')
    time=pd.read_csv(ROOT/'phase4_robustness/time_harmonization_metrics.csv')
    q=fam[fam.benchmark=='TG-GATEs_to_DrugMatrix'].copy()
    fig,axs=plt.subplots(2,2,figsize=(8.2,6.3),gridspec_kw={'wspace':.38,'hspace':.52})
    ax=axs[0,0]; panel(ax,'A')
    for ep,c,off in [('hypertrophy',TEAL,-.12),('necrosis',ORANGE,.12)]:
        z=q[q.endpoint==ep]
        for j,m in enumerate(['logistic','random_forest','extra_trees']):
            a=z[(z.model==m)&(z.evaluation=='compound_cv')].auroc; e=z[(z.model==m)&(z.evaluation=='strict_external')].auroc
            if len(a): ax.errorbar(j+off,a.mean(),yerr=a.std(ddof=1),fmt='o',color=c,capsize=2)
            if len(e): ax.scatter(j+off,e.iloc[0],marker='D',s=36,color=c,edgecolor='white',lw=.4)
    chance(ax); ax.set_xticks(range(3),['Logistic','RF','ET']); ax.set_ylabel('AUROC'); ax.grid(axis='y',color=LIGHT)
    ax.legend([mpl.lines.Line2D([],[],lw=2,color=TEAL),mpl.lines.Line2D([],[],lw=2,color=ORANGE),mpl.lines.Line2D([],[],marker='o',ls='',color=GREY),mpl.lines.Line2D([],[],marker='D',ls='',color=GREY)],['Hypertrophy','Necrosis','Compound CV','DrugMatrix'],frameon=False,fontsize=5.6,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2)
    ax=axs[0,1]; panel(ax,'B')
    for i,(ep,c) in enumerate([('hypertrophy',TEAL),('necrosis',ORANGE)]):
        obs=perm[(perm.endpoint==ep)&(perm.analysis=='observed')].auroc; nul=perm[(perm.endpoint==ep)&(perm.analysis!='observed')].auroc
        if len(nul): sns.violinplot(y=nul,x=np.repeat(i,len(nul)),color=c,inner=None,cut=0,ax=ax)
        if len(obs): ax.scatter(i,obs.mean(),marker='D',s=42,color=DARK,zorder=3)
    chance(ax); ax.set_xticks([0,1],['Hypertrophy','Necrosis']); ax.set_ylabel('Compound-CV AUROC')
    ax=axs[1,0]; panel(ax,'C'); z=origin[origin.benchmark.str.contains('TG-GATEs')].groupby('representation',as_index=False).auroc.mean()
    for i,r in enumerate(z.itertuples()):
        c=TEAL if r.representation=='expression' else PURPLE; ax.plot([.5,r.auroc],[i,i],color='#C7D0D8',lw=1.2); ax.scatter(r.auroc,i,s=42,color=c,zorder=3)
    ax.axvline(.5,color=GREY,ls='--',lw=.8); ax.set_yticks(range(len(z)),['TG-GATEs vs DrugMatrix\n'+x.replace('_',' ').capitalize() for x in z.representation]); ax.set_xlabel('Dataset-origin AUROC'); ax.set_xlim(.45,1.02); ax.grid(axis='x',color=LIGHT)
    for i,r in enumerate(z.itertuples()): ax.annotate(f'{r.auroc:.2f}',xy=(r.auroc,i),xytext=(-6,7),textcoords='offset points',ha='right',va='bottom',fontsize=6.2,color=DARK)
    ax=axs[1,1]; panel(ax,'D')
    for window,ls in [('5 d','-'),('all','--')]:
        for ep,c in [('hypertrophy',BLUE),('necrosis',RED)]:
            z=time[(time.dm_window==window)&(time.endpoint==ep)].copy(); z['day']=z.tg_time.str.extract(r'(\d+)').astype(int)
            ax.plot(z.day,z.auroc,marker='o',ls=ls,color=c,label=f'{ep.capitalize()} / {window}')
    chance(ax); ax.set_xticks([4,15,29]); ax.set_xlabel('TG-GATEs day'); ax.set_ylabel('DrugMatrix AUROC'); ax.set_ylim(.25,.65); ax.grid(color=LIGHT); ax.legend(frameon=False,fontsize=5.5,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2)
    save(fig,'S7_rat_transportability')

def s8_composite():
    cont=pd.read_csv(ROOT/'phase4_robustness/cross_database_label_contingency.csv')
    eff=pd.read_csv(ROOT/'phase4_robustness/gene_effect_concordance.csv')
    # A-D form one landscape row; the wider canvas preserves legibility while
    # E-G remain a balanced three-panel row below.
    fig=plt.figure(figsize=(12.2,5.8)); gs=fig.add_gridspec(2,12,hspace=.72,wspace=.78)
    for pi,(key,g) in enumerate(cont.groupby(['subset','endpoint'])):
        col=pi*3
        ax=fig.add_subplot(gs[0,col:col+3]); panel(ax,chr(65+pi)); mat=np.zeros((2,2),int)
        for r in g.itertuples(): mat[int(r.TG),int(r.DM)]=int(r.n)
        sns.heatmap(mat,annot=True,fmt='d',cmap='Blues',cbar=False,ax=ax,square=True,linewidths=1,linecolor='white')
        ax.set_xlabel('DrugMatrix'); ax.set_ylabel('TG-GATEs')
        ax.text(.5,1.02,('All shared' if key[0]=='all_shared' else 'Expression shared')+' · '+key[1].capitalize(),transform=ax.transAxes,ha='center',fontsize=6.3,color=GREY)
    x=np.arange(len(eff)); labs=[a+' vs '+b for a,b in zip(eff.dataset_a,eff.dataset_b)]; cols=[BLUE if v=='hypertrophy' else RED for v in eff.endpoint]
    specs=[('spearman_effect_correlation','Spearman rho'),('top200_overlap','Top-200 overlap'),('direction_concordance_in_overlap','Directional concordance')]
    spans=[(0,4),(4,8),(8,12)]
    for j,(field,xlab) in enumerate(specs):
        ax=fig.add_subplot(gs[1,spans[j][0]:spans[j][1]]); panel(ax,chr(69+j)); vals=eff[field].fillna(0); ax.barh(x,vals,color=cols); ax.invert_yaxis(); ax.set_xlabel(xlab); ax.axvline(0,color=GREY,lw=.7); ax.grid(axis='x',color=LIGHT)
        ax.set_yticks(x,labs if j==0 else [])
    fig.legend([mpl.patches.Patch(color=BLUE),mpl.patches.Patch(color=RED)],['Hypertrophy','Necrosis'],frameon=False,loc='upper center',bbox_to_anchor=(.5,.485),ncol=2,fontsize=6.0)
    save(fig,'S8_rat_pathology_and_gene_effects')

def s9_composite():
    traj=pd.read_csv(ROOT/'phase5_final_robustness/dilimap_dose_trajectory_metrics.csv')
    mag=pd.read_csv(ROOT/'phase5_final_robustness/dilimap_response_magnitude_by_dose.csv')
    assoc=pd.read_csv(ROOT/'phase5_final_robustness/dilimap_applicability_associations.csv')
    tert=pd.read_csv(ROOT/'phase5_final_robustness/dilimap_similarity_tertile_performance.csv')
    sel=pd.read_csv(ROOT/'phase5_final_robustness/dilimap_selective_prediction.csv')
    fig=plt.figure(figsize=(9.2,5.9)); gs=fig.add_gridspec(2,6,wspace=.55,hspace=.58)
    top=[fig.add_subplot(gs[0,0:2]),fig.add_subplot(gs[0,2:4]),fig.add_subplot(gs[0,4:6])]
    bottom=[fig.add_subplot(gs[1,1:3]),fig.add_subplot(gs[1,3:5])]
    order=['Low','Middle','Mid-High','High','Mean','4-dose trajectory']; ax=top[0]; panel(ax,'A')
    for ev,c,m in [('compound_cv',TEAL,'o'),('strict_external',ORANGE,'D')]:
        vals=[]; err=[]
        for rep in order:
            q=traj[(traj.representation==rep)&(traj.evaluation==ev)].auroc; vals.append(q.mean() if len(q) else np.nan); err.append(q.std(ddof=1) if len(q)>1 else 0)
        ax.errorbar(range(len(order)),vals,yerr=err,color=c,marker=m,label='Compound CV' if ev=='compound_cv' else 'Held-out',capsize=2)
    chance(ax); ax.set_xticks(range(len(order)),order,rotation=28,ha='right'); ax.set_ylabel('AUROC'); ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,fontsize=5.8)
    ax=top[1]; panel(ax,'B')
    for cohort,c in [('training',BLUE),('external',ORANGE)]:
        q=mag[mag.cohort==cohort]; ax.plot(q.dose_level,q.rank_biserial,marker='o',color=c,label='Training' if cohort=='training' else 'Held-out')
    ax.axhline(0,color=GREY,lw=.8); ax.set_ylabel('Rank-biserial effect'); ax.tick_params(axis='x',rotation=25); ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,fontsize=5.8)
    ax=top[2]; panel(ax,'C'); q=assoc.pivot(index='outcome',columns='representation',values='spearman_rho'); q.plot(kind='bar',ax=ax,color=[ORANGE,BLUE]); ax.axhline(0,color=GREY,lw=.8); ax.set_ylabel('Spearman rho'); ax.set_xlabel(''); ax.tick_params(axis='x',rotation=18); ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,fontsize=5.8)
    ax=bottom[0]; panel(ax,'D')
    for rep,c in [('pathway',ORANGE),('structure',BLUE)]:
        q=tert[tert.representation==rep]; ax.plot(q.similarity_tertile,q.brier,marker='o',color=c,label=rep.capitalize())
    ax.set_ylabel('Brier score'); ax.set_xlabel('Similarity tertile'); ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,fontsize=5.8)
    ax=bottom[1]; panel(ax,'E')
    for rep,c in [('pathway',ORANGE),('structure',BLUE)]:
        q=sel[sel.representation==rep]; ax.plot(q.retained_fraction*100,q.brier,marker='o',color=c,label=rep.capitalize())
    ax.set_xlabel('Retained (%)'); ax.set_ylabel('Brier score'); ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,fontsize=5.8)
    save(fig,'S9_human_sensitivity_and_applicability')

if __name__=='__main__':
    # S1-S6 are built here. Final composite S7-S9 and the dedicated S10-S14
    # figures are produced by their specialised scripts in this package.
    s1(); s2(); s3(); s4(); s5(); s6(); s7_composite(); s8_composite(); s9_composite(); s13()
    print(f'Wrote supplementary figures to {OUT}')

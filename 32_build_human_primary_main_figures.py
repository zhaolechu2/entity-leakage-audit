from pathlib import Path
import json, textwrap
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, RegularPolygon
from sklearn.metrics import roc_curve, roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'journal_of_cheminformatics_submission'/'figures'; OUT.mkdir(parents=True,exist_ok=True)
SUPP=ROOT/'journal_of_cheminformatics_submission'/'supplementary_figures'; SUPP.mkdir(parents=True,exist_ok=True)
NAVY='#214C97'; BLUE='#6F91CA'; CYAN='#B4CBE2'; TEAL='#4D8624'; ORANGE='#E29E66'; RED='#F06260'; PURPLE='#A58BB0'; GREY='#778795'; LIGHT='#E9EFF4'; DARK='#161717'; PALE='#F8F9F9'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.2,'axes.titlesize':9,'axes.labelsize':8.2,'xtick.labelsize':7.2,'ytick.labelsize':7.2,'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'savefig.bbox':'tight','savefig.pad_inches':.05})

def panel(ax,s): ax.text(-.14,1.08,s,transform=ax.transAxes,fontsize=11,weight='bold',color=DARK,va='top')
def title(ax,s): ax.set_title(s,loc='left',fontsize=8.2,weight='bold',color=NAVY,pad=7)
def chance(ax): ax.axhline(.5,color='#9AA4AE',ls=(0,(3,2)),lw=.9,zorder=0)
def save(fig,n): fig.savefig(OUT/f'Figure_{n}.pdf'); plt.close(fig)
def box(ax,x,y,w,h,head,lines,edge=BLUE,fill='white'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,transform=ax.transAxes,boxstyle='round,pad=.012,rounding_size=.015',fc=fill,ec=edge,lw=1.15))
    ax.text(x+.035*w,y+h-.20*h,head,transform=ax.transAxes,weight='bold',color=edge,va='center',fontsize=8.4)
    wrapped=[]
    for line in lines: wrapped.extend(textwrap.wrap(line,width=max(22,int(48*w/.46))))
    ax.text(x+.035*w,y+h-.40*h,'\n'.join(wrapped),transform=ax.transAxes,color=DARK,va='top',fontsize=6.25,linespacing=1.18)

def fig1():
    fig,ax=plt.subplots(figsize=(8.2,4.65)); ax.axis('off')
    pale_blue='#EEF5FA'; pale_green='#F1F7ED'; pale_peach='#FBF3EC'; pale_lav='#F4F1F7'
    line='#C5CDD4'; step_blue='#315F91'

    def step_header(x,y,w,num,title_text):
        ax.text(x,y,f'Step {num}',transform=ax.transAxes,fontsize=5.8,weight='normal',color=GREY,va='top')
        ax.text(x+.047,y,title_text,transform=ax.transAxes,fontsize=7.2,weight='bold',color=DARK,va='top')
        ax.plot([x,x+w],[y-.028,y-.028],transform=ax.transAxes,color=line,lw=.75)

    def molecule(x,y,kind=0,color=BLUE,s=.025):
        """Small line-only chemical glyphs; no decorative background fill."""
        if kind % 4 == 0:  # benzene with substituent
            pts=[(x+s*np.cos(np.pi/3*k),y+s*np.sin(np.pi/3*k)) for k in range(6)]
            for p,q in zip(pts,pts[1:]+pts[:1]): ax.plot([p[0],q[0]],[p[1],q[1]],transform=ax.transAxes,color=color,lw=1.0)
            ax.plot([x+s,x+1.65*s],[y,y+.18*s],transform=ax.transAxes,color=color,lw=1.0)
        elif kind % 4 == 1:  # zig-zag chain with branch
            pts=[(x-1.3*s,y),(x-.65*s,y+.55*s),(x,y),(x+.65*s,y+.55*s),(x+1.3*s,y)]
            ax.plot([p[0] for p in pts],[p[1] for p in pts],transform=ax.transAxes,color=color,lw=1.0)
            ax.plot([x,x],[y,y-.70*s],transform=ax.transAxes,color=color,lw=1.0)
        elif kind % 4 == 2:  # fused rings
            for dx in [-.58*s,.58*s]:
                pts=[(x+dx+s*.72*np.cos(np.pi/3*k),y+s*.72*np.sin(np.pi/3*k)) for k in range(6)]
                ax.plot([p[0] for p in pts+[pts[0]]],[p[1] for p in pts+[pts[0]]],transform=ax.transAxes,color=color,lw=.9)
        else:  # five-membered heterocycle-like glyph
            pts=[(x+s*np.cos(np.pi/2+2*np.pi*k/5),y+s*np.sin(np.pi/2+2*np.pi*k/5)) for k in range(5)]
            ax.plot([p[0] for p in pts+[pts[0]]],[p[1] for p in pts+[pts[0]]],transform=ax.transAxes,color=color,lw=1.0)
            ax.text(x,y+.15*s,'N',transform=ax.transAxes,ha='center',va='center',fontsize=4.6,color=color)

    # Light separators only; no filled panel backgrounds.
    for x in [.333,.666]: ax.plot([x,x],[.06,.94],transform=ax.transAxes,color='#D8DDE1',lw=.7)
    ax.plot([.025,.975],[.50,.50],transform=ax.transAxes,color='#D8DDE1',lw=.7)

    # Step 1 - resources.
    step_header(.035,.935,.275,1,'Data resources')
    resources=[('DILImap','158'),('Open TG-GATEs','131'),('DrugMatrix','128')]
    for i,(name,n) in enumerate(resources):
        y=.835-i*.105
        ax.add_patch(Rectangle((.055,y-.027),.063,.043,transform=ax.transAxes,fc='white',ec=GREY,lw=.65))
        ax.add_patch(mpl.patches.Ellipse((.0865,y+.016),.063,.020,transform=ax.transAxes,fc='white',ec=GREY,lw=.65))
        ax.add_patch(mpl.patches.Arc((.0865,y-.027),.063,.020,theta1=180,theta2=360,transform=ax.transAxes,ec=GREY,lw=.65))
        ax.text(.135,y+.004,name,transform=ax.transAxes,va='center',fontsize=6.7,weight='bold',color=DARK)
        ax.text(.318,y+.004,f'n={n}',transform=ax.transAxes,ha='right',va='center',fontsize=5.8,color=GREY)
    ax.text(.175,.565,'Repeated experimental rows',transform=ax.transAxes,ha='center',fontsize=6.2,color=GREY)

    # Step 2 - representations.
    step_header(.355,.935,.275,2,'Chemical representations')
    molecule(.405,.815,0,NAVY,.026); molecule(.485,.815,1,ORANGE,.026); molecule(.565,.815,2,TEAL,.026)
    ax.text(.485,.760,'Morgan fingerprints',transform=ax.transAxes,ha='center',fontsize=6.7,weight='bold')
    for j,x in enumerate(np.linspace(.390,.585,13)):
        ax.add_patch(Rectangle((x,.700),.010,.030,transform=ax.transAxes,fc=BLUE if j in [0,2,5,6,9,12] else pale_blue,ec=BLUE,lw=.25))
    ax.text(.485,.640,'Identity control',transform=ax.transAxes,ha='center',fontsize=6.7,weight='bold')
    for j,x in enumerate(np.linspace(.425,.545,7)):
        ax.add_patch(Rectangle((x,.590),.012,.026,transform=ax.transAxes,fc=CYAN if j==3 else 'white',ec=BLUE,lw=.35))

    # Step 3 - compound-level permutation.
    step_header(.690,.935,.275,3,'Entity-label permutation')
    ys=[.835,.755,.675,.595]
    for i,y in enumerate(ys):
        molecule(.720,y,i,[BLUE,ORANGE,TEAL,PURPLE][i],.018)
        ax.text(.775,y,str([1,0,1,0][i]),transform=ax.transAxes,ha='center',va='center',fontsize=6.8,weight='bold')
        ax.add_patch(FancyArrowPatch((.800,y),(.855,y),transform=ax.transAxes,arrowstyle='-|>',mutation_scale=7,color=GREY,lw=.7))
        ax.text(.895,y,str([0,1,1,0][i]),transform=ax.transAxes,ha='center',va='center',fontsize=6.8,weight='bold',color=NAVY)

    # Step 4 - random-row split with chemically distinct glyphs.
    step_header(.035,.465,.275,4,'Random-row split')
    ax.text(.175,.375,'Training',transform=ax.transAxes,ha='center',fontsize=6.3,weight='bold',color=BLUE)
    ax.text(.275,.375,'Test',transform=ax.transAxes,ha='center',fontsize=6.3,weight='bold',color=ORANGE)
    for i,y in enumerate([.335,.260,.185,.110]):
        molecule(.075,y,i,[BLUE,TEAL,PURPLE,ORANGE][i],.017)
        # same compound contributes rows to both partitions
        ax.plot([.105,.148],[y,y],transform=ax.transAxes,color=line,lw=.65)
        ax.add_patch(Circle((.175,y),.008,transform=ax.transAxes,fc=BLUE,ec='white',lw=.3))
        ax.add_patch(Circle((.210,y),.008,transform=ax.transAxes,fc=BLUE,ec='white',lw=.3))
        ax.add_patch(Circle((.275,y),.008,transform=ax.transAxes,fc=ORANGE,ec='white',lw=.3))

    # Step 5 - compound-grouped split.
    step_header(.355,.465,.275,5,'Compound-grouped split')
    ax.text(.425,.375,'Training compounds',transform=ax.transAxes,ha='center',fontsize=6.2,weight='bold',color=BLUE)
    ax.text(.570,.375,'Test compounds',transform=ax.transAxes,ha='center',fontsize=6.2,weight='bold',color=ORANGE)
    train_pos=[(.395,.330),(.455,.315),(.415,.235),(.475,.175)]
    test_pos=[(.555,.330),(.590,.250),(.545,.165)]
    for i,(x,y) in enumerate(train_pos): molecule(x,y,i,BLUE,.017)
    for i,(x,y) in enumerate(test_pos): molecule(x,y,i+1,ORANGE,.017)
    ax.plot([.515,.515],[.125,.365],transform=ax.transAxes,color=line,lw=.75,ls='--')

    # Step 6 - restrained, low-fill outputs.
    step_header(.690,.465,.275,6,'Audit result')
    # A compact conceptual AUROC axis makes the diagnostic gap explicit.
    x0,x1=.735,.925; y_axis=.205
    ax.plot([x0,x1],[y_axis,y_axis],transform=ax.transAxes,color='#9DAAB4',lw=.75)
    for x,t in [(x0,'0.5'),(x1,'1.0')]:
        ax.plot([x,x],[y_axis-.010,y_axis+.010],transform=ax.transAxes,color='#9DAAB4',lw=.65)
        ax.text(x,y_axis-.032,t,transform=ax.transAxes,ha='center',fontsize=5.0,color=GREY)
    ax.text(.830,.145,'AUROC',transform=ax.transAxes,ha='center',fontsize=5.2,color=GREY)
    x_group=.747; x_random=.895
    ax.scatter([x_random],[.325],s=30,color=RED,transform=ax.transAxes,zorder=3)
    ax.scatter([x_group],[.275],s=30,color=TEAL,transform=ax.transAxes,zorder=3)
    ax.plot([x_random,x_random],[y_axis,.325],transform=ax.transAxes,color=RED,lw=.65,alpha=.7)
    ax.plot([x_group,x_group],[y_axis,.275],transform=ax.transAxes,color=TEAL,lw=.65,alpha=.7)
    ax.text(x_random,.348,'Random row',transform=ax.transAxes,ha='center',fontsize=5.2,color=RED)
    ax.text(x_group,.298,'Grouped',transform=ax.transAxes,ha='center',fontsize=5.2,color=TEAL)
    ax.annotate('',xy=(x_random,.385),xytext=(x_group,.385),xycoords=ax.transAxes,arrowprops=dict(arrowstyle='<->',color=ORANGE,lw=.85))
    ax.text((x_random+x_group)/2,.400,'diagnostic gap',transform=ax.transAxes,ha='center',fontsize=5.3,color=NAVY,weight='bold')
    ax.add_patch(FancyArrowPatch((.830,.125),(.830,.103),transform=ax.transAxes,arrowstyle='-|>',mutation_scale=7,color=GREY,lw=.65))
    ax.add_patch(Rectangle((.795,.055),.070,.040,transform=ax.transAxes,facecolor='none',
        edgecolor='#7A8C9D',linewidth=.65,joinstyle='miter'))
    ax.text(.830,.075,'audit report',transform=ax.transAxes,ha='center',va='center',fontsize=5.1,color='#4F6172')
    save(fig,'1_compound_level_permutation_audit')

def fig2():
    dili=pd.read_csv(ROOT/'phase4_robustness/compound_identity_permutation_metrics.csv')
    tg=pd.read_csv(ROOT/'phase10_second_dataset_tggates/tggates_repeated_measure_audit_metrics.csv')
    dm_summary=pd.read_csv(ROOT/'phase11_drugmatrix_audit/drugmatrix_within_resource_audit_summary.csv')
    dm_diag=pd.read_csv(ROOT/'phase11_drugmatrix_audit/drugmatrix_within_resource_leakage_diagnostics.csv')
    dm_metrics=pd.concat([pd.read_csv(ROOT/'phase11_drugmatrix_audit'/f'drugmatrix_{e}_audit_metrics.csv') for e in ['hypertrophy','lipid_accumulation','necrosis']],ignore_index=True)
    fig,axs=plt.subplots(2,3,figsize=(11.4,6.5),gridspec_kw={
        'hspace':.46,'wspace':.48,'width_ratios':[1.00,1.14,1.24]})
    ax=axs[0,0]; ax.axis('off'); panel(ax,'A')
    for i,dose in enumerate(['Low','Middle','Mid-high','High']):
        y=.82-i*.17
        ax.add_patch(FancyBboxPatch((.025,y-.050),.325,.100,transform=ax.transAxes,
            boxstyle='round,pad=.008,rounding_size=.010',fc='white',ec=BLUE,lw=.9))
        ax.text(.1875,y,f'Compound A\n{dose}',transform=ax.transAxes,ha='center',va='center',fontsize=6.4,linespacing=1.05)
        dest=.62 if i<3 else .20
        ax.add_patch(FancyArrowPatch((.355,y),(.675,dest),transform=ax.transAxes,
            arrowstyle='-|>',mutation_scale=8,color=GREY if i<3 else RED,lw=.9))
    for yy,label,c in [(.62,'Train',TEAL),(.20,'Test',RED)]:
        ax.add_patch(FancyBboxPatch((.695,yy-.050),.230,.100,transform=ax.transAxes,
            boxstyle='round,pad=.008,rounding_size=.010',fc='white',ec=c,lw=.9))
        ax.text(.810,yy,label,transform=ax.transAxes,ha='center',va='center',fontsize=7.0,weight='bold',color=c)
    ax.text(.81,.075,'Same identity in both partitions',transform=ax.transAxes,
            ha='center',va='center',fontsize=5.9,color=GREY)

    def split_box(ax, values_random, values_grouped, label, heading):
        panel(ax,label)
        bp=ax.boxplot([values_random,values_grouped],positions=[0,1],widths=.56,patch_artist=True,showfliers=False,medianprops={'color':'white','lw':1.3})
        for b,c in zip(bp['boxes'],[RED,TEAL]): b.set_facecolor(c); b.set_edgecolor(c)
        for x,z,c in [(0,np.asarray(values_random),RED),(1,np.asarray(values_grouped),TEAL)]:
            jitter=np.linspace(-.10,.10,len(z)); ax.scatter(np.full(len(z),x)+jitter,z,s=8,color=c,alpha=.45,zorder=3)
        chance(ax); ax.set_ylim(.30,1.025); ax.set_ylabel('AUROC'); ax.set_xticks([0,1],['Random\nrow','Compound\ngrouped']); ax.grid(axis='y',color=LIGHT)

    q=dili[(dili.analysis=='compound_label_permutation')&(dili.representation=='structure')]
    split_box(axs[0,1],q[q.split=='random_dose_row'].auroc,q[q.split=='compound_grouped'].auroc,'B','DILImap: permuted-label structure')

    q=tg[(tg.analysis=='compound_label_permutation')&(tg.representation=='structure')]
    split_box(axs[0,2],q[q.split=='random_condition_row'].auroc,q[q.split=='compound_grouped'].auroc,'C','Open TG-GATEs: permuted-label structure')

    q=dm_metrics[(dm_metrics.label_status=='entity_permuted')&(dm_metrics.representation=='structure')]
    split_box(axs[1,0],q[q.split=='random_row'].auroc,q[q.split=='entity_grouped'].auroc,'D','DrugMatrix: permuted-label structure')

    ax=axs[1,1]; panel(ax,'E')
    endpoint_labels=['DILI','Hypertrophy','Any liver finding','Hypertrophy','Lipid accumulation','Necrosis']
    gap_records=[]
    for rep,rep_label,marker in [('structure','Structure','D'),('compound_identity','Identity control','o')]:
        q=dili[(dili.analysis=='compound_label_permutation')&(dili.representation==rep)]
        z=q.pivot(index='permutation',columns='split',values='auroc'); g=z.random_dose_row-z.compound_grouped
        gap_records.append((0,rep_label,marker,g.mean(),g.quantile(.025),g.quantile(.975),BLUE))
    for yi,(endpoint,_) in enumerate([('hypertrophy',''),('any_nonspontaneous_29d_liver_finding','')],1):
        z=tg[(tg.endpoint==endpoint)&(tg.analysis=='compound_label_permutation')&(tg.representation=='identity')].pivot(index='repeat',columns='split',values='auroc'); g=z.random_condition_row-z.compound_grouped
        gap_records.append((yi,'Identity control','o',g.mean(),g.quantile(.025),g.quantile(.975),TEAL))
    for yi,(endpoint,_) in enumerate([('hypertrophy',''),('lipid_accumulation',''),('necrosis','')],3):
        for rep,rep_label,marker in [('structure','Structure','D'),('identity','Identity control','o')]:
            z=dm_diag[(dm_diag.endpoint==endpoint)&(dm_diag.representation==rep)].iloc[0]
            gap_records.append((yi,rep_label,marker,z.auroc_gap_mean,z.auroc_gap_q025,z.auroc_gap_q975,PURPLE))
    for yi,rep_label,marker,mean,ll,hh,c in gap_records:
        off=-.10 if rep_label=='Structure' else .10
        ax.errorbar(mean,yi+off,xerr=[[mean-ll],[hh-mean]],fmt=marker,color=c,mfc='white' if marker=='D' else c,capsize=2,lw=1.0,ms=4.0)
    ax.axvline(0,color=GREY,ls='--',lw=.8); ax.set_yticks(range(6),endpoint_labels); ax.invert_yaxis(); ax.set_xlabel('Random-row minus grouped AUROC'); ax.set_xlim(-.03,.62); ax.grid(axis='x',color=LIGHT)
    ax.tick_params(axis='y',labelsize=6.3,pad=3)
    for ysep in [.5,2.5]: ax.axhline(ysep,color='#E7ECF1',lw=.7,zorder=0)
    for xlab,ylab,txt,clab in [(.075,0,'DILImap',BLUE),(.075,1.5,'TG-GATEs',TEAL),(.075,4,'DrugMatrix',PURPLE)]:
        ax.text(xlab,ylab,txt,ha='left',va='center',fontsize=6.1,weight='bold',color=clab)
    ax.legend([mpl.lines.Line2D([],[],marker='D',ls='',color=DARK,mfc='white'),mpl.lines.Line2D([],[],marker='o',ls='',color=DARK)],
              ['Structure','Identity control'],frameon=False,loc='lower center',bbox_to_anchor=(.56,1.01),
              ncol=2,columnspacing=.8,handletextpad=.4,fontsize=5.8)

    ax=axs[1,2]; panel(ax,'F')
    identity=[]
    q=dili[(dili.analysis=='compound_label_permutation')&(dili.representation=='compound_identity')].pivot(index='permutation',columns='split',values='auroc')
    identity.append(('DILImap',q.random_dose_row.mean(),q.compound_grouped.mean(),BLUE))
    for endpoint,label in [('hypertrophy','TG hypertrophy'),('any_nonspontaneous_29d_liver_finding','TG any finding')]:
        q=tg[(tg.endpoint==endpoint)&(tg.analysis=='compound_label_permutation')&(tg.representation=='identity')].pivot(index='repeat',columns='split',values='auroc')
        identity.append((label,q.random_condition_row.mean(),q.compound_grouped.mean(),TEAL))
    for endpoint,label in [('hypertrophy','DM hypertrophy'),('lipid_accumulation','DM lipid'),('necrosis','DM necrosis')]:
        q=dm_diag[(dm_diag.endpoint==endpoint)&(dm_diag.representation=='identity')].iloc[0]
        identity.append((label,q.random_row_auroc_mean,q.entity_grouped_auroc_mean,PURPLE))
    yy=np.arange(len(identity)); random=[r[1] for r in identity]; grouped=[r[2] for r in identity]
    ax.scatter(random,yy-.09,c=[r[3] for r in identity],marker='o',s=28,label='Random row')
    ax.scatter(grouped,yy+.09,facecolors='white',edgecolors=[r[3] for r in identity],marker='D',s=24,label='Compound grouped')
    for i,(a,b) in enumerate(zip(random,grouped)): ax.plot([a,b],[i-.09,i+.09],color='#C5CDD5',lw=.8,zorder=0)
    ax.axvline(.5,color='#9AA4AE',ls=(0,(3,2)),lw=.9); ax.set_yticks(yy,[r[0] for r in identity]); ax.invert_yaxis(); ax.set_xlim(.40,1.03); ax.set_xlabel('Mean permuted-label AUROC'); ax.grid(axis='x',color=LIGHT)
    ax.tick_params(axis='y',labelsize=6.5,pad=3)
    ax.legend(frameon=False,fontsize=6.1,loc='lower center',bbox_to_anchor=(.5,1.01),
              ncol=2,columnspacing=1.0,handletextpad=.45)
    save(fig,'2_cross_resource_identity_leakage')

def fig3():
    seed=pd.read_csv(ROOT/'phase12_protocol_validation/synthetic_multiseed_stability.csv')
    scale=pd.read_csv(ROOT/'phase12_protocol_validation/software_scale_benchmark.csv')
    report=json.loads((ROOT/'phase12_protocol_validation/schema_validated_example_report.json').read_text(encoding='utf-8'))
    fig,axs=plt.subplots(2,2,figsize=(8.2,6.8),gridspec_kw={'hspace':.46,'wspace':.38})
    for ax,metric,lab,ylab in [(axs[0,0],'random_row_auroc','A','Random-row AUROC'),(axs[0,1],'paired_gap','B','Random-row minus grouped AUROC')]:
        panel(ax,lab)
        for rep,c,m in [('identity',RED,'o'),('structure',BLUE,'D')]:
            q=seed[seed.representation==rep].sort_values('seed'); x=np.arange(len(q)); mean=q[metric+'_mean']; lo=q[metric+'_q025']; hi=q[metric+'_q975']
            lower=np.maximum(0,np.asarray(mean-lo,dtype=float)); upper=np.maximum(0,np.asarray(hi-mean,dtype=float))
            ax.errorbar(x,mean,yerr=[lower,upper],fmt=m,color=c,mfc='white' if m=='D' else c,capsize=2,lw=.9,ms=4,label=rep.capitalize())
        ax.axhline(.5 if metric.startswith('random') else 0,color=GREY,ls='--',lw=.8); ax.set_xticks(range(10),[str(i+1) for i in range(10)]); ax.set_xlabel('Synthetic-data seed'); ax.set_ylabel(ylab); ax.grid(axis='y',color=LIGHT)
        ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.50,1.01),ncol=2,
                  columnspacing=.9,handletextpad=.4,fontsize=6.2)
    ax=axs[1,0]; panel(ax,'C')
    x=np.arange(len(scale)); ax.bar(x,scale.elapsed_seconds,color=[TEAL,PURPLE],width=.58); ax.set_yscale('log'); ax.set_xticks(x,['Full audit\n1,000 compounds','Input validation\n10,000 compounds']); ax.set_ylabel('Elapsed time (s; log scale)'); ax.grid(axis='y',color=LIGHT)
    for i,r in enumerate(scale.itertuples()):
        label=f'{r.elapsed_seconds:.1f}s' if r.elapsed_seconds >= 0.1 else f'{r.elapsed_seconds:.2f}s'
        ax.text(i,r.elapsed_seconds*1.12,label,ha='center',fontsize=6.5,weight='bold')
    ax=axs[1,1]; ax.axis('off'); panel(ax,'D')
    overlap=pd.DataFrame(report['split_overlap_diagnostics']).groupby('split').agg(compound_overlap=('test_compound_overlap_fraction','mean'),row_overlap=('test_rows_from_seen_compounds_fraction','mean')).reset_index()
    overlap['label']=overlap.split.map({'random_row':'Random row','entity_grouped':'Compound grouped'})
    overlap=overlap.set_index('split').reindex(['random_row','entity_grouped']).reset_index()
    headers=['Partition','Compounds','Rows']
    xpos=[.05,.62,.88]
    for xx,h in zip(xpos,headers): ax.text(xx,.86,h,transform=ax.transAxes,ha='left' if h=='Partition' else 'center',fontsize=6.0,color=GREY,weight='bold')
    ax.text(.75,.80,'test overlap (%)',transform=ax.transAxes,ha='center',fontsize=5.5,color=GREY)
    for i,r in enumerate(overlap.itertuples()):
        y=.66-i*.25; c=RED if r.split=='random_row' else TEAL
        ax.add_patch(FancyBboxPatch((.03,y-.09),.94,.17,transform=ax.transAxes,boxstyle='round,pad=.008',fc='#FFF7F5' if c==RED else '#F2FAF8',ec='none'))
        ax.add_patch(Circle((.075,y),.018,transform=ax.transAxes,fc=c,ec='none'))
        ax.text(.11,y,r.label,transform=ax.transAxes,va='center',color=NAVY,weight='bold',fontsize=6.8)
        ax.text(.62,y,f'{r.compound_overlap*100:.0f}%',transform=ax.transAxes,ha='center',va='center',color=c,weight='bold',fontsize=9)
        ax.text(.88,y,f'{r.row_overlap*100:.0f}%',transform=ax.transAxes,ha='center',va='center',color=c,weight='bold',fontsize=9)
    ax.add_patch(FancyBboxPatch((.03,.08),.58,.13,transform=ax.transAxes,boxstyle='round,pad=.008',fc='#F4F1FA',ec=PURPLE,lw=.8))
    ax.text(.06,.145,'JSON schema  v0.3.1',transform=ax.transAxes,va='center',color=PURPLE,weight='bold',fontsize=6.8)
    ax.add_patch(FancyBboxPatch((.65,.08),.32,.13,transform=ax.transAxes,boxstyle='round,pad=.008',fc='#F2FAF8',ec=TEAL,lw=.8))
    ax.text(.81,.145,'VALID',transform=ax.transAxes,ha='center',va='center',color=TEAL,weight='bold',fontsize=7.5)
    save(fig,'3_software_validation')

def fig4():
    pred=pd.read_csv(ROOT/'phase4_robustness/dilimap_nested_external_predictions.csv')
    boot=pd.read_csv(ROOT/'phase6_human_primary/primary_external_bootstrap.csv')
    fam=pd.read_csv(ROOT/'phase5_final_robustness/model_family_metrics.csv'); fam=fam[fam.benchmark=='DILImap']
    refit=pd.read_csv(ROOT/'phase9_reviewer_diagnostics/training_refit_bootstrap_summary.csv')
    fig,axs=plt.subplots(2,2,figsize=(8.2,6.9),gridspec_kw={'hspace':.52,'wspace':.42})
    ax=axs[0,0]; panel(ax,'A')
    for rep,c in [('pathway',ORANGE),('structure',BLUE)]:
        q=pred[pred.representation==rep]; fpr,tpr,_=roc_curve(q.y,q.p); ax.plot(fpr,tpr,color=c,lw=2,label=f'{rep.capitalize()} (AUROC {roc_auc_score(q.y,q.p):.3f})')
    ax.plot([0,1],[0,1],color=GREY,ls='--'); ax.set_xlabel('False-positive rate'); ax.set_ylabel('True-positive rate'); ax.grid(color=LIGHT)
    ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.50,1.01),ncol=2,
              columnspacing=.9,handlelength=1.8,fontsize=5.9)
    ax=axs[0,1]; panel(ax,'B')
    metrics=['auroc','average_precision','accuracy']; x=np.arange(3)
    for rep,c,off in [('pathway',ORANGE,-.10),('structure',BLUE,.10)]:
        q=boot[boot.representation==rep].iloc[0]; vals=[q[m] for m in metrics]; lo=[q[m+'_lo'] for m in metrics]; hi=[q[m+'_hi'] for m in metrics]
        ax.errorbar(x+off,vals,yerr=[np.array(vals)-lo,np.array(hi)-vals],fmt='o',color=c,capsize=3,label=rep.capitalize())
    r=refit[refit.metric=='auroc'].iloc[0]
    ax.errorbar([-.23],[r['median']],yerr=[[r['median']-r.q025],[r.q975-r['median']]],fmt='D',ms=4,color=GREY,capsize=3,label='Structure training-refit bootstrap')
    ax.set_xticks(x,['AUROC','Average\nprecision','Accuracy']); ax.set_ylim(.25,1.02); ax.set_ylabel('Estimate (95% bootstrap CI)'); ax.grid(axis='y',color=LIGHT)
    handles,labels=ax.get_legend_handles_labels(); labels=['Pathway','Structure','Structure refit']; ax.legend(
        handles,labels,frameon=False,fontsize=5.9,loc='lower center',bbox_to_anchor=(.50,1.01),ncol=3,
        columnspacing=.8,handletextpad=.35)
    ax=axs[1,0]; panel(ax,'C')
    models=['logistic','random_forest','extra_trees']
    for rep,c,off in [('expression',ORANGE,-.08),('structure',BLUE,.08)]:
        for ev,mk in [('compound_cv','o'),('strict_external','D')]:
            vals=[]; errs=[]
            for model in models:
                q=fam[(fam.representation==rep)&(fam.model==model)&(fam.evaluation==ev)].auroc; vals.append(q.mean()); errs.append(q.std(ddof=1) if len(q)>1 else 0)
            display='Pathway' if rep=='expression' else 'Structure'; eval_display='compound CV' if ev=='compound_cv' else 'held-out validation'; ax.errorbar(np.arange(3)+off,vals,yerr=errs,fmt=mk+'-',color=c,capsize=2,alpha=.9,label=(display+' '+eval_display))
    chance(ax); ax.set_xticks(range(3),['Logistic','RF','ExtraTrees']); ax.set_ylim(.35,.9); ax.set_ylabel('AUROC'); ax.grid(axis='y',color=LIGHT)
    color_handles=[mpl.lines.Line2D([],[],color=ORANGE,marker='o',ls='-'),mpl.lines.Line2D([],[],color=BLUE,marker='o',ls='-')]
    marker_handles=[mpl.lines.Line2D([],[],color=GREY,marker='o',ls=''),mpl.lines.Line2D([],[],color=GREY,marker='D',ls='')]
    leg1=ax.legend(color_handles,['Pathway','Structure'],frameon=False,fontsize=5.8,loc='lower left',
                   bbox_to_anchor=(0,1.01),ncol=2,columnspacing=.7,handlelength=1.5)
    ax.add_artist(leg1)
    ax.legend(marker_handles,['Compound CV','Held-out'],frameon=False,fontsize=5.8,loc='lower right',
              bbox_to_anchor=(1,1.01),ncol=2,columnspacing=.7,handletextpad=.35)
    ax=axs[1,1]; panel(ax,'D')
    q=pred[pred.representation=='structure'].sort_values('p').reset_index(drop=True); cols=np.where(q.y==1,RED,BLUE); ax.scatter(range(len(q)),q.p,c=cols,s=22,edgecolor='white',lw=.4); ax.axhline(.5,color=GREY,ls='--'); ax.set_ylim(0,1); ax.set_xlabel('Held-out compounds ordered by predicted probability'); ax.set_ylabel('Predicted DILI probability')
    ax.legend([mpl.lines.Line2D([],[],marker='o',ls='',color=RED),mpl.lines.Line2D([],[],marker='o',ls='',color=BLUE)],['DILI','No DILI'],frameon=False)
    save(fig,'4_primary_external_validation')

def fig5():
    pred=pd.read_csv(ROOT/'phase4_robustness/dilimap_nested_external_predictions.csv')
    curve=pd.read_csv(ROOT/'phase6_human_primary/primary_structure_calibration_curve.csv')
    cal=pd.read_csv(ROOT/'phase4_robustness/external_calibration_metrics.csv'); cal=cal[cal.benchmark=='DILImap strict external']
    conf=pd.read_csv(ROOT/'phase3_baseline_generalization/dilimap_conformal_repeats.csv')
    fig,axs=plt.subplots(2,2,figsize=(8.2,6.9),gridspec_kw={'hspace':.52,'wspace':.38})
    ax=axs[0,0]; panel(ax,'A')
    ax.plot([0,1],[0,1],color=GREY,ls='--'); ax.plot(curve.mean_predicted_probability,curve.observed_fraction,marker='o',color=BLUE,lw=1.8)
    ax.text(.04,.94,'Five quantile bins; n = 7-8 per bin',transform=ax.transAxes,va='top',fontsize=6.5,color=GREY)
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_xlabel('Mean predicted probability'); ax.set_ylabel('Observed DILI fraction'); ax.grid(color=LIGHT)
    ax=axs[0,1]; panel(ax,'B')
    metrics=['adaptive_ece','brier']; labels=['Adaptive ECE','Brier score']; x=np.arange(2)
    for rep,c,off in [('pathway',ORANGE,-.1),('structure',BLUE,.1)]:
        q=cal[cal.representation==rep].iloc[0]; vals=[q[m] for m in metrics]; lo=[q[m+'_lo'] for m in metrics]; hi=[q[m+'_hi'] for m in metrics]
        ax.errorbar(x+off,vals,yerr=[np.array(vals)-lo,np.array(hi)-vals],fmt='o',color=c,capsize=3,label=rep.capitalize())
    baseline=pd.read_csv(ROOT/'phase7_reporting_diagnostics/heldout_stratified_bootstrap_summary.csv'); b=baseline[baseline.representation=='structure'].iloc[0]
    ax.scatter(1,b.baseline_brier_train_prevalence,marker='^',s=42,color=GREY,label='Training-prevalence baseline',zorder=4)
    ax.set_xticks(x,labels); ax.set_ylim(0,.60); ax.set_ylabel('Estimate (95% bootstrap CI)'); ax.grid(axis='y',color=LIGHT); ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=3,fontsize=5.8)
    held=conf[conf.cohort=='external_validation'].groupby(['representation','nominal_coverage'],as_index=False).agg(
        coverage=('coverage','mean'),coverage_lo=('coverage',lambda s:s.quantile(.025)),coverage_hi=('coverage',lambda s:s.quantile(.975)),
        mean_set_size=('mean_set_size','mean'),set_lo=('mean_set_size',lambda s:s.quantile(.025)),set_hi=('mean_set_size',lambda s:s.quantile(.975)),
        singleton_rate=('singleton_rate','mean'),single_lo=('singleton_rate',lambda s:s.quantile(.025)),single_hi=('singleton_rate',lambda s:s.quantile(.975)))
    ax=axs[1,0]; panel(ax,'C')
    for rep,c,m in [('pathway',ORANGE,'o'),('structure',BLUE,'s')]:
        q=held[held.representation==rep].sort_values('nominal_coverage')
        ax.plot(q.mean_set_size,q.coverage,marker=m,color=c,lw=1.8,label=rep.capitalize())
        ax.fill_between(q.mean_set_size,q.coverage_lo,q.coverage_hi,color=c,alpha=.12,lw=0)
        for r in q.itertuples(): ax.annotate(f'{int(round(r.nominal_coverage*100))}%',(r.mean_set_size,r.coverage),xytext=(3,3),textcoords='offset points',fontsize=6,color=c)
    ax.set_xlabel('Mean prediction-set size (maximum 2)'); ax.set_ylabel('Empirical held-out coverage'); ax.set_xlim(1.15,1.98); ax.set_ylim(.68,1.01); ax.grid(color=LIGHT); ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,fontsize=6.0)
    ax=axs[1,1]; panel(ax,'D')
    for rep,c,m in [('pathway',ORANGE,'o'),('structure',BLUE,'s')]:
        q=held[held.representation==rep].sort_values('nominal_coverage')
        ax.plot(q.nominal_coverage*100,q.singleton_rate*100,marker=m,color=c,lw=1.8,label=rep.capitalize())
        ax.fill_between(q.nominal_coverage*100,q.single_lo*100,q.single_hi*100,color=c,alpha=.12,lw=0)
    ax.set_xlabel('Nominal coverage (%)'); ax.set_ylabel('Singleton prediction sets (%)'); ax.set_xticks([70,80,90,95]); ax.set_ylim(0,85); ax.grid(color=LIGHT); ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,fontsize=6.0)
    save(fig,'5_probability_reliability')

def fig6():
    app=pd.read_csv(ROOT/'phase5_final_robustness/dilimap_external_predictions_with_applicability.csv'); app=app[app.representation=='structure']
    ci=pd.read_csv(ROOT/'phase6_human_primary/applicability_bootstrap_intervals.csv'); ci=ci[ci.representation=='structure']
    fig,axs=plt.subplots(1,2,figsize=(8.2,3.5),gridspec_kw={'wspace':.38})
    ax=axs[0]; panel(ax,'A')
    ax.scatter(app.max_tanimoto,app.confidence,c=np.where(app.correct==1,TEAL,RED),s=34,alpha=.85,edgecolor='white',lw=.4); ax.set_xlabel('Maximum training-set Tanimoto similarity'); ax.set_ylabel('Probability margin |2p - 1|'); ax.grid(color=LIGHT)
    rho=app[['max_tanimoto','confidence']].corr(method='spearman').iloc[0,1]; ax.text(.04,.92,f'Spearman rho = {rho:.2f}',transform=ax.transAxes,color=NAVY,weight='bold')
    ax.legend([mpl.lines.Line2D([],[],marker='o',ls='',color=TEAL),mpl.lines.Line2D([],[],marker='o',ls='',color=RED)],['Correct','Incorrect'],frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2)
    ax=axs[1]; panel(ax,'B')
    q=ci[ci.analysis=='selective_prediction'].sort_values('subset'); x=q.subset.astype(float)*100
    ax.errorbar(x,q.accuracy,yerr=[q.accuracy-q.accuracy_lo,q.accuracy_hi-q.accuracy],marker='o',color=BLUE,capsize=3,lw=1.7); ax.axhline(.5,color=GREY,ls='--'); ax.set_xlabel('Held-out compounds retained (%)'); ax.set_ylabel('Accuracy (95% bootstrap CI)'); ax.set_ylim(.30,1.03); ax.grid(color=LIGHT)
    for xx,n in zip(x,q.n): ax.text(xx,.32,f'n={int(n)}',ha='center',fontsize=6.5,color=GREY)
    fig.subplots_adjust(left=.10,right=.98,bottom=.20,top=.84)
    fig.savefig(SUPP/'Supplementary_Figure_S14_applicability_interpretation.pdf'); plt.close(fig)

if __name__=='__main__':
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6(); print(OUT)

"""Figures for the ISYE 7406 fraud-detection presentation (static PNG, light theme).

Run from the repo root:  python presentation/make_figures.py
Needs: fraudTrain.csv, fraudTest.csv (git lfs pull), structural_model/pipeline.py,
final/probability_exports/oof_abl_G2_offprox_train.csv.gz. ~5 min. Writes presentation/figures/*.png
"""
import sys, os, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
REPO=os.path.abspath(sys.argv[1] if len(sys.argv)>1 else '.')
sys.path.insert(0,os.path.join(REPO,'structural_model')); import pipeline as P
OUT=os.path.join(REPO,'presentation','figures')+os.sep; os.makedirs(OUT,exist_ok=True)
BLUE,ORANGE,AQUA,TXT,TXT2,GRID='#257de0','#f47230','#00b894','#191919','#666666','#e6e6e6'
SEQ=LinearSegmentedColormap.from_list('blue',['#ffffff','#cce3fd','#84b9f3','#338ced','#1b64be','#0e3d7e'])
plt.rcParams.update({'font.size':12,'axes.edgecolor':'#bbbbbb','axes.labelcolor':TXT2,'xtick.color':TXT2,'ytick.color':TXT2,
    'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':GRID,'grid.linewidth':0.8,'axes.axisbelow':True,
    'axes.titlesize':14,'axes.titleweight':'bold','axes.titlecolor':TXT,'figure.dpi':150,'savefig.bbox':'tight','legend.frameon':False})
ORDER="gas_transport grocery_net grocery_pos misc_net misc_pos shopping_net shopping_pos entertainment food_dining health_fitness home kids_pets personal_care travel".split()
COMMA=FuncFormatter(lambda v,_:f'{v:,.0f}')
def save(fig,name):
    for ax_ in fig.axes:
        if ax_.get_ylabel() and ('score' in ax_.get_ylabel() or 'utility' in ax_.get_ylabel()): ax_.yaxis.set_major_formatter(COMMA)
    fig.savefig(OUT+name,facecolor='white'); plt.close(fig); print('saved',name)

# data: raw CSVs + label-free features from the pipeline
a=P.load(os.path.join(REPO,'fraudTrain.csv'),os.path.join(REPO,'fraudTest.csv'))
a=P.category_density(a); a=P.person_counts(a)          # adds cd*, pid, off; sorted by person, time
a['dt']=pd.to_datetime(a.ts,unit='s'); a['hour']=a.dt.dt.hour
tr=a[a.src=='tr'].copy(); te=a[a.src=='te'].copy()
al=a.copy(); al['wk']=al.dt.dt.to_period('W').dt.start_time
t=tr
oofdf=pd.read_csv(os.path.join(REPO,'final','probability_exports','oof_abl_G2_offprox_train.csv.gz'),float_precision='round_trip')
OOF=t[['ID']].merge(oofdf,on='ID',how='left').oof_p.values
# F1: normal transactions sweep categories over time; fraud is spread out
nrm=al[al.is_fraud!=1]   # test is unlabeled but >97% normal
H=nrm.groupby(['category','wk']).size().unstack(fill_value=0).reindex(ORDER)
fr=tr[tr.is_fraud==1]; fr['wk']=fr.dt.dt.to_period('W').dt.start_time
HF=fr.groupby(['category','wk']).size().unstack(fill_value=0).reindex(ORDER).reindex(columns=H.columns,fill_value=0)
fig,ax=plt.subplots(2,1,figsize=(13,8.5),sharex=True,gridspec_kw={'hspace':0.25})
for a_,M,t_ in [(ax[0],H,'Normal transactions per week (train + unlabeled test)'),(ax[1],HF,'Fraud transactions per week (train labels)')]:
    im=a_.imshow(M.values,aspect='auto',cmap=SEQ,interpolation='nearest',vmin=0,vmax=np.quantile(M.values[M.values>0],.98))
    a_.set_yticks(range(14)); a_.set_yticklabels(ORDER,fontsize=10); a_.grid(False); a_.set_title(t_,loc='left')
    cb=fig.colorbar(im,ax=a_,pad=0.01); cb.set_label('transactions / week',color=TXT2); cb.outline.set_visible(False)
xt=[i for i,w in enumerate(H.columns) if w.day<=7 and w.month in (1,4,7,10)]
ax[1].set_xticks(xt); ax[1].set_xticklabels([H.columns[i].strftime('%Y-%m') for i in xt])
split=list(H.columns).index(min(w for w in H.columns if w>=pd.Timestamp('2025-06-30')))
for a_ in ax: a_.axvline(split-0.5,color=TXT,lw=1,ls='--')
ax[0].text(split+0.5,-0.9,'test period →',color=TXT,fontsize=11,va='bottom')
save(fig,'01_category_sweep.png')

# F2: AM vs PM share of normal transactions
n2=nrm.assign(pm=(nrm.dt.dt.hour>=12)); s=n2.groupby('wk').pm.mean()
fig,a_=plt.subplots(figsize=(12,3.8)); a_.plot(s.index,s.values*100,color=BLUE,lw=2)
a_.set_ylabel('% of normal txns after 12:00'); a_.set_ylim(-3,103); a_.axvline(pd.Timestamp('2025-07-01'),color=TXT,lw=1,ls='--')
a_.set_title('Normal transactions sweep AM first, then PM — and the test period repeats it',loc='left')
a_.text(pd.Timestamp('2025-07-05'),50,'test',color=TXT2)
save(fig,'02_am_pm_sweep.png')

# F3: category-window density separates fraud from normal
fig,a_=plt.subplots(figsize=(10,4.5)); bins=np.linspace(0,np.log10(14000),60)
for lab,c,nm in [(0,BLUE,'normal'),(1,ORANGE,'fraud')]:
    v=np.log10(t.cd24[t.is_fraud==lab]+1); w=np.ones(len(v))/len(v)*100
    a_.hist(v,bins=bins,weights=w,histtype='step',lw=2,color=c,label=f'{nm} (n={len(v):,})')
a_.axvline(np.log10(51),color=TXT,lw=1,ls='--'); a_.text(np.log10(51)+0.05,a_.get_ylim()[1]*0.45,'cd24 = 50\n"off-window"\nthreshold',color=TXT,fontsize=10)
a_.set_xticks([0,1,2,3,4]); a_.set_xticklabels(['0','10','100','1k','10k'])
a_.set_xlabel('same-category transactions within ±24h (log scale)'); a_.set_ylabel('% of class')
a_.set_title('84% of frauds sit where their category has no normal activity',loc='left'); a_.legend(loc='upper left',bbox_to_anchor=(0.36,1.0))
save(fig,'03_window_density.png')

# F4: one person's timeline (episode + monotone trajectory)
f=t[t.is_fraud==1]; cand=f.groupby('pid').filter(lambda g:(g.off==0).sum()>=3 and (g.off==1).sum()>=3).pid.unique()
pid=cand[len(cand)//2]; g=t[t.pid==pid].copy(); e0,e1=g[g.is_fraud==1].ts.min(),g[g.is_fraud==1].ts.max()
g=g[(g.ts>e0-21*86400)&(g.ts<e1+21*86400)]; g['d']=pd.to_datetime(g.ts,unit='s'); g['rk']=g.category.map({c:i for i,c in enumerate(ORDER)})
fig,a_=plt.subplots(figsize=(12,5))
a_.axvspan(pd.to_datetime(e0,unit='s'),pd.to_datetime(e1,unit='s'),color=ORANGE,alpha=0.12,lw=0)
for lab,c,mk,nm in [(0,BLUE,'o','normal'),(1,ORANGE,'D','fraud')]:
    x=g[g.is_fraud==lab]; a_.scatter(x.d,x.rk,s=40 if lab else 28,color=c,marker=mk,edgecolor='white',lw=1,label=nm,zorder=3)
a_.set_yticks(range(14)); a_.set_yticklabels(ORDER,fontsize=10); a_.set_ylim(-0.7,13.7)
a_.set_title(f'One cardholder: normal spending steps through categories; fraud is a ~{(e1-e0)/3600:.0f}h burst',loc='left')
a_.text(pd.to_datetime(e1,unit='s'),13.2,'  fraud episode',color=ORANGE,fontsize=11); a_.legend(loc='lower right')
save(fig,'04_person_timeline.png')

# F5: episode structure
ep=f.groupby('pid').agg(n=('ts','size'),dur=('ts',lambda s:(s.max()-s.min())/3600))
fig,ax=plt.subplots(1,2,figsize=(12,4))
ax[0].hist(ep.dur,bins=np.arange(0,74,2),color=ORANGE,edgecolor='white'); ax[0].set_xlabel('episode duration (hours)'); ax[0].set_ylabel('episodes')
ax[0].set_title('Duration: 99% ≤ 48h',loc='left')
ax[1].hist(ep.n,bins=np.arange(1.5,20.5,1),color=ORANGE,edgecolor='white'); ax[1].set_xlabel('fraud transactions per episode'); ax[1].set_xticks(range(2,20,2)); ax[1].set_title('Size: median 10',loc='left')
fig.suptitle(f'{len(ep):,} fraud episodes in train = {ep.index.nunique():,} cardholders: exactly one per person',x=0.01,y=1.06,ha='left',fontweight='bold',color=TXT)
save(fig,'05_episode_structure.png')

# F6: public leaderboard journey
J=[('XGB15',26550),('CatBoost40',135310),('XGB41 OOF',145385),('XGB35',150005),('XGB30',150945),('XGB32 seq',151190),
   ('Structural 44',158295),('Structural 36',158465),('+ same-day rule',158630),('+ episode edge',158655),('+ dual amount',158660),('+ main-episode envelope',158725),('+ trajectory envelope',158745)]
fig,a_=plt.subplots(figsize=(12,5)); xs=range(len(J)); ys=[v for _,v in J]
a_.plot(xs,ys,color=BLUE,lw=2,marker='o',ms=8,markeredgecolor='white',zorder=3)
a_.set_xticks(xs); a_.set_xticklabels([k for k,_ in J],rotation=35,ha='right',fontsize=10); a_.set_ylabel('public leaderboard score')
for i in [0,5,6,12]: a_.annotate(f'{ys[i]:,}',(i,ys[i]),textcoords='offset points',xytext=(0,10),ha='center',color=TXT,fontsize=10)
a_.axvspan(5.5,12.5,color=AQUA,alpha=0.08,lw=0); a_.text(5.7,60000,'data-generation\nmechanism used',color=TXT2,fontsize=11)
a_.set_ylim(15000,172000); a_.set_title('Public score: tuning plateaued at ~151k; understanding the data generator jumped to 158k',loc='left')
save(fig,'06_leaderboard_journey.png')
fig,a_=plt.subplots(figsize=(10,4.2)); Z=J[6:]
a_.plot(range(len(Z)),[v for _,v in Z],color=BLUE,lw=2,marker='o',ms=8,markeredgecolor='white')
for i,(k,v) in enumerate(Z): a_.annotate(f'{v:,}',(i,v),textcoords='offset points',xytext=(0,9),ha='center',fontsize=10,color=TXT)
a_.set_xticks(range(len(Z))); a_.set_xticklabels([k for k,_ in Z],rotation=25,ha='right',fontsize=10); a_.set_ylim(158200,158820)
a_.set_title('Feature pruning, then person-level consistency rules (+280 over Structural 36)',loc='left'); a_.set_ylabel('public score')
save(fig,'07_rules_zoom.png')

# F7: group ablation
G=[('Amount',2895),('Time & personal rhythm',1965),('Fraud-episode structure',1845),('Category-window density',1120),('Raw category',535),('Demographic & geo',500),('Off-window proximity',35)]
fig,a_=plt.subplots(figsize=(10,4.2)); y_=np.arange(len(G))[::-1]
a_.barh(y_,[v for _,v in G],color=[BLUE]*6+['#b6d5f8'],height=0.6)
for yy,(k,v) in zip(y_,G): a_.text(v+30,yy,f'−{v:,}',va='center',color=TXT,fontsize=10)
a_.set_yticks(y_); a_.set_yticklabels([k for k,_ in G]); a_.grid(axis='y',visible=False)
a_.set_xlabel('validation score lost when the group is removed'); a_.set_title('Group ablation: every group matters except one redundant set (dropped)',loc='left')
save(fig,'08_group_ablation.png')

# F8: cost-sensitive threshold
y=t.is_fraud.values; o=OOF; ths=np.logspace(-4,np.log10(0.9),120)
sc=[50*((o>=h)&(y==1)).sum()-100*((o<h)&(y==1)).sum()-5*((o>=h)&(y==0)).sum() for h in ths]
fig,a_=plt.subplots(figsize=(10,4.2)); a_.plot(ths,sc,color=BLUE,lw=2); a_.set_xscale('log')
a_.axvline(0.01,color=TXT,lw=1,ls='--'); a_.text(0.011,520000,'chosen 0.01',color=TXT,fontsize=10)
a_.axhline(50*y.sum(),color=AQUA,lw=1.5); a_.text(1.2e-4,50*y.sum()+300,f'perfect = {50*y.sum():,}',color=TXT2,fontsize=10)
a_.set_ylim(518000,530800); a_.set_xlabel('probability threshold'); a_.set_ylabel('utility (6-fold quarterly OOF)')
a_.set_title('Utility 50·TP − 100·FN − 5·FP: optimum is a low threshold (FN costs 30× an FP)',loc='left')
save(fig,'09_threshold_utility.png')

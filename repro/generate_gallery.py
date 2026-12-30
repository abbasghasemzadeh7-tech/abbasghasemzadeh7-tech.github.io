"""Public WDBC educational benchmark and deterministic synthetic chart examples.
Run: python generate_gallery.py (numpy, scipy, scikit-learn).
No private research data are used. Synthetic charts are method illustrations only.
"""
import json
from pathlib import Path
import numpy as np
from scipy import stats
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score, confusion_matrix
from sklearn.decomposition import PCA
from sklearn.calibration import calibration_curve
R=np.random.default_rng(42)
data=load_breast_cancer(); X=data.data; y=(data.target==0).astype(int)
cv=StratifiedKFold(5,shuffle=True,random_state=42)
pipe=make_pipeline(StandardScaler(),SelectKBest(f_classif,k=10),LogisticRegression(max_iter=10000,random_state=42))
p=cross_val_predict(pipe,X,y,cv=cv,method='predict_proba')[:,1]
auc=roc_auc_score(y,p); ap=average_precision_score(y,p)
charts=[]
def points(x,y): return [[round(float(a),6),round(float(b),6)] for a,b in zip(x,y)]
def series(name,x,y): return {'name':name,'points':points(x,y)}
def add(id,title,fa,cat,kind,source,desc,descfa,x,y,**kwargs):
 charts.append(dict(id=id,title=title,fa=fa,category=cat,kind=kind,source=source,desc=desc,descfa=descfa,x=x,y=y,**kwargs))
real='Public WDBC'; synth='Synthetic illustration'
fpr,tpr,_=roc_curve(y,p); pr,re,_=precision_recall_curve(y,p)
add('roc','Out-of-fold ROC','منحنی ROC','Validation','line',real,f'Five-fold out-of-fold AUC = {auc:.4f}; malignant = positive.','اعتبارسنجی پنج‌تایی خارج از fold؛ بدخیم کلاس مثبت است.','False positive rate','True positive rate',series=[series('Model',fpr,tpr),series('Chance',[0,1],[0,1])],bounds=[0,1,0,1],metric=f'AUC {auc:.4f}')
add('pr','Precision–recall','دقت و فراخوانی','Validation','line',real,f'Average precision = {ap:.4f}; same out-of-fold predictions.','میانگین دقت روی پیش‌بینی‌های خارج از fold.','Recall','Precision',series=[series('Model',re,pr),series('Prevalence',[0,1],[y.mean()]*2)],bounds=[0,1,0,1],metric=f'AP {ap:.4f}')
cm=confusion_matrix(y,p>=.5)
add('confusion','Confusion matrix','ماتریس خطا','Validation','heatmap',real,'Threshold 0.5; rows actual, columns predicted.','آستانه ۰٫۵؛ سطر واقعی، ستون پیش‌بینی.','Predicted','Actual',rows=['Benign','Malignant'],cols=['Benign','Malignant'],matrix=cm.tolist(),metric='n = 569')
folds=[roc_auc_score(y[test],p[test]) for _,test in cv.split(X,y)]
add('folds','Cross-validation AUC','اعتبارسنجی متقاطع','Validation','bar',real,'AUC within each held-out fold; not external validation.','AUC هر fold، نه اعتبارسنجی خارجی.','Fold','AUC',labels=[f'Fold {i+1}' for i in range(5)],values=[round(a,4) for a in folds],bounds=[0,5,0,1])
mp,pp=calibration_curve(y,p,n_bins=8,strategy='quantile')
add('calibration','Calibration diagnostic','کالیبراسیون مدل','Validation','line',real,'Out-of-fold predicted probability against observed fraction.','مقایسه احتمال پیش‌بینی و فراوانی مشاهده‌شده.','Mean prediction','Observed fraction',series=[series('Model',pp,mp),series('Ideal',[0,1],[0,1])],bounds=[0,1,0,1])
Z=StandardScaler().fit_transform(X); pc=PCA(n_components=2); pcs=pc.fit_transform(Z)
add('pca','Principal component analysis','تحلیل مؤلفه‌های اصلی','Expression','scatter',real,'Exploratory PCA of standardized image features; not gene expression.','PCA اکتشافی ویژگی‌های تصویری، نه بیان ژن.',f'PC1 ({pc.explained_variance_ratio_[0]:.1%})',f'PC2 ({pc.explained_variance_ratio_[1]:.1%})',series=[series('Benign',*pcs[y==0].T),series('Malignant',*pcs[y==1].T)])
sel=[0,1,2,3,4,5,6,7]; names=[str(data.feature_names[i]).replace('mean ','') for i in sel]
add('correlation','Feature correlation','همبستگی ویژگی‌ها','Expression','heatmap',real,'Pearson correlation of eight image-derived features.','همبستگی پیرسون هشت ویژگی تصویری.','Feature','Feature',rows=names,cols=names,matrix=np.round(np.corrcoef(X[:,sel].T),2).tolist(),scale=[-1,1])
scores=f_classif(X,y)[0]; idx=np.argsort(scores)[-8:][::-1]
add('features','Exploratory feature ranking','رتبه‌بندی ویژگی‌ها','Validation','bar',real,'Full-dataset exploratory ANOVA F scores; not the selection used for evaluation.','امتیازهای اکتشافی ANOVA روی کل داده؛ ارزیابی مدل جداگانه است.','Image feature','ANOVA F',labels=[str(data.feature_names[i]).replace('mean ','m. ').replace('worst ','w. ') for i in idx],values=np.round(scores[idx],2).tolist())
# Synthetic differential expression; gene names intentionally generic.
fc=R.normal(0,1.15,320); sig=np.maximum(0,R.gamma(1.35,.8,320)+abs(fc)*.65-.4)
groups=[(abs(fc)<=1)|(sig<1.3),(fc>1)&(sig>=1.3),(fc<-1)&(sig>=1.3)]
add('volcano','Differential expression volcano','نمودار آتشفشانی','Expression','scatter',synth,'Simulated log2 fold changes and −log10 adjusted p-values; no genes or actual inference.','مقادیر شبیه‌سازی‌شده؛ بدون ژن یا استنباط واقعی.','log2 fold change','−log10 adjusted p',series=[series(n,fc[g],sig[g]) for n,g in zip(['Other','Up','Down'],groups)])
expr=R.normal(0,.7,(12,12))+np.outer(np.r_[np.ones(6),-np.ones(6)],np.r_[-np.ones(6),np.ones(6)])
add('expression','Expression heatmap','نقشه حرارتی بیان','Expression','heatmap',synth,'Simulated centered expression in 12 features × 12 samples.','بیان مرکز‌شده شبیه‌سازی‌شده برای ۱۲ ویژگی و نمونه.','Sample','Feature',rows=[f'G{i+1}' for i in range(12)],cols=[f'S{i+1}' for i in range(12)],matrix=np.round(expr,2).tolist(),scale=[-3,3])
mod=R.uniform(-.9,.9,(5,4))
add('modules','Module–trait relationships','همبستگی ماژول و صفت','Networks','heatmap',synth,'Illustrative signed module correlations; not fitted WGCNA results.','همبستگی نمونه ماژول و صفت؛ نتیجه واقعی WGCNA نیست.','Trait','Module',rows=['Blue','Brown','Turquoise','Yellow','Green'],cols=['A','B','C','D'],matrix=np.round(mod,2).tolist(),scale=[-1,1])
rank=np.arange(1,151); hits=np.sort(R.choice(np.arange(72),32,replace=False)); step=np.full(150,-1/(150-len(hits)));step[hits]=1/len(hits);run=np.cumsum(step)
add('gsea','Running enrichment score','امتیاز تجمعی غنی‌سازی','Expression','line',synth,'Simple unweighted running-sum illustration; no pathway p-value.','نمایش جمع تجمعی بدون وزن؛ بدون p-value مسیر.','Rank','Running score',series=[series('Running ES',rank,run)])
add('enrichment','Functional enrichment','غنی‌سازی عملکردی','Expression','bar',synth,'Example −log10 adjusted p values for generic pathway labels.','مقادیر نمونه برای مسیرهای عمومی.','Pathway','−log10 adjusted p',labels=['Set A','Set B','Set C','Set D','Set E','Set F'],values=[5.7,4.6,3.8,3.1,2.4,1.7])
est=np.array([.22,.58,.41,-.09,.73,.34]); se=np.array([.14,.20,.16,.22,.17,.13]); weights=1/se**2; pooled=(est*weights).sum()/weights.sum(); pse=1/np.sqrt(weights.sum())
add('forest','Fixed-effect forest plot','نمودار جنگلی','Meta-analysis','forest',synth,'Simulated estimates and 95% CIs; inverse-variance weighted fixed-effect summary.','برآورد و فاصله اطمینان شبیه‌سازی‌شده؛ اثر ثابت.','Effect estimate','Study',rows=[dict(label=f'Study {i+1}',value=round(e,3),lo=round(e-1.96*s,3),hi=round(e+1.96*s,3)) for i,(e,s) in enumerate(zip(est,se))]+[dict(label='Pooled',value=round(pooled,3),lo=round(pooled-1.96*pse,3),hi=round(pooled+1.96*pse,3))])
loo=[(np.delete(est,i)*np.delete(weights,i)).sum()/np.delete(weights,i).sum() for i in range(len(est))]
add('sensitivity','Leave-one-out sensitivity','تحلیل حساسیت','Meta-analysis','bar',synth,'Recalculated fixed-effect estimate after omitting each simulated study.','برآورد اثر ثابت پس از حذف تک‌تک مطالعات شبیه‌سازی‌شده.','Omitted study','Effect',labels=[f'S{i+1}' for i in range(6)],values=np.round(loo,3).tolist())
chr=np.repeat(np.arange(1,13),35); pos=np.arange(len(chr)); pv=R.uniform(0,1,len(chr)); pv[82:87]=10**(-R.uniform(4,9,5)); pv[271:275]=10**(-R.uniform(4,7,4))
add('manhattan','GWAS Manhattan','نمودار منهتن','Genomics','scatter',synth,'Simulated association p-values; no variants or real association.','مقادیر p شبیه‌سازی‌شده؛ بدون واریانت یا ارتباط واقعی.','Ordered loci','−log10 p',series=[series(f'Chr {c}',pos[chr==c],-np.log10(pv[chr==c])) for c in range(1,13)])
obs=-np.log10(np.sort(pv)[::-1]);exp=-np.log10(np.linspace(1,1/(len(pv)+1),len(pv)))
add('qq','Association QQ plot','نمودار QQ','Genomics','scatter',synth,'Expected and observed −log10 p under the synthetic example.','مقایسه مقادیر مورد انتظار و مشاهده‌شده در مثال مصنوعی.','Expected −log10 p','Observed −log10 p',series=[series('Simulated loci',exp,obs),series('Reference',[0,max(exp)],[0,max(exp)])])
angles=np.linspace(0,2*np.pi,14,endpoint=False);nodes=[dict(name=f'N{i+1}',x=round(float(np.cos(a)),4),y=round(float(np.sin(a)),4),group=i//5) for i,a in enumerate(angles)];edges=[[i,j] for i in range(14) for j in range(i+1,14) if R.random() < (.48 if i//5==j//5 else .09)]
add('network','Molecular network','شبکه مولکولی','Networks','network',synth,'Generic illustrative graph; edges are not curated protein interactions.','شبکه نمونه؛ یال‌ها تعامل واقعی پروتئینی نیستند.','Layout x','Layout y',nodes=nodes,edges=edges)
centers=[(-3,1),(3,.5),(0,-3),(1,3)]
add('embedding','Single-cell embedding schematic','نمایش شماتیک سلول‌ها','Single-cell','scatter',synth,'Synthetic clusters in 2D; not computed UMAP or t-SNE.','خوشه‌های مصنوعی؛ UMAP یا t-SNE محاسبه نشده.','Embedding 1','Embedding 2',series=[series(f'Cell group {i+1}',R.normal(a,.6,80),R.normal(b,.6,80)) for i,(a,b) in enumerate(centers)])
comp=R.dirichlet([3,5,2,2],size=5)
add('composition','Cell composition','ترکیب جمعیت سلولی','Single-cell','stacked',synth,'Simulated relative cell-type proportions by donor; sums to 1.','نسبت‌های شبیه‌سازی‌شده برای هر اهداکننده.','Donor','Fraction',labels=[f'Donor {i+1}' for i in range(5)],groups=['Type A','Type B','Type C','Type D'],matrix=np.round(comp,5).tolist())
t=np.arange(0,101); v=1.2+1.5*(1-np.exp(-t/15))+R.normal(0,.12,len(t))
add('dynamics','Dynamics RMSD trace','نمودار RMSD','Modeling','line',synth,'Simulated trajectory-like RMSD, not a molecular dynamics simulation.','ردیابی مصنوعی RMSD؛ شبیه‌سازی دینامیک مولکولی واقعی نیست.','Time (ns)','RMSD (Å)',series=[series('Illustration',t,v)])
gen=np.arange(0,61); value=np.minimum.accumulate(4*np.exp(-gen/14)+.65+R.normal(0,.12,len(gen)))
add('optimization','Optimization convergence','همگرایی بهینه‌سازی','Validation','line',synth,'Illustrative decreasing objective; not measured PSO performance.','تابع هدف نمونه؛ عملکرد اندازه‌گیری‌شده PSO نیست.','Iteration','Objective',series=[series('Best-so-far',gen,value)])
out=Path(__file__).resolve().parents[1]/'assets'/'gallery.js'
out.write_text('window.GALLERY = '+json.dumps(charts,ensure_ascii=False,separators=(',',':'))+';\n',encoding='utf-8')
print(f'{len(charts)} charts, {sum(c["source"]==real for c in charts)} public benchmark analyses; AUC {auc:.4f}, AP {ap:.4f}')

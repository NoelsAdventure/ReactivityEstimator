import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
import re
src=open('p2r_clear.py').read(); src=src[src.index('import os, sys, json'):].split("uc = np.unique(clips)")[0]
exec(compile(src,'x','exec'))
from sklearn.metrics import average_precision_score as AP
print("base rate", round(y.mean(),3), "n", len(y))
o=np.argsort(-P3h)
print("\n1) target check: idx y(target) pa0(avoid vote share) P3h_prob P3h_logit rule")
for i in list(o[:3])+list(np.where(y==1)[0][:4])+list(np.where(y==0)[0][:3]): print(i,y[i],round(pa0[i],2),round(P3h[i],3),round(lg(P3h)[i],2))
print("raw P3h AUROC", round(roc_auc_score(y,P3h),3), "(<0.5 would mean wrong class index); AP", round(AP(y,P3h),3), "vs base", round(y.mean(),3))
print("corr(P3h, pa0)", round(np.corrcoef(P3h,pa0)[0,1],3), "| mean pa0", round(pa0.mean(),3), "mean y", round(y.mean(),3), "mean P3h", round(P3h.mean(),3))
X=FEATS["geometry + P3 (hybrid, STARS)"]; allm=np.ones(len(y),bool)
m=make_pipeline(StandardScaler(),LogisticRegression(C=0.1,max_iter=3000)).fit(X,y); ins=m.predict_proba(X)[:,1]
oof,T=run("hard",X,allm)
print("\n2) geometry+P3 hard LR: in-sample AUROC %.3f AP %.3f | held-out AUROC %.3f AP %.3f"%(roc_auc_score(y,ins),AP(y,ins),roc_auc_score(y,oof),AP(y,oof)))
for nm,s in (("in-sample",ins),("held-out",oof)): print(nm,"avoid median/p90 %.2f/%.2f  non-avoid median/p90 %.2f/%.2f"%(np.median(s[y==1]),np.percentile(s[y==1],90),np.median(s[y==0]),np.percentile(s[y==0],90)))
print("per-recording held-out AUROC:",{int(r):round(roc_auc_score(y[rec==r],oof[rec==r]),2) for r in ur if 0<y[rec==r].sum()<(rec==r).sum()})
oofs,_=run("soft",X,allm)
print("\n3) reliability (held-out recordings): bin | n | mean score | frac avoid | mean vote share")
for nm,s in (("P3h raw",P3h),("hard LR geom+P3",oof),("soft LR geom+P3",oofs)):
    print(nm,"AP %.3f AUROC %.3f"%(AP(y,s),roc_auc_score(y,s)))
    q=np.quantile(s,[0,.5,.7,.8,.9,.95,1])
    for a,b in zip(q[:-1],q[1:]):
        k=(s>=a)&(s<=b) if b==q[-1] else (s>=a)&(s<b); print("  [%.2f,%.2f] n=%3d score %.2f avoid %.2f vote %.2f"%(a,b,k.sum(),s[k].mean(),y[k].mean(),pa0[k].mean()))
np.savez("/tmp/claude-1000/-home-nail-Noel-social-nav/cd71da39-3218-4062-bf50-b700684631f2/scratchpad/diag.npz",oof=oof,oofs=oofs,thr=T["all people"],G=G)

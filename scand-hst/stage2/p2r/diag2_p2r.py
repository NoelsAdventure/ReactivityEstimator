import sys as _sys, pathlib as _pl; _SELF = _pl.Path(__file__).resolve(); _sys.path.insert(0, str(_SELF.parents[1]))  # stage2/ on the import path (script lives in a stage2 subfolder)
src=open('p2r_clear.py').read(); src=src[src.index('import os, sys, json'):].split("uc = np.unique(clips)")[0]
exec(compile(src,'x','exec'))
from sklearn.metrics import average_precision_score as AP, precision_score, recall_score
from sklearn.isotonic import IsotonicRegression
uc=np.unique(clips); rng=np.random.default_rng(0); BI=[np.concatenate([np.where(clips==c)[0] for c in rng.choice(uc,len(uc))]) for _ in range(300)]
def ci(pred): v=[f1(y[i],pred[i]) for i in BI]; return np.percentile(v,[2.5,97.5])
for name,P in (("hybrid P3",P3h),("STARS P3",P3s),("mean of both",(P3h+P3s)/2)):
    x=lg(P).reshape(-1,1); cal=np.zeros(len(y)); thr_=np.zeros(len(y))
    for tr,te in FOLDS:
        m=LogisticRegression(C=100,max_iter=2000).fit(x[tr],y[tr]); cal[te]=m.predict_proba(x[te])[:,1]
        # threshold from inner leave-recording-out calibrated scores
        oo=np.zeros(len(tr))
        for r in np.unique(rec[tr]):
            i=rec[tr]==r; oo[i]=LogisticRegression(C=100,max_iter=2000).fit(x[tr][~i],y[tr][~i]).predict_proba(x[tr][i])[:,1]
        t=max(np.unique(np.quantile(oo,np.linspace(.3,.995,150))),key=lambda t:f1(y[tr],(oo>=t).astype(int))); thr_[te]=t
    pred=(cal>=thr_).astype(int); print(f"{name:14s} Platt-calibrated: AUROC {roc_auc_score(y,cal):.3f} AP {AP(y,cal):.3f} | F1 {f1(y,pred):.2f} [{ci(pred)[0]:.2f},{ci(pred)[1]:.2f}] P {precision_score(y,pred):.2f} R {recall_score(y,pred):.2f} | max {cal.max():.2f} avoid median {np.median(cal[y==1]):.2f} p90 {np.percentile(cal[y==1],90):.2f}; avoid>=0.5: {(cal[y==1]>=.5).sum()}/64, non-avoid>=0.5: {(cal[y==0]>=.5).sum()}")
    if name=="mean of both": CAL=cal; TH=thr_
# fixed 0.5 on calibrated: honest P/R
for t in (0.3,0.4,0.5): p=(CAL>=t).astype(int); print(f"calibrated mean, fixed thr {t}: F1 {f1(y,p):.2f} P {precision_score(y,p):.2f} R {recall_score(y,p):.2f} n_pred {p.sum()}")
# 4 errors
rule=np.array([rule_v2(z["robot"][e][None,:10,:2],z["pos"][e,s][None,:10,:2])[0] for e,s in zip(meta.episode,meta.slot)]).astype(int)
pred=(CAL>=TH).astype(int); d=meta.assign(cal=CAL,pa0=pa0,y=y,pred=pred,rule=rule,cpa=G[:,0],closing=G[:,2],dist=G[:,5])
print([c for c in meta.columns])
fp=d[(d.pred==1)&(d.y==0)].sort_values("cal",ascending=False); fn=d[(d.pred==0)&(d.y==1)].sort_values("cal")
cols=[c for c in ("clip","person","cal","pa0","rule","cpa","closing","dist","observed_raw_steps") if c in d.columns]
print("\nFALSE POSITIVES n=%d (top 12)"%len(fp)); print(fp[cols].head(12).round(2).to_string())
print("\nFALSE NEGATIVES n=%d (lowest 12)"%len(fn)); print(fn[cols].head(12).round(2).to_string())
for nm,g in (("FP",fp),("FN",fn),("TP",d[(d.pred==1)&(d.y==1)]),("TN",d[(d.pred==0)&(d.y==0)])):
    print(nm,len(g),"median pa0 %.2f  rule-fires %.2f  median cpa %.2f closing %.2f dist %.1f"%(g.pa0.median(),g.rule.mean(),g.cpa.median(),g.closing.median(),g.dist.median()), ("obs_steps %.1f"%g.observed_raw_steps.median()) if "observed_raw_steps" in g else "")
d.to_csv("/tmp/claude-1000/-home-nail-Noel-social-nav/cd71da39-3218-4062-bf50-b700684631f2/scratchpad/errors.csv",index=False)

"""Researcher 1: temporal count regression on the team's REPORT_ANALYSIS export."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_poisson_deviance
from sklearn.model_selection import ParameterSampler
from xgboost import XGBRegressor

NUM = ['age_years','n_drugs','n_suspect_drugs','n_route_codes','n_indications']
CAT = ['sex','occp_cod','reporter_country','i_f_code','route_codes']
KEYS = ['primaryid','caseid','fda_dt','n_reactions']

def metrics(y,p):
    return dict(MAE=float(mean_absolute_error(y,p)), RMSE=float(np.sqrt(mean_squared_error(y,p))), R2=float(r2_score(y,p)), poisson_deviance=float(mean_poisson_deviance(y,np.maximum(p,1e-8))))

def encode(frames):
    train=frames[0]; result=[]
    levels={c:train[c].fillna('(Missing)').value_counts().head(40).index.tolist() for c in CAT}
    for f in frames:
        x=pd.DataFrame(index=f.index)
        for c in NUM: x[c]=pd.to_numeric(f[c],errors='coerce').astype('float32')
        for c in CAT:
            s=f[c].fillna('(Missing)'); s=s.where(s.isin(levels[c]),'(Other)')
            for v in dict.fromkeys(levels[c]+['(Missing)','(Other)']): x[f'{c}={v}']=s.eq(v).astype('float32')
        dates=pd.to_datetime(f.fda_dt); x['receipt_month']=dates.dt.month.astype('float32'); x['receipt_weekday']=dates.dt.dayofweek.astype('float32')
        # XGBoost forbids brackets and < in feature names.
        x.columns=[f'f{i}' for i in range(x.shape[1])]
        result.append(x)
    names=NUM+[f'{c}={v}' for c in CAT for v in dict.fromkeys(levels[c]+['(Missing)','(Other)'])]+['receipt_month','receipt_weekday']
    return result,names,levels

def main():
    p=argparse.ArgumentParser(); p.add_argument('--view',default='exports/views/REPORT_ANALYSIS.csv'); p.add_argument('--output',default='exports/regression/researcher1'); p.add_argument('--trials',type=int,default=12); p.add_argument('--jobs',type=int,default=4); p.add_argument('--validation-start',default='2025-01-01'); p.add_argument('--test-start',default='2025-04-01'); p.add_argument('--test-end',default='2025-07-01'); a=p.parse_args()
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    if not a.validation_start<a.test_start<a.test_end: raise ValueError('Cutoffs must be chronological ISO dates')
    df=pd.read_csv(a.view,usecols=KEYS+NUM+CAT,dtype='string',keep_default_na=False,na_values=[''])
    if any(df[k].isna().any() or not df[k].is_unique for k in ['primaryid','caseid']): raise ValueError('Expected unique report and case identifiers')
    y=pd.to_numeric(df.n_reactions,errors='coerce'); valid=y.notna() & np.isfinite(y) & y.ge(0) & y.mod(1).eq(0)
    dt=pd.to_datetime(df.fda_dt,format='%Y-%m-%d',errors='coerce')
    masks=[valid & dt.lt(a.validation_start),valid & dt.ge(a.validation_start)&dt.lt(a.test_start),valid & dt.ge(a.test_start)&dt.lt(a.test_end)]
    frames=[df.loc[m].copy().reset_index(drop=True) for m in masks]; ys=[pd.to_numeric(f.n_reactions).to_numpy(dtype='float32') for f in frames]
    if any(len(z)==0 for z in ys): raise ValueError('Empty temporal split')
    audit={'input_rows':len(df),'excluded_rows':len(df)-sum(map(len,ys)), 'invalid_target':int((~valid).sum()),'missing_date':int(dt.isna().sum()),'after_window':int(dt.ge(a.test_end).sum()),'splits':{n:{'rows':len(z),'mean':float(z.mean()),'variance':float(z.var()),'zero_count':int((z==0).sum()),'first_date':str(f.fda_dt.min()),'last_date':str(f.fda_dt.max())} for n,z,f in zip(['train','validation','test'],ys,frames)}}
    del df,dt,y,masks
    (xt,xv,xs),names,levels=encode(frames); yt,yv,ys_test=ys
    grid={'max_depth':[3,5,7],'learning_rate':[.03,.07,.12],'min_child_weight':[1,5,20],'subsample':[.8,1.0],'colsample_bytree':[.8,1.0],'reg_lambda':[1,5,10]}
    common=dict(objective='count:poisson',eval_metric='mae',tree_method='hist',n_jobs=a.jobs,random_state=360,n_estimators=700,early_stopping_rounds=30)
    trials=[]; best=None; best_score=float('inf')
    for i,params in enumerate(ParameterSampler(grid,n_iter=a.trials,random_state=360),1):
        model=XGBRegressor(**common,**params); model.fit(xt,yt,eval_set=[(xv,yv)],verbose=False)
        score=mean_absolute_error(yv,model.predict(xv)); row=dict(trial=i,**params,best_round=model.best_iteration+1,validation_MAE=float(score)); trials.append(row)
        print(row,flush=True)
        if score<best_score: best_score=score; best=model
    pd.DataFrame(trials).sort_values('validation_MAE').to_csv(out/'tuning.csv',index=False)
    predictions=[best.predict(x) for x in (xt,xv,xs)]; mean=float(yt.mean()); median=float(np.median(yt))
    rows=[]
    for split,z,pred in zip(['train','validation','test'],ys,predictions):
        for model,q in [('training_mean',np.full(len(z),mean)),('training_median',np.full(len(z),median)),('XGBoost Poisson',pred)]: rows.append(dict(split=split,model=model,**metrics(z,q)))
    scores=pd.DataFrame(rows); scores.to_csv(out/'metrics.csv',index=False); print(scores.to_string(index=False))
    best.save_model(out/'model.json'); (out/'preprocessing.json').write_text(json.dumps({'category_levels':levels,'feature_names':names,'numeric':NUM,'categorical':CAT},indent=2))
    (out/'audit.json').write_text(json.dumps(audit,indent=2)); (out/'best_parameters.json').write_text(json.dumps(min(trials,key=lambda r:r['validation_MAE']),indent=2))
    importance=pd.Series(best.feature_importances_,index=names).sort_values(ascending=False); importance.to_csv(out/'feature_importance.csv',header=['normalized_gain']); importance.head(12).sort_values().plot.barh(figsize=(9,6)); plt.xlabel('Normalized split gain'); plt.title('XGBoost feature importance'); plt.tight_layout(); plt.savefig(out/'feature_importance.png',dpi=180); plt.close()
    pred=predictions[-1]; err=frames[-1][KEYS+['occp_cod','n_drugs','reporter_country']].copy(); err['actual']=ys_test; err['predicted']=pred; err['residual']=ys_test-pred; err['absolute_error']=abs(err.residual); err['reaction_band']=pd.cut(ys_test,[-1,1,3,5,10,np.inf],labels=['0–1','2–3','4–5','6–10','11+']); err['drug_band']=pd.cut(pd.to_numeric(err.n_drugs,errors='coerce'),[-1,1,4,9,np.inf],labels=['0–1','2–4','5–9','10+'])
    for c in ['occp_cod','reaction_band','drug_band','reporter_country']:
        err.groupby(c,dropna=False,observed=True).agg(reports=('actual','size'),actual_mean=('actual','mean'),predicted_mean=('predicted','mean'),MAE=('absolute_error','mean'),mean_residual=('residual','mean')).to_csv(out/f'errors_by_{c}.csv')
    err.nlargest(100,'absolute_error').to_csv(out/'largest_errors.csv',index=False)
    plt.figure(figsize=(7,5)); plt.hexbin(ys_test,pred,gridsize=55,bins='log',mincnt=1); hi=max(float(ys_test.max()),float(pred.max())); plt.plot([0,hi],[0,hi],'k--'); plt.xlabel('Actual distinct reactions'); plt.ylabel('Predicted expected reactions'); plt.title('Held-out actual vs. predicted'); plt.colorbar(label='Reports (log scale)'); plt.tight_layout(); plt.savefig(out/'actual_vs_predicted.png',dpi=180); plt.close()
    test=scores[scores.split.eq('test')]; plt.figure(figsize=(7,4)); plt.bar(test.model,test.MAE); plt.ylabel('MAE (reactions per report)'); plt.title('Held-out regression error (lower is better)'); plt.tight_layout(); plt.savefig(out/'baseline_comparison.png',dpi=180); plt.close()

if __name__=='__main__': main()

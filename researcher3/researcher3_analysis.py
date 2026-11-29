"""Researcher 3 midterm analysis; run with --repo PATH --output PATH.

Requires the complete README setup.ipynb run through validation and export.
Loads REPORT_ANALYSIS and cleaned DRUG with the documented import helpers.
No data-preparation logic is reimplemented here.
"""
from pathlib import Path
import argparse, hashlib, json, platform, subprocess, sys, zipfile
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

QUARTERS = [('2024q3','Q3','24Q3'),('2024q4','Q4','24Q4'),('2025q1','Q1','25Q1'),('2025q2','Q2','25Q2')]
AGE_LABELS = ['0-17','18-44','45-64','65+']
DRUG_LABELS = ['0','1','2-4','5-9','10+']

def drug_band(x):
    return pd.cut(x, [-1,0,1,4,9,np.inf], labels=DRUG_LABELS).astype('string')

def iqr_flags(x, multiplier=1.5):
    q1, q3 = x.quantile([.25,.75]); spread = q3-q1
    low, high = q1-multiplier*spread, q3+multiplier*spread
    return ((x<low)|(x>high)).fillna(False), float(low), float(high)

def wilson(k, n):
    if not n: return (np.nan,np.nan)
    p=k/n; z=1.959963984540054; den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return center-half,center+half

def rates(frame, group):
    rows=[]
    for key,g in frame.groupby(group,observed=True,dropna=False,sort=True):
        y=g.target_DE_HO.dropna(); n=len(y); k=int(y.sum()); lo,hi=wilson(k,n)
        rows.append(dict(group=str(key),reports=len(g),labeled=n,missing_outcome=len(g)-n,
                         DE_HO=k,percent=100*k/n if n else np.nan,lower=100*lo,upper=100*hi))
    return pd.DataFrame(rows)

def prepare(repo, out):
    """Read validated exports using the README's import helpers; no raw shortcut."""
    from import_views import load_view_tables
    from import_cleaned import load_cleaned_tables
    from unzip_exports import extract_zips
    # The upstream export step writes both loose CSVs and ZIPs. Extract only
    # when loose files are absent; preserve the validated loose files otherwise.
    needed=[repo/'exports/views/REPORT_ANALYSIS.csv',repo/'exports/cleaned/DRUG.csv']
    if not all(p.exists() for p in needed):
        extract_zips(repo/'exports')
    print('Loading upstream REPORT_ANALYSIS export', flush=True)
    view=load_view_tables(repo/'exports/views',table_names=('REPORT_ANALYSIS',))['REPORT_ANALYSIS']
    assert view.primaryid.is_unique and view.caseid.is_unique
    fields=['primaryid','caseid','caseversion','age','age_cod','sex','occp_cod','fda_dt','reporter_country','age_years','n_drugs','n_suspect_drugs','n_reactions','target_DE_HO']
    r=view[fields].set_index('primaryid').copy()
    for code in ['DE','HO','LT','DS','CA','RI','OT']:
        values=view.set_index('primaryid')['outc_'+code]
        assert values.dropna().isin(['True','False']).all()
        r['outc_'+code]=values.map({'True':True,'False':False}).astype('boolean')
    del view
    for col in ['age_years','target_DE_HO']:
        r[col]=pd.to_numeric(r[col],errors='raise').astype(float)
    for col in ['n_drugs','n_suspect_drugs','n_reactions']:
        r[col]=pd.to_numeric(r[col],errors='raise').astype('int64')
    r['quarter']=r.fda_dt.dt.year.astype('Int64').astype('string')+'Q'+r.fda_dt.dt.quarter.astype('Int64').astype('string')
    print('Loading upstream cleaned DRUG export',flush=True)
    drug=load_cleaned_tables(repo/'exports/cleaned',table_names=('DRUG',))['DRUG']
    assert drug.primaryid.isin(r.index).all()
    assert drug.caseid.eq(drug.primaryid.map(r.caseid)).all()
    # Only extra features not supplied by REPORT_ANALYSIS are derived here.
    r['n_administered_drugs']=drug[drug.role_cod.isin(['PS','SS','C','I'])].groupby('primaryid').drug_seq.nunique().reindex(r.index,fill_value=0)
    for role in ['PS','SS','C','I','DN']:
        r['has_'+role]=r.index.isin(drug.loc[drug.role_cod.eq(role),'primaryid'])
    assert (r.n_suspect_drugs<=r.n_drugs).all()
    r['age_band']=pd.cut(r.age_years,[-np.inf,18,45,65,np.inf],right=False,labels=AGE_LABELS).astype('string').fillna('Missing')
    r['sex']=r.sex.fillna('Missing'); r['occp_cod']=r.occp_cod.fillna('Missing')
    r['drug_band']=drug_band(r.n_drugs); r['suspect_band']=drug_band(r.n_suspect_drugs)
    r['role_group']=np.select([r.has_PS & r.has_C,r.has_PS & ~r.has_C,~r.has_PS & r.has_C],['PS + C','PS without C','C without PS'],default='Neither PS nor C')
    cache=out/'cache'; cache.mkdir(exist_ok=True)
    r.to_pickle(cache/'reports.pkl')
    hashes={}
    for path in needed:
        with path.open('rb') as f: hashes[str(path.relative_to(repo))]=hashlib.file_digest(f,'sha256').hexdigest()
    (out/'export_hashes.json').write_text(json.dumps(hashes,indent=2))
    return r

def adjusted_model(r, exposure, out, tag):
    import statsmodels.api as sm
    d=r.dropna(subset=['target_DE_HO']).copy()
    n_labeled=len(d)
    # Rare receipt dates outside the study window and a lone zero-suspect report
    # cause separated factor levels. Retain descriptively, exclude from fits.
    d=d[d.quarter.isin(['2024Q3','2024Q4','2025Q1','2025Q2']) & d[exposure].gt(0)].copy()
    # Grouped binomial likelihood is identical to individual Bernoulli likelihood.
    d['exposure']=drug_band(d[exposure]); d['country_group']=np.where(d.reporter_country.eq('US').fillna(False),'US','Other/missing')
    d['quarter']=d.quarter.fillna('Missing')
    factors=['exposure','age_band','sex','occp_cod','quarter','country_group']
    g=d.groupby(factors,observed=True,dropna=False).target_DE_HO.agg(['sum','count']).reset_index()
    cats={'exposure':['1','0','2-4','5-9','10+'],'age_band':['18-44','0-17','45-64','65+','Missing'],'sex':['F','M','Missing']}
    for col in factors:
        levels=cats.get(col,sorted(g[col].unique()))
        g[col]=pd.Categorical(g[col],categories=[v for v in levels if v in set(g[col])])
    x=sm.add_constant(pd.get_dummies(g[factors],drop_first=True,dtype=float))
    fit=sm.GLM(np.column_stack([g['sum'],g['count']-g['sum']]),x,family=sm.families.Binomial()).fit()
    assert fit.converged
    assert np.isfinite(fit.params).all() and np.isfinite(fit.bse).all()
    assert np.linalg.matrix_rank(x)==len(x.columns)
    ci=fit.conf_int(); result=pd.DataFrame({'term':x.columns,'OR':np.exp(fit.params),'lower':np.exp(ci[0]),'upper':np.exp(ci[1]),'p':fit.pvalues})
    result.to_csv(out/f'model_{tag}.csv',index=False)
    assert np.isfinite(result[['OR','lower','upper']].to_numpy()).all()
    return dict(n=len(d),excluded_from_labeled=n_labeled-len(d),events=int(d.target_DE_HO.sum()),converged=bool(fit.converged),terms=len(x.columns),rank=int(np.linalg.matrix_rank(x)),groups=len(g))

def analyze(r,out):
    plt.rcParams.update({'figure.dpi':140,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    results={'n_reports':len(r),'labeled':int(r.target_DE_HO.notna().sum()),'events':int(r.target_DE_HO.sum()),'missing_outcomes':int(r.target_DE_HO.isna().sum()),'missing_age':int(r.age_years.isna().sum())}
    flags=pd.DataFrame(index=r.index); rows=[]
    for col in ['age_years','n_drugs','n_suspect_drugs','n_reactions']:
        for mult in [1.5,3.0]:
            flag,lo,hi=iqr_flags(r[col],mult); flags[f'{col}_{mult}']=flag
            q=r[col].quantile([.25,.5,.75]); n=int(r[col].notna().sum())
            rows.append(dict(variable=col,multiplier=mult,observed=n,missing=len(r)-n,q1=q.loc[.25],median=q.loc[.5],q3=q.loc[.75],lower=lo,upper=hi,flagged=int(flag.sum()),percent=100*flag.sum()/n,max=r[col].max(),decision='retain; review; no automatic removal'))
    flags['age_above_120']=r.age_years.gt(120)
    flags.to_csv(out/'outlier_flags.csv.gz',compression='gzip')
    pd.DataFrame(rows).to_csv(out/'outlier_summary.csv',index=False)
    any_flag=flags[[c for c in flags if c.endswith('_1.5')]].any(axis=1)
    results['any_iqr_flag']=int(any_flag.sum()); results['age_above_120']=int(flags.age_above_120.sum())
    examples=pd.concat([r.nlargest(5,c).assign(screen=c) for c in ['age_years','n_drugs','n_suspect_drugs','n_reactions']])
    examples.to_csv(out/'extreme_examples.csv')
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for ax,col in zip(axes.flat,['age_years','n_drugs','n_suspect_drugs','n_reactions']):
        x=r[col].dropna(); _,lo,hi=iqr_flags(x)
        bins=np.unique(np.r_[0,np.geomspace(.01,max(1,x.max()),80)])
        ax.hist(x,bins=bins,color='#216e8a'); ax.axvline(hi,color='#c64f3b',label=f'Upper IQR fence: {hi:g}')
        if lo>=0: ax.axvline(lo,color='#c64f3b',linestyle='--')
        ax.set_xscale('symlog',linthresh=1); ax.set_xlim(0,max(1,x.max())*1.1); ax.set_yscale('log'); ax.set(xlabel=col+' (symlog scale)',ylabel='Reports (log scale)'); ax.legend(fontsize=8)
    fig.suptitle('Statistical screens retain the full observed range'); fig.tight_layout(); fig.savefig(out/'outliers.png'); plt.close(fig)
    rr=rates(r,'role_group'); rr.to_csv(out/'role_groups.csv',index=False)
    overlapping=[]
    for role in ['PS','SS','C','I','DN']:
        g=r[r['has_'+role]].copy(); g['role']=role; overlapping.append(rates(g,'role'))
    pd.concat(overlapping).to_csv(out/'role_overlapping.csv',index=False)
    labeled=r.dropna(subset=['target_DE_HO'])
    main_roles=labeled[labeled.role_group.isin(['PS + C','PS without C'])]
    table=pd.crosstab(main_roles.role_group,main_roles.target_DE_HO)
    chi,p,df,exp=stats.chi2_contingency(table)
    results['role_test']={'chi2':chi,'p':p,'df':int(df),'cramers_v':float(np.sqrt(chi/table.to_numpy().sum())),'min_expected':float(exp.min()),'excluded_sparse_reports':len(labeled)-len(main_roles),'comparison':'PS + C versus PS without C; Yates correction'}
    plot_rates(rr,'Death/hospitalization by mutually exclusive drug-role groups',out/'drug_role.png')
    rx=[]; tests=[]
    for col in ['age_band','sex','occp_cod']:
        for group,g in r.groupby(col,observed=True,sort=True):
            x=g.n_reactions
            rx.append(dict(variable=col,group=group,n=len(x),mean=x.mean(),median=x.median(),q1=x.quantile(.25),q3=x.quantile(.75),p95=x.quantile(.95)))
        groups=[g.n_reactions.to_numpy() for key,g in r.groupby(col,observed=True) if key!='Missing']
        h,p=stats.kruskal(*groups); n=sum(map(len,groups)); k=len(groups)
        tests.append(dict(variable=col,H=h,p=p,n=n,k=k,epsilon_squared=max(0,(h-k+1)/(n-k))))
    rx=pd.DataFrame(rx); rx.to_csv(out/'reaction_demographics.csv',index=False)
    from statsmodels.stats.multitest import multipletests
    testdf=pd.DataFrame(tests); testdf['holm_p']=multipletests(testdf.p,method='holm')[1]; testdf.to_csv(out/'demographic_tests.csv',index=False)
    paired=r.dropna(subset=['age_years']); rho,p=stats.spearmanr(paired.age_years,paired.n_reactions)
    results['age_reactions']={'n':len(paired),'rho':rho,'p':p}
    fig,axs=plt.subplots(1,3,figsize=(13,4))
    for ax,col in zip(axs,['age_band','sex','occp_cod']):
        tab=rx[rx.variable.eq(col)].copy()
        if col=='age_band': tab=tab.set_index('group').reindex(AGE_LABELS+['Missing']).reset_index()
        ax.bar(tab.group,tab['mean'],color='#216e8a'); ax.set(title=col,ylabel='Mean distinct reactions'); ax.tick_params(axis='x',rotation=45)
    fig.suptitle('Recorded reaction counts by demographics and reporter type'); fig.tight_layout(); fig.savefig(out/'reaction_demographics.png'); plt.close(fig)
    for col in ['drug_band','suspect_band']:
        tab=rates(r,col).set_index('group').reindex(DRUG_LABELS).dropna(subset=['reports']).reset_index()
        tab.to_csv(out/f'{col}.csv',index=False)
        plot_rates(tab,f'Death/hospitalization by {col.replace("_"," ")}',out/f'{col}.png')
    results['models']={}
    for exposure,tag in [('n_drugs','total'),('n_suspect_drugs','suspect'),('n_administered_drugs','excluding_DN')]:
        print('Fitting',tag,flush=True); results['models'][tag]=adjusted_model(r,exposure,out,tag)
    sensitivity=r[~any_flag]
    results['models']['exclude_iqr']=adjusted_model(sensitivity,'n_drugs',out,'exclude_iqr')
    cc=r[r.age_years.notna() & r.sex.ne('Missing') & r.occp_cod.ne('Missing') & r.age_years.le(120)]
    results['models']['complete_demographics']=adjusted_model(cc,'n_drugs',out,'complete_demographics')
    pd.DataFrame([{'step':'Statistical outlier screen','reports_flagged':int(any_flag.sum()),'reports_removed':0,'values_capped':0,'decision':'Retain all; sensitivity analysis excludes IQR flags only in secondary fit.'}]).to_csv(out/'statistical_cleaning_log.csv',index=False)
    (out/'results.json').write_text(json.dumps(results,indent=2,default=float))
    return results

def plot_rates(tab,title,path):
    fig,ax=plt.subplots(figsize=(8,4.5)); x=np.arange(len(tab))
    ax.errorbar(x,tab.percent,yerr=[tab.percent-tab.lower,tab.upper-tab.percent],fmt='o',capsize=5,color='#216e8a')
    ax.set(xticks=x,xticklabels=tab.group,ylabel='DE or HO among labeled reports (%)',title=title,ylim=(0,100))
    ax.tick_params(axis='x',rotation=15)
    for i,row in tab.iterrows(): ax.annotate(f'n={int(row.labeled):,}',(list(tab.index).index(i),row.percent),xytext=(0,12),textcoords='offset points',ha='center',fontsize=8)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--repo',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--reuse-cache',action='store_true'); args=p.parse_args()
    repo=args.repo.resolve(); out=args.output.resolve(); out.mkdir(parents=True,exist_ok=True); sys.path.insert(0,str(repo))
    r=pd.read_pickle(out/'cache/reports.pkl') if args.reuse_cache else prepare(repo,out)
    print('Analysis reports:',len(r),flush=True); analyze(r,out)
    import statsmodels
    manifest={'repository':'https://github.com/Ha0ze-Wang/ecen360_project','commit':subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__,'statsmodels':statsmodels.__version__,'randomness':'none; full data, no sampling','input_encoding':'UTF-8 validated exports via repository import helpers','scope':'All seven source tables processed by setup.ipynb; analysis consumes REPORT_ANALYSIS and cleaned DRUG exports','environment':'ECEN360 conda environment','entrypoint':'setup.ipynb; initial normalize_now=True rebuild, completed all-cell restart normalize_now=False; one heatmap float-conversion fix'}
    (out/'provenance.json').write_text(json.dumps(manifest,indent=2)); print('Completed',flush=True)

if __name__=='__main__': main()

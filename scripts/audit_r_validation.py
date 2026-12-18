"""Audit existing R artifacts without re-fitting models. Run with Python from any directory."""
import argparse, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from statsmodels.stats.multitest import multipletests

CORE=['age','sex','education','income','race','employment','marital','state']
FULL=CORE+['smoking','alcohol','bmi','diabetes','heart_attack','heart_disease','stroke','arthritis','asthma','kidney','depression','walking','cognitive','errands']
def read_result(path):
    if path.suffix=='.zip':
        with zipfile.ZipFile(path) as z:
            candidates=[n for n in z.namelist() if Path(n).name=='r_validation.csv']
            assert len(candidates)==1, candidates
            return pd.read_csv(z.open(candidates[0]))
    return pd.read_csv(path)
def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--r2019',type=Path,required=True);p.add_argument('--r2023',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    ref=pd.read_csv(args.repo/'results/associations.csv');allrows=[];designs=[]
    keys=['year','model','outcome','contrast']
    for year,path in [(2019,args.r2019),(2023,args.r2023)]:
        d=pd.DataFrame(dict(np.load(args.repo/'data'/f'harmonized_{year}.npz',allow_pickle=False)))
        cnt=d.groupby(['state','stratum']).psu.nunique();fullfactor=np.sqrt(len(cnt)/sum(cnt>1))
        a=d.dropna(subset=FULL+['strength','mental_days','aerobic']);domains={'primary_full':a,'weekly_only':a[a.rawstrength.eq(888)|a.rawstrength.between(101,121)],'exact7_regression':a[a.rawstrength.isin([107,230])]}
        r=read_result(path);assert len(r)==66 and r.year.eq(year).all() and not r.duplicated(keys+['policy']).any();assert set(r.policy)=={'remove','average','adjust'}
        wanted=ref[(ref.year==year)&((ref.model=='primary_full')|((ref.model.isin(['weekly_only','exact7_regression']))&(ref.outcome=='mental_days')))][keys+['estimate','n','se','se_singleton_remove','design_df']]
        assert len(wanted)==22
        r=r.merge(wanted,on=keys,validate='many_to_one',how='left');assert r.estimate.notna().all();assert r.n_x.eq(r.n_y).all() and r.n_python.eq(r.n_y).all();assert np.max(abs(r.estimate_R-r.estimate))<1e-7
        r['full_factor']=fullfactor;r['domain_factor']=np.nan
        for model,b in domains.items():
            c=b.groupby(['state','stratum']).psu.nunique();orig=cnt.loc[c.index];factor=np.sqrt(len(orig)/sum(orig>1));sel=r.model.eq(model);assert sel.any() and r.loc[sel,'n_x'].eq(len(b)).all();r.loc[sel,'domain_factor']=factor
            designs.append(dict(year=year,model=model,n=len(b),full_strata=len(cnt),full_singletons=sum(cnt==1),represented_strata=len(orig),represented_original_singletons=sum(orig==1),full_factor=fullfactor,domain_factor=factor))
        assert r.domain_factor.notna().all()
        r['se_expected_matched']=np.where(r.policy=='remove',r.se_singleton_remove,np.where(r.policy=='average',r.se_singleton_remove*r.domain_factor,np.nan))
        r['relative_error_matched']=abs(r.se_R-r.se_expected_matched)/r.se_expected_matched
        assert np.isfinite(r.se_R).all() and r.se_R.gt(0).all()
        assert r.loc[r.policy.isin(['remove','average']),'relative_error_matched'].max()<.01
        # Compare each R policy to the original reported full-design average Python inference.
        r['p_R']=2*t.sf(abs(r.estimate_R/r.se_R),r.design_df);r['p_original']=2*t.sf(abs(r.estimate/r.se),r.design_df)
        for col in ['p_R','p_original']:r[col+'_holm']=r.groupby(['model','outcome','policy'])[col].transform(lambda s:multipletests(s,method='holm')[1])
        r['decision_changed']=(r.p_R_holm<.05)!=(r.p_original_holm<.05);allrows.append(r)
    out=pd.concat(allrows,ignore_index=True);out.to_csv(args.out/'validation_audit.csv',index=False);pd.DataFrame(designs).to_csv(args.out/'strata_diagnostics.csv',index=False)
    summary=out.groupby(['year','policy']).agg(n=('contrast','size'),max_coefficient_delta=('abs_delta','max'),max_original_relative_se_delta=('se_relative_delta','max'),max_matched_relative_se_delta=('relative_error_matched','max'),changed_decisions=('decision_changed','sum')).reset_index();summary.to_csv(args.out/'summary.csv',index=False);print(summary.to_string(index=False));print('PASS: all 88 like-for-like variance comparisons and 132 coefficient comparisons; adjust is sensitivity only.')
if __name__=='__main__':main()

import os
os.environ['OPENBLAS_NUM_THREADS']='4';os.environ['OMP_NUM_THREADS']='4';os.environ['MKL_NUM_THREADS']='4'
import numpy as np,pandas as pd
from pathlib import Path
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
P=Path(__file__).parent
raw={y:pd.read_pickle(P/f'raw{y}.pkl') for y in (2019,2023)}
common=sorted(set(raw[2019]._STATE.dropna().unique())&set(raw[2023]._STATE.dropna().unique())&set(range(1,57)))
print('common states',len(common),common,flush=True)
base=['sex','education','income','race','employment','marital','smoking','alcohol']; health=['diabetes','heart_attack','heart_disease','stroke','arthritis','asthma','kidney']; sens=['depression','walking','cognitive','errands']; req=['age','bmi','mental_days']+base+health+sens
designs={}; flows=[]; audits=[]; desc=[]; rows=[]; clean=[]; modes=[]
def yn(r,c):return r[c].map({1:1,2:0})
def valid(s,lo,hi):return s.where(s.between(lo,hi))
def prepare(r,y):
 d=pd.DataFrame(index=r.index);d['year']=y;d['row_id']=r.index
 for a,b in [('state','_STATE'),('weight','_LLCPWT'),('stratum','_STSTR'),('psu','_PSU')]:d[a]=r[b]
 d['age']=valid(r._AGE80,18,80); d['sex']=valid(r.SEXVAR,1,2); d['education']=valid(r._EDUCAG,1,4);d['bmi']=valid(r._BMI5/100,12,99.99);d['race']=valid(r._RACEGR3,1,5);d['employment']=valid(r.EMPLOY1,1,8);d['marital']=valid(r.MARITAL,1,6);d['smoking']=valid(r._SMOKER3,1,4);d['alcohol']=r['_RFDRHV7' if y==2019 else '_RFDRHV8'].map({1:0,2:1});
 # common nominal income bands <15k,15-25k,25-35k,35-50k,50k+; no inflation adjustment
 inc=r['_INCOMG' if y==2019 else '_INCOMG1'];d['income']=valid(inc,1,5 if y==2019 else 7).clip(upper=5)
 d['diabetes']=r.DIABETE4.map({1:1,2:0,3:0,4:0})
 for a,b in [('heart_attack','CVDINFR4'),('heart_disease','CVDCRHD4'),('stroke','CVDSTRK3'),('arthritis','HAVARTH4'),('asthma','ASTHMA3'),('kidney','CHCKDNY2'),('depression','ADDEPEV3'),('walking','DIFFWALK'),('cognitive','DECIDE'),('errands','DIFFALON')]:d[a]=yn(r,b)
 for a,b in [('mental_days','MENTHLTH'),('physical_days','PHYSHLTH'),('limited_days','POORHLTH')]:d[a]=valid(r[b].replace(88,0),0,30)
 d['limited_days']=d.limited_days.mask(d.mental_days.eq(0)&d.physical_days.eq(0),0);d['healthy_days']=30-(d.mental_days+d.physical_days).clip(upper=30);d['fair_poor']=r.GENHLTH.map({1:0,2:0,3:0,4:1,5:1});d['fmd']=d.mental_days.ge(14).astype(float).where(d.mental_days.notna())
 d['active']=yn(r,'EXERANY2');d['rawstrength']=r.STRENGTH;d['strength']=valid(r.STRFREQ_/1000,0,21);d['strength2']=r._PASTRNG.map({1:1,2:0});d['weekly']=r.STRENGTH.between(101,121);d['monthly']=r.STRENGTH.between(201,299);d['none']=r.STRENGTH.eq(888);d['exact2']=r.STRENGTH.eq(102)
 # use CDC calculated strength frequency; exact 2 defined from original weekly report
 d['dosecat']=np.select([d.none,d.strength.gt(0)&d.strength.lt(2),d.exact2,d.strength.ge(2)&d.strength.le(4),d.strength.gt(4)],[0,1,2,3,4],default=np.nan)
 d.loc[d.strength.isna(),'dosecat']=np.nan
 n=2 if y==2019 else 3; t='EXRACT21' if y==2019 else 'EXRACT22';d['aerobic']=r[f'_PAINDX{n}'].map({1:1,2:0});d['aerobic_corrected']=d.aerobic.copy()
 m=d.active.eq(1)&r[t].eq(88)&r[f'ACTIN1{n}_'].isin([0,1,2])&r.PAFREQ1_.between(0,99000)&r.PADUR1_.between(0,599)&r[f'PA{n}MIN_'].between(0,20160)&r[f'PA{n}VIGM_'].between(0,10080)
 # match official _PAINDX definition (150 equivalent min), not the alternative PA150R indicator
 d.loc[m,'aerobic_corrected']=r.loc[m,f'PA{n}MIN_'].ge(150).astype(float)
 for name,mask in [('raw',np.ones(len(d),bool)),('common_geography',d.state.isin(common)),('official_aerobic_missing',d.aerobic.isna()),('structural_recode',m),('structural_recovered',m&d.aerobic.isna()),('strength_disagrees_with_freq',d.strength.notna()&d.strength2.notna()&d.strength.ge(2).ne(d.strength2.eq(1)))]:audits.append({'year':y,'check':name,'n':int(mask.sum())})
 return d

def model(a,D,modelname,level,exp,contrasts,outcomes,year):
 # retain full survey PSUs for domain variance; zero contribution from excluded rows
 Z=pd.get_dummies(a[base+(['state'] if True else [])+(health+sens if level=='full' else [])].astype('category'),drop_first=True,dtype=float)
 for c in ['age']+(['bmi'] if level=='full' else []):
  v=a[c].to_numpy();v=(v-(50 if c=='age' else 27))/(20 if c=='age' else 10)
  Z[c]=v;Z[c+'2']=v*v
 Z.insert(0,'intercept',1.)
 n0=Z.shape[1]; Z=pd.concat([Z,exp],axis=1);X=np.ascontiguousarray(Z.to_numpy());w=a.weight.to_numpy();w=w/w.mean(); inv=np.linalg.pinv(X.T@(X*w[:,None])); cc=np.array([np.r_[np.zeros(n0),v] for v in contrasts.values()]); xproj=X@(inv@cc.T)
 idx=D.loc[a.index,'g'].to_numpy();sid,cnt=designs[year];fac=np.where(cnt>1,cnt/np.maximum(cnt-1,1),0);ng=len(sid);ns=len(cnt)
 for outcome in outcomes:
  y=a[outcome].to_numpy();b=inv@(X.T@(w*y));e=cc@b;res=y-X@b;score=xproj*(w*res)[:,None];U=np.column_stack([np.bincount(idx,weights=score[:,j],minlength=ng) for j in range(len(cc))]);SS=np.column_stack([np.bincount(sid,weights=U[:,j],minlength=ns) for j in range(len(cc))]);center=(U-SS[sid]/cnt[sid,None])*np.sqrt(fac[sid,None]);V0=center.T@center;V=V0*ns/sum(cnt>1)
  for j,name in enumerate(contrasts):
   se=np.sqrt(V[j,j]);rows.append(dict(year=year,model=modelname,adjustment=level,outcome=outcome,contrast=name,n=len(a),estimate=e[j],se=se,ci_low=e[j]-1.96*se,ci_high=e[j]+1.96*se,p=2*norm.sf(abs(e[j]/se)),se_singleton_zero=np.sqrt(V0[j,j]),strata=ns,singletons=int(sum(cnt==1))))
 print(year,modelname,level,len(a),flush=True)
 pd.DataFrame(rows).to_csv(P/'checkpoint.csv',index=False)
def getexp(a,col,k):return pd.DataFrame({f'e{j}':a[col].eq(j).astype(float) for j in range(1,k)},index=a.index)
jointC={'strength_only_vs_neither':[1,0,0],'aerobic_only_vs_neither':[0,1,0],'both_vs_neither':[0,0,1],'both_vs_strength_only':[-1,0,1],'both_vs_aerobic_only':[0,-1,1],'additive_interaction':[-1,-1,1]}
doseC={f'{j}_vs_0':np.eye(4)[j-1] for j in range(1,5)};doseC.update({f'{j}_vs_2':np.eye(4)[j-1]-np.eye(4)[1] for j in [1,3,4]})
for year,r in raw.items():
 d=prepare(r,year);D=d[d.state.isin(common)&d.weight.gt(0)&d.stratum.notna()&d.psu.notna()].copy();D['g']=D.groupby(['state','stratum','psu'],sort=False).ngroup();ps=D.drop_duplicates('g').sort_values('g');sid=ps.groupby(['state','stratum'],sort=False).ngroup().to_numpy();designs[year]=(sid,np.bincount(sid));flows.append(dict(year=year,stage='common_geography_design',n=len(D))); clean.append(D.drop(columns='g'))
 for expname in ['aerobic','aerobic_corrected']:
  A=D.dropna(subset=req+[expname,'strength2']).copy();A['joint']=(2*A[expname]+A.strength2).astype(int);flows.append(dict(year=year,stage='joint_'+expname,n=len(A)))
  for j,g in A.groupby('joint'):desc.append(dict(year=year,model='joint_'+expname,group=j,n=len(g),share=g.weight.sum()/A.weight.sum(),mental_days=np.average(g.mental_days,weights=g.weight),fmd=np.average(g.fmd,weights=g.weight)))
  for level in (['full'] if expname=='aerobic' else ['full']):model(A,D,'joint_'+expname,level,getexp(A,'joint',4),jointC,['mental_days','fmd'],year)
  # dose adjusted for aerobic guideline (same cohort covariates, include aerobic in exposure matrix with zero contrast coefficient)
  if expname=='aerobic_corrected':
   for sub in ['all','weekly_only']:
    B=D.dropna(subset=req+[expname,'dosecat']).copy()
    if sub=='weekly_only':B=B[B.weekly|B.none]
    if sub=='active_only':B=B[B.active.eq(1)]
    flows.append(dict(year=year,stage='dose_'+sub,n=len(B)))
    for j,g in B.groupby('dosecat'):desc.append(dict(year=year,model='dose_'+sub,group=j,n=len(g),share=g.weight.sum()/B.weight.sum(),mental_days=np.average(g.mental_days,weights=g.weight),fmd=np.average(g.fmd,weights=g.weight)))
    E=getexp(B,'dosecat',5);E['aero']=B[expname];C={k:np.r_[v,0] for k,v in doseC.items()};model(B,D,'dose_'+sub,'full',E,C,['mental_days','fmd'],year)
    if sub=='all':
     for mode,g in B.groupby(np.select([B.none,B.weekly,B.monthly],['none','weekly','monthly'],default='other')):modes.append(dict(year=year,mode=mode,n=len(g),exact2=int(g.exact2.sum()),mental_days=np.average(g.mental_days,weights=g.weight)))
     # secondary outcomes on complete outcome-specific cohorts
     for outcome in ['healthy_days']:
      H=B.dropna(subset=[outcome]);model(H,D,'dose_all_secondary','full',E.loc[H.index],C,[outcome],year)
R=pd.DataFrame(rows);R['p_holm']=R.groupby(['year','model','adjustment','outcome']).p.transform(lambda x:multipletests(x,method='holm')[1]);R.to_csv(P/'associations.csv',index=False)
# independent survey-year contrasts and equal-year mean (not longitudinal; model fully interacted by year)
keys=['model','adjustment','outcome','contrast'];a=R[R.year==2019].merge(R[R.year==2023],on=keys,suffixes=('_2019','_2023'));a['difference_2023_minus_2019']=a.estimate_2023-a.estimate_2019;a['se_difference']=np.hypot(a.se_2019,a.se_2023);a['p_difference']=2*norm.sf(abs(a.difference_2023_minus_2019/a.se_difference));a['p_difference_holm']=a.groupby(['model','adjustment','outcome']).p_difference.transform(lambda x:multipletests(x,method='holm')[1]);a['equal_year_mean']=(a.estimate_2019+a.estimate_2023)/2;a['se_equal_year_mean']=a.se_difference/2;a['mean_ci_low']=a.equal_year_mean-1.96*a.se_equal_year_mean;a['mean_ci_high']=a.equal_year_mean+1.96*a.se_equal_year_mean;a['n_total']=a.n_2019+a.n_2023;a.to_csv(P/'temporal.csv',index=False)
pd.DataFrame(flows).to_csv(P/'flow.csv',index=False);pd.DataFrame(audits).to_csv(P/'audit.csv',index=False);pd.DataFrame(desc).to_csv(P/'descriptive.csv',index=False);pd.DataFrame(modes).to_csv(P/'report_mode.csv',index=False)
# Full common geography design, outcomes and exposure variables for independent reproduction; unique keys year,row_id
print(a[(a.adjustment=='full')&(a.outcome=='mental_days')][keys+['n_total','estimate_2019','p_holm_2019','estimate_2023','p_holm_2023','p_difference_holm']].to_string(index=False),flush=True)

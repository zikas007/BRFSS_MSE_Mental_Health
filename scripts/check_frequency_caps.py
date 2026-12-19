import os
os.environ['OPENBLAS_NUM_THREADS']='3';os.environ['OMP_NUM_THREADS']='3'
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t
def holm(p):
 p=np.asarray(p,float)
 order=np.argsort(p)
 adjusted=np.empty(len(p),float)
 adjusted[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
 return adjusted
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'cap_sensitivity';OUT.mkdir(exist_ok=True)
CORE=['age','sex','education','income','race','employment','marital','state'];MID=CORE+['smoking','alcohol','bmi','diabetes','heart_attack','heart_disease','stroke','arthritis','asthma','kidney'];FULL=MID+['depression','walking','cognitive','errands']
RES=[];FLOW=[];DIAG=[];BAL=[]
def matrix(d,covs,missing=False):
 z=pd.get_dummies(d[[c for c in covs if c not in ['age','bmi']]].fillna(-1).astype('category'),drop_first=True,dtype=float)
 for c in ['age','bmi']:
  if c in covs:
   ref,scale=(50,20) if c=='age' else (27,10);q=(d[c].fillna(ref)-ref)/scale;z[c]=q;z[c+'_sq']=q*q
   if missing:z[c+'_missing']=d[c].isna().astype(float)
 z.insert(0,'intercept',1.);return z
class Design:
 def __init__(self,d):
  self.g=d.groupby(['state','stratum','psu'],sort=False).ngroup().to_numpy();p=d.assign(g=self.g).drop_duplicates('g').sort_values('g');self.sid=p.groupby(['state','stratum'],sort=False).ngroup().to_numpy();self.cnt=np.bincount(self.sid);self.df=len(p)-len(self.cnt)
 def variance(self,idx,scores):
  sid,cnt=self.sid,self.cnt;g=self.g[idx];U=np.column_stack([np.bincount(g,weights=scores[:,j],minlength=len(sid)) for j in range(scores.shape[1])]);H=np.column_stack([np.bincount(sid,weights=U[:,j],minlength=len(cnt)) for j in range(scores.shape[1])]);R=(U-H[sid]/cnt[sid,None])*np.sqrt(np.where(cnt>1,cnt/np.maximum(cnt-1,1),0)[sid,None]);v0=R.T@R;return v0*len(cnt)/sum(cnt>1),v0
 def append(self,year,tag,y,n,names,est,idx,scores):
  V,V0=self.variance(idx,scores);se=np.sqrt(np.diag(V));critical=t.ppf(.975,self.df)
  for j,k in enumerate(names):RES.append(dict(year=year,model=tag,outcome=y,contrast=k,n=n,estimate=est[j],se=se[j],lo=est[j]-critical*se[j],hi=est[j]+critical*se[j],p=2*t.sf(abs(est[j]/se[j]),self.df),se_singleton_remove=np.sqrt(V0[j,j]),design_df=self.df))
def exposure(d,aero):
 E=pd.DataFrame({f'd{j}':d.neutral.eq(j).astype(float) for j in range(1,5)},index=d.index);E['aero']=d[aero];C={f'{j}_vs_0':np.r_[np.eye(4)[j-1],0] for j in range(1,5)};C.update({f'{j}_vs_2':np.r_[np.eye(4)[j-1]-np.eye(4)[1],0] for j in [1,3,4]});return E,C
def fit(d,design,year,tag,outcome,covs,E,C,missing=False,weights=None):
 z=matrix(d,covs,missing);X=np.ascontiguousarray(pd.concat([z,E],axis=1).to_numpy());y=d[outcome].to_numpy();w=d.weight.to_numpy() if weights is None else np.asarray(weights);w=w/w.mean();A=np.linalg.pinv(X.T@(X*w[:,None]),hermitian=True);b=A@(X.T@(w*y));r=y-X@b;L=np.column_stack([np.zeros((len(C),z.shape[1])),np.array(list(C.values()))]);proj=X@(A@L.T);scores=proj*(w*r)[:,None];design.append(year,tag,outcome,len(d),list(C),L@b,d.index.to_numpy(),scores);return X,y,w,b,r,A,L

# Post hoc sensitivity analysis: reconstruct the calculated CDC frequency
# from STRENGTH, with three-decimal rounding, and retain all coded reports.
# Confirm exact agreement with the previously retained CDC-derived frequency.
for yr in (2019,2023):
 D=pd.DataFrame(dict(np.load(ROOT/'data'/f'harmonized_{yr}.npz',allow_pickle=False)))
 raw=D.rawstrength
 f=np.select([raw.between(101,199),raw.between(201,299),raw.eq(888)],
             [raw-100,np.round((raw-200)*7/30,3),0],default=np.nan)
 prev=D.strength.to_numpy()
 mask=np.isfinite(prev)
 assert np.array_equal(prev[mask],f[mask]), (yr,'frequency coding mismatch')
 assert np.array_equal(mask,np.isfinite(f)&(f<=21)), (yr,'reference cap mismatch')
 D['frequency_uncapped']=f
 D['neutral']=np.select([f==0,f<1.75,f<=2.25,f<=4],[0,1,2,3],default=4).astype(float)
 D.loc[~np.isfinite(f),'neutral']=np.nan
 des=Design(D)
 for label,cap in [('cap14',14),('cap21',21),('cap28',28),('no_cap',np.inf)]:
  valid=D.frequency_uncapped.le(cap)
  obs=D.loc[valid].dropna(subset=['neutral','mental_days','aerobic'])
  a=obs.dropna(subset=FULL)
  E,C=exposure(a,'aerobic')
  for outcome in ('mental_days','fmd'):
   fit(a,des,yr,label,outcome,FULL,E,C)
  FLOW.append(dict(year=yr,model=label,valid_frequency=int(valid.sum()),observed=len(obs),complete=len(a),n_gt4=int(a.neutral.eq(4).sum())))
  print(yr,label,len(a),flush=True)
R=pd.DataFrame(RES)
R['p_holm']=R.groupby(['year','model','outcome']).p.transform(holm)
R.to_csv(OUT/'cap_sensitivity.csv',index=False)
pd.DataFrame(FLOW).to_csv(OUT/'cap_flow.csv',index=False)
# Check all primary 21-cap estimates against the locked reference.
ref=pd.read_csv(ROOT/'results'/'reference_associations.csv').query("model == 'primary_full'")
match=R.query("model == 'cap21'").merge(ref,on=['year','outcome','contrast'],suffixes=('_new','_ref'),validate='one_to_one')
assert len(match)==28
assert np.array_equal(match.n_new,match.n_ref)
for k in ('estimate','se','lo','hi','p_holm'):
 assert np.max(np.abs(match[k+'_new']-match[k+'_ref'])) < 1e-9,k
print('Primary 21 cap reproduction: PASS (28 contrasts)',flush=True)

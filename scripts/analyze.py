import os
os.environ['OPENBLAS_NUM_THREADS']='3';os.environ['OMP_NUM_THREADS']='3'
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t
from scipy.special import expit
from scipy.optimize import minimize
from statsmodels.stats.multitest import multipletests
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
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
def logistic(Q,a,w):
 w=w/w.mean();a=np.asarray(a,float);b=np.zeros(Q.shape[1]);grad=np.inf
 for it in range(40):
  x=Q@b;p=expit(x);g=Q.T@(w*(a-p));grad=np.max(np.abs(g))/sum(w);H=Q.T@(Q*(w*p*(1-p))[:,None]);Hinv=np.linalg.pinv(H,hermitian=True)
  if grad<1e-8:break
  step=Hinv@g;old=np.sum(w*(np.logaddexp(0,x)-a*x));scale=1.
  while scale>1e-7:
   new=Q@(b+scale*step);loss=np.sum(w*(np.logaddexp(0,new)-a*new))
   if loss<=old+1e-8:break
   scale/=2
  b+=scale*step
 if grad>1e-6:raise RuntimeError(f'propensity convergence: {grad}')
 print('propensity iterations',it+1,'gradient',grad,flush=True)
 return p,Hinv,w,grad
for yr in (2019,2023):
 D=pd.DataFrame(dict(np.load(ROOT/'data'/f'harmonized_{yr}.npz',allow_pickle=False)));D['neutral']=np.select([D.strength.eq(0),D.strength.lt(1.75),D.strength.le(2.25),D.strength.le(4)],[0,1,2,3],default=4).astype(float);D.loc[D.strength.isna(),'neutral']=np.nan;des=Design(D)
 obs=D.dropna(subset=['neutral','mental_days','aerobic']).copy();a=obs.dropna(subset=FULL).copy();E,C=exposure(a,'aerobic')
 for name,d in [('geography',D),('observed_official',obs),('complete_official',a),('not_observed',D.loc[~D.index.isin(obs.index)]),('covariate_incomplete',obs.loc[~obs.index.isin(a.index)])]:
  def wm(c):
   q=d[c].notna();return np.average(d.loc[q,c],weights=d.loc[q,'weight']) if q.any() else np.nan
  FLOW.append(dict(year=yr,group=name,n=len(d),weighted_share=d.weight.sum()/D.weight.sum(),age=wm('age'),mental_days=wm('mental_days'),strength=wm('strength'),depression=wm('depression')))
 for tag,cov in [('primary_demographic',CORE),('primary_lifestyle',MID),('primary_full',FULL)]:fit(a,des,yr,tag,'mental_days',cov,E,C)
 fit(a,des,yr,'primary_full','fmd',FULL,E,C);print(yr,'primary',len(a),flush=True)
 E2,C2=exposure(a,'aerobic_corrected');fit(a,des,yr,'corrected_same_sample','mental_days',FULL,E2,C2)
 ac=D.dropna(subset=FULL+['mental_days','neutral','aerobic_corrected']);E2,C2=exposure(ac,'aerobic_corrected');fit(ac,des,yr,'corrected_expanded','mental_days',FULL,E2,C2)
 aw=a[a.weekly|a.none];Ew,Cw=exposure(aw,'aerobic');fit(aw,des,yr,'weekly_only','mental_days',FULL,Ew,Cw)
 Eo,Co=exposure(obs,'aerobic');fit(obs,des,yr,'missing_category','mental_days',FULL,Eo,Co,missing=True)
 print(yr,'sensitivity models done',flush=True); target=obs.dropna(subset=CORE).copy(); Et,_=exposure(target,'aerobic'); Q0=matrix(target,CORE);Q0['mental']=target.mental_days/10;Q0['mental_sq']=(target.mental_days/10)**2;Q0=pd.concat([Q0,Et],axis=1);Q=np.ascontiguousarray(Q0.to_numpy());inc=target.index.isin(a.index);p,Hinv,w0,grad=logistic(Q,inc,target.weight.to_numpy());pa=p[inc];inv=1/pa;cap=np.quantile(inv,.99)
 X,y,w,b,r,A,L=fit(a,des,yr,'ipw_untrimmed_fixed','mental_days',FULL,E,C,weights=a.weight*inv)
 proj=X@(A@L.T);B=-(proj*(w*r*(1-pa))[:,None]).T@Q[inc];S=(Q@(Hinv@B.T))*(w0*(inc-p))[:,None];S[inc]+=proj*(w*r)[:,None];des.append(yr,'ipw_untrimmed_joint','mental_days',len(a),list(C),L@b,target.index.to_numpy(),S)
 fit(a,des,yr,'ipw_p99_fixed','mental_days',FULL,E,C,weights=a.weight*np.minimum(inv,cap))
 DIAG.append(dict(year=yr,analysis='ipw_core_observed',n=len(target),n_selected=len(a),min_p=p.min(),p01=np.quantile(p,.01),p99=np.quantile(p,.99),max_multiplier=inv.max(),p99_multiplier=cap,ess_original=a.weight.sum()**2/(a.weight**2).sum(),ess_weighted=(a.weight*inv).sum()**2/((a.weight*inv)**2).sum(),scaled_gradient=grad))
 m=a[a.rawstrength.isin([107,230])].copy();m['month']=m.rawstrength.eq(230).astype(float);T=m.month.to_numpy();Z=matrix(m,FULL);Z['aero']=m.aerobic;Q=np.ascontiguousarray(Z.to_numpy());p,Hinv,w0,grad=logistic(Q,T,m.weight.to_numpy());ow=np.where(T==1,1-p,p);w=m.weight.to_numpy()*ow
 for j,c in enumerate(Z.columns):
  if c=='intercept':continue
  x=Q[:,j];means=[];vars=[]
  for g in (0,1):
   ix=T==g;mu=np.average(x[ix],weights=m.weight.to_numpy()[ix]);means.append(mu);vars.append(np.average((x[ix]-mu)**2,weights=m.weight.to_numpy()[ix]))
  sd=np.sqrt(np.mean(vars));before=(means[1]-means[0])/sd if sd>0 else 0;after=(np.average(x[T==1],weights=w[T==1])-np.average(x[T==0],weights=w[T==0]))/sd if sd>0 else 0;BAL.append(dict(year=yr,covariate=c,smd_before=before,smd_after=after))
 mu=[np.average(m.mental_days[T==g],weights=w[T==g]) for g in (0,1)];raw_y=m.mental_days.to_numpy();sign=2*T-1;den=np.where(T==1,w[T==1].sum(),w[T==0].sum());res=raw_y-np.where(T==1,mu[1],mu[0]);score=sign*w*res/den
 B=((sign*m.weight.to_numpy()*res/den)*(1-2*T)*p*(1-p))@Q;score_joint=score+(Q@(Hinv@B))*(w0*(T-p));des.append(yr,'exact7_overlap','mental_days',len(m),['30_month_vs_7_week'],np.array([mu[1]-mu[0]]),m.index.to_numpy(),score_joint[:,None]);Em=pd.DataFrame({'month':m.month,'aero':m.aerobic},index=m.index);fit(m,des,yr,'exact7_regression','mental_days',FULL,Em,{'30_month_vs_7_week':[1,0]})
 DIAG.append(dict(year=yr,analysis='exact7_overlap',n=len(m),n_selected=int(T.sum()),min_p=p.min(),max_multiplier=np.nan,p99_multiplier=np.nan,ess_original=m.weight.sum()**2/(m.weight**2).sum(),ess_weighted=w.sum()**2/(w**2).sum(),scaled_gradient=grad,weekly_n=int((1-T).sum()),monthly_n=int(T.sum()),p01=np.quantile(p,.01),p99=np.quantile(p,.99)))
 print(yr,len(a),'models done',flush=True)
R=pd.DataFrame(RES);R['p_holm']=R.groupby(['year','model','outcome']).p.transform(lambda x:multipletests(x,method='holm')[1]);R.to_csv(OUT/'associations.csv',index=False);pd.DataFrame(FLOW).to_csv(OUT/'flow.csv',index=False);pd.DataFrame(DIAG).to_csv(OUT/'weight_diagnostics.csv',index=False);pd.DataFrame(BAL).to_csv(OUT/'overlap_balance.csv',index=False)
print(R[(R.contrast=='2_vs_0')|(R.contrast=='30_month_vs_7_week')].to_string(index=False),flush=True)

import os
os.environ['OPENBLAS_NUM_THREADS']='3';os.environ['OMP_NUM_THREADS']='3'
import numpy as np,pandas as pd
from pathlib import Path
from scipy.stats import norm
from patsy import dmatrix,build_design_matrices
from sklearn.linear_model import LogisticRegression
from statsmodels.stats.multitest import multipletests
from statsmodels.regression.linear_model import WLS
P=Path(__file__).parent; S=Path(os.environ.get('BRFSS_INPUT',str(P/'data' if (P/'data').is_dir() else P.parent/'brfss_round5_final')))
base=['sex','education','income','race','employment','marital','smoking','alcohol','state']; health=['diabetes','heart_attack','heart_disease','stroke','arthritis','asthma','kidney']; sens=['depression','walking','cognitive','errands']; full=base+health+sens+['age','bmi']; core=['age','sex','education','income','race','employment','marital','state']; rows=[]; flows=[]; missing=[]; balance=[]; verification=[]; ipwinfo=[]
def fit(a,E,C,tag,outcome='mental_days',cov=full,weights=None,miss=False,verify=False):
 z=pd.get_dummies(a[[c for c in cov if c not in ['age','bmi']]].fillna(-1).astype('category'),drop_first=True,dtype=float)
 for c in ['age','bmi']:
  if c not in cov:continue
  v=a[c];ref=50 if c=='age' else 27;scale=20 if c=='age' else 10
  if miss:z[c+'_missing']=v.isna().astype(float)
  q=(v.fillna(ref)-ref)/scale;z[c]=q;z[c+'_sq']=q*q
 z.insert(0,'intercept',1.);X=np.ascontiguousarray(pd.concat([z,E],axis=1).to_numpy());y=a[outcome].to_numpy();w=a.weight.to_numpy() if weights is None else np.asarray(weights);w=w/w.mean();q=z.shape[1];M=X.T@(X*w[:,None]);A=np.linalg.pinv(M,hermitian=True);b=A@(X.T@(w*y));r=y-X@b
 names=list(C);L=np.column_stack([np.zeros((len(C),q)),np.array(list(C.values()))]);est=L@b;scores=(X@(A@L.T))*(w*r)[:,None];idx=a.g.to_numpy();U=np.column_stack([np.bincount(idx,weights=scores[:,j],minlength=len(sid)) for j in range(len(C))]);H=np.column_stack([np.bincount(sid,weights=U[:,j],minlength=len(cnt)) for j in range(len(C))]);fac=np.where(cnt>1,cnt/np.maximum(cnt-1,1),0);R=(U-H[sid]/cnt[sid,None])*np.sqrt(fac[sid,None]);V0=R.T@R;V=V0*len(cnt)/sum(cnt>1);se=np.sqrt(np.diag(V))
 for j,name in enumerate(names):rows.append(dict(year=yr,model=tag,outcome=outcome,contrast=name,n=len(a),estimate=est[j],se=se[j],lo=est[j]-1.96*se[j],hi=est[j]+1.96*se[j],p=2*norm.sf(abs(est[j]/se[j])),se_zero=np.sqrt(V0[j,j])))
 if verify:
  res=WLS(y,X,weights=w).fit(method='qr');v=L@res.params;j=names.index('2_vs_0');sc=(X@np.linalg.solve(M,L[j]))*(w*(y-X@res.params));tmp=pd.DataFrame({'g':idx,'s':sc}).groupby('g').s.sum().reindex(np.arange(len(sid)),fill_value=0);tmp=pd.DataFrame({'stratum':sid,'u':tmp.to_numpy()});by=tmp.groupby('stratum').u.agg(['size','var']);ss=(by['size']*by['var']).dropna();se2=np.sqrt(ss.sum()*len(cnt)/len(ss));verification.append(dict(year=yr,max_abs_beta_contrast_diff=np.max(np.abs(v-est)),se_primary=se[j],se_independent=se2,abs_se_difference=abs(se[j]-se2)))
 print(yr,tag,outcome,len(a),flush=True)
 pd.DataFrame(rows).to_csv(P/'checkpoint.csv',index=False)
def dose(a,col='dosecat',aero='aerobic_corrected'):
 E=pd.DataFrame({f'd{j}':a[col].eq(j).astype(float) for j in range(1,5)},index=a.index);E['aero']=a[aero];C={f'{j}_vs_0':np.r_[np.eye(4)[j-1],0] for j in range(1,5)};C.update({f'{j}_vs_2':np.r_[np.eye(4)[j-1]-np.eye(4)[1],0] for j in [1,3,4]});return E,C
def wmean(a,c):
 x=a[c].notna();return np.average(a.loc[x,c],weights=a.loc[x,'weight']) if x.any() else np.nan
for yr in (2019,2023):
 D=pd.DataFrame(dict(np.load(S/f'harmonized_{yr}.npz')));D['g']=D.groupby(['state','stratum','psu'],sort=False).ngroup();p=D.drop_duplicates('g').sort_values('g');sid=p.groupby(['state','stratum'],sort=False).ngroup().to_numpy();cnt=np.bincount(sid);D['obesity']=D.bmi.ge(30).astype(float).where(D.bmi.notna());D['older']=D.age.ge(65).astype(float).where(D.age.notna());D['female']=D.sex.eq(2).astype(float).where(D.sex.notna());D['mode']=np.select([D.none,D.weekly,D.monthly],['none','weekly','monthly'],default='other');D['eligible']=D[['mental_days','dosecat','aerobic_corrected']].notna().all(axis=1);D['complete']=D.eligible&D[full].notna().all(axis=1)
 for c in ['mental_days','dosecat','aerobic_corrected']+full:missing.append(dict(year=yr,variable=c,n_missing=int(D[c].isna().sum()),weighted_missing=np.average(D[c].isna(),weights=D.weight)))
 for name,a in [('geography',D),('exposure_outcome_observed',D[D.eligible]),('complete',D[D.complete]),('excluded',D[~D.complete]),('covariate_incomplete',D[D.eligible&~D.complete])]:flows.append(dict(year=yr,group=name,n=len(a),weighted_share=a.weight.sum()/D.weight.sum(),age=wmean(a,'age'),female=wmean(a,'female'),obesity=wmean(a,'obesity'),mental_days=wmean(a,'mental_days'),fmd=wmean(a,'fmd'),depression=wmean(a,'depression'),strength=wmean(a,'strength')))
 a=D[D.complete].copy();E,C=dose(a);fit(a,E,C,'replicate_R5',verify=True);fit(a,E,C,'minimal_same_sample',cov=core);fit(a,E,C,'intermediate_same_sample',cov=base+health+['age','bmi']);
 aoff=D.dropna(subset=full+['mental_days','dosecat','aerobic']);E,C=dose(aoff,aero='aerobic');fit(aoff,E,C,'official_aerobic');del aoff
 a['neutral']=np.select([a.strength.eq(0),a.strength.lt(1.75),a.strength.le(2.25),a.strength.le(4)],[0,1,2,3],default=4);E,C=dose(a,'neutral');fit(a,E,C,'neutral_frequency');fit(a,E,C,'neutral_frequency','fmd');
 obs=D[D.eligible].copy();E,C=dose(obs);fit(obs,E,C,'missing_category',miss=True)
 Q=pd.DataFrame({'age':obs.age.fillna(50)/20,'age2':(obs.age.fillna(50)/20)**2,'mental':obs.mental_days/10,'mental2':(obs.mental_days/10)**2,'aero':obs.aerobic_corrected,'female':obs.sex.fillna(2).eq(2).astype(float)},index=obs.index);cat=['state','dosecat','education','race','income','employment'];Q=pd.concat([Q,pd.get_dummies(obs[cat].fillna({c:obs[c].mode()[0] for c in cat}).astype('category'),drop_first=True,dtype=float)],axis=1)
 lr=LogisticRegression(max_iter=150,C=1e4).fit(Q,obs.complete.astype(int),sample_weight=obs.weight/obs.weight.mean());pr=pd.Series(lr.predict_proba(Q)[:,1],index=obs.index);invp=1/pr.loc[a.index];cap=invp.quantile(.99);w=a.weight*np.minimum(invp,cap);ipwinfo.append(dict(year=yr,n_observed=len(obs),n_complete=len(a),p_min=pr.min(),p01=pr.quantile(.01),p99=pr.quantile(.99),multiplier_p99=cap,ess_before=a.weight.sum()**2/(a.weight**2).sum(),ess_after=w.sum()**2/(w**2).sum()));E,C=dose(a);fit(a,E,C,'ipw_complete',weights=w);del Q,obs
 m=a[(a.weekly|a.monthly)&a.strength.between(.75,7.25)].copy();m['bin']=np.rint(m.strength).astype(int);m=m[(m.strength-m.bin).abs()<=.25];m['month']=m.monthly.astype(float);m['delta']=m.strength-m.bin
 for (bn,md),g in m.groupby(['bin','mode']):balance.append(dict(year=yr,bin=bn,mode=md,n=len(g),strength=wmean(g,'strength'),age=wmean(g,'age'),female=wmean(g,'female'),obesity=wmean(g,'obesity'),depression=wmean(g,'depression'),mental_days=wmean(g,'mental_days'),aerobic=wmean(g,'aerobic_corrected')))
 E=pd.DataFrame({f'b{j}':m.bin.eq(j).astype(float) for j in range(2,8)},index=m.index);E['delta']=m.delta;E['aero']=m.aerobic_corrected
 for j in range(1,8):E[f'm{j}']=m.month*m.bin.eq(j)
 C={f'monthly_vs_weekly_{j}':np.eye(15)[7+j] for j in range(1,8)};C['mean_equal_bin']=np.r_[np.zeros(8),np.ones(7)/7];C['mode_shape_high_vs_2']=np.r_[np.zeros(8),[0,-1,0,0,1/3,1/3,1/3]];fit(m,E,C,'matched_frequency_mode');del m
 for mode in ['all','weekly_only']:
  b=a[a.strength.le(14)&((a.weekly|a.none) if mode=='weekly_only' else True)].copy();pos=b.strength.gt(0).astype(float);sp=dmatrix('cr(x, knots=(1,2,4,7), lower_bound=0, upper_bound=14, constraints="center") - 1',{'x':b.strength},return_type='dataframe');sp.index=b.index;info=sp.design_info;E=sp.mul(pos,axis=0);E['positive']=pos;E['aero']=b.aerobic_corrected;grid=np.arange(1,15);g=np.asarray(build_design_matrices([info],{'x':grid})[0]);C={f'{j}_vs_0':np.r_[g[i],1,0] for i,j in enumerate(grid)};C.update({f'{j}_vs_2':np.r_[g[i]-g[1],0,0] for i,j in enumerate(grid) if j in [1,3,4,5,6,7]});fit(b,E,C,'spline_'+mode)
 for sub in ['older','female','obesity','depression']:
  b=a[a.strength.eq(0)|a.strength.ge(2)].copy();b['ex']=b.strength.ge(2).astype(float);b['sub']=b[sub];E=pd.DataFrame({'ex':b.ex,'ex_sub':b.ex*b['sub'],'aero':b.aerobic_corrected},index=b.index)
  if sub in ['older','obesity']:E['sub_main']=b['sub']
  C={'sub0':[1,0,0],'sub1':[1,1,0],'interaction':[0,1,0]};C={k:np.r_[v,0] if 'sub_main' in E else v for k,v in C.items()};fit(b,E,C,'interaction_'+sub)
 for name,data in [('missingness',missing),('flow',flows),('mode_balance',balance),('verification',verification),('ipw',ipwinfo)]:pd.DataFrame(data).to_csv(P/(name+'.csv'),index=False)
R=pd.DataFrame(rows);R['p_holm']=R.groupby(['year','model','outcome']).p.transform(lambda x:multipletests(x,method='holm')[1]);i=R.model.str.startswith('interaction_')&R.contrast.eq('interaction');R.loc[i,'p_holm']=R[i].groupby('year').p.transform(lambda x:multipletests(x,method='holm')[1]);R.to_csv(P/'results.csv',index=False)

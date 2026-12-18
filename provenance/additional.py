# Exact-equivalent reporting comparison, and interaction sensitivity.
from pathlib import Path
P=Path(__file__).parent
prefix=(P/'run.py').read_text().split('for yr in (2019,2023):')[0]
exec(prefix.replace("P/'checkpoint.csv'","P/'additional_checkpoint.csv'"))
for yr in (2019,2023):
 D=pd.DataFrame(dict(np.load(S/f'harmonized_{yr}.npz')));D['g']=D.groupby(['state','stratum','psu'],sort=False).ngroup();p=D.drop_duplicates('g').sort_values('g');sid=p.groupby(['state','stratum'],sort=False).ngroup().to_numpy();cnt=np.bincount(sid)
 a=D.dropna(subset=full+['mental_days','aerobic_corrected','dosecat']).copy()
 # raw 107 = seven/week; 230 = thirty/month => exactly seven/week under CDC conversion
 b=a[a.rawstrength.isin([107,230])].copy();E=pd.DataFrame({'month':b.rawstrength.eq(230).astype(float),'aero':b.aerobic_corrected},index=b.index);C={'30_month_vs_7_week':[1,0]};fit(b,E,C,'exact7_full');fit(b,E,C,'exact7_demographic',cov=core)
 for spec in ['weekly_only','official_aerobic']:
  b=a[(a.strength.eq(0)|a.strength.ge(2))].copy();ac='aerobic_corrected'
  if spec=='weekly_only':b=b[b.weekly|b.none]
  else:ac='aerobic';b=b.dropna(subset=[ac])
  e=b.strength.ge(2).astype(float);E=pd.DataFrame({'ex':e,'ex_dep':e*b.depression,'aero':b[ac]},index=b.index);C={'no_history':[1,0,0],'history':[1,1,0],'interaction':[0,1,0]};fit(b,E,C,'depression_'+spec)
R=pd.DataFrame(rows);R['p_holm']=R.groupby(['year','model','outcome']).p.transform(lambda x:multipletests(x,method='holm')[1]);R.to_csv(P/'additional_results.csv',index=False)

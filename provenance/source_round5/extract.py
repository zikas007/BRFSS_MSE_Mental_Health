import sys,zipfile,tempfile,shutil,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from pandas.io.sas.sas_xport import XportReader,_handle_truncated_float_vec,_parse_float_vec
cols='''_STATE _LLCPWT _STSTR _PSU _AGE80 SEXVAR _EDUCAG _BMI5 DIABETE4 CVDINFR4 CVDCRHD4 CVDSTRK3 HAVARTH4 _SMOKER3 _INCOMG _INCOMG1 _RACE _RACE1 _RACEGR3 EMPLOY1 MARITAL ADDEPEV3 CHCCOPD3 ASTHMA3 CHCKDNY2 DECIDE DIFFALON DIFFWALK MEDCOST MEDCOST1 _RFDRHV7 _RFDRHV8 EXERANY2 STRENGTH STRFREQ_ _PASTRNG _PAINDX2 _PAINDX3 _PA150R3 _PA150R4 PA2MIN_ PA3MIN_ PA2VIGM_ PA3VIGM_ PAMISS2_ PAMISS3_ EXRACT11 EXRACT21 EXRACT12 EXRACT22 ACTIN12_ ACTIN13_ ACTIN22_ ACTIN23_ PAFREQ1_ PAFREQ2_ PADUR1_ PADUR2_ MENTHLTH PHYSHLTH POORHLTH GENHLTH INCOME2 INCOME3'''.split()
for year,filename in [(2019,sys.argv[1]),(2023,sys.argv[2])]:
 p=Path(filename); h=hashlib.sha256();
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 with zipfile.ZipFile(p) as z,tempfile.TemporaryDirectory() as td:
  f=Path(td)/'data.xpt';member=[n for n in z.namelist() if n.strip().lower().endswith('.xpt')][0]
  with z.open(member) as s,f.open('wb') as t:shutil.copyfileobj(s,t)
  with XportReader(f) as r:
   print(year,r.nobs,len(r.columns),h.hexdigest(),flush=True); print('available', [c for c in cols if c in r.columns],flush=True)
   a=np.memmap(f,dtype=r._dtype,mode='r',offset=r.record_start,shape=(r.nobs,)); out={}
   for name in cols:
    if name not in r.columns: continue
    j=r.columns.index(name);v=_handle_truncated_float_vec(a['s'+str(j)],r.fields[j]['field_length']);miss=r._missing_double(v);q=_parse_float_vec(v);q[miss]=np.nan;out[name]=q
   d=pd.DataFrame(out);d=d.mask(d.abs().lt(1e-60),0);d.to_pickle(Path(__file__).parent/f'raw{year}.pkl');print('saved',year,flush=True)

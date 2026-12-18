# Run Round 5 extract.py first and set BRFSS_RAW_DIR to its directory.
import pandas as pd,numpy as np,os
from pathlib import Path
P=Path(__file__).parent; S=Path(os.environ.get('BRFSS_RAW_DIR',str(P.parent/'brfss_round5_final')));out=[]
for yr in [2019,2023]:
 d=pd.read_pickle(S/f'raw{yr}.pkl');x=d.STRENGTH;f=d.STRFREQ_/1000;m=x.between(101,199)|x.between(201,299)|x.eq(888);f2=np.select([x.between(101,199),x.between(201,299),x.eq(888)],[x-100,(x-200)*7/30,0],default=np.nan);valid=m&f.notna();rec=d._PASTRNG.map({1:1,2:0});a=(f>=2).astype(int)
 out.append(dict(year=yr,raw_rows=len(d),raw_valid_mode=int(m.sum()),cdc_valid=int(f.notna().sum()),paired=int(valid.sum()),absdiff_over_0_001=int((valid&(abs(f-f2)>.00101)).sum()),raw_valid_CDC_missing=int((m&f.isna()).sum()),official_disagree=int((f.notna()&rec.notna()&a.ne(rec)).sum()),over21=int((f>21).sum()),zero_or_nonresponse_unknown=int((~m&f.notna()).sum())))
pd.DataFrame(out).to_csv(P/'raw_audit.csv',index=False)

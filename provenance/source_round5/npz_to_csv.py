from pathlib import Path
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent
for y in [2019,2023]:
 with np.load(P/f'harmonized_{y}.npz') as f: d=pd.DataFrame({c:f[c] for c in f.files})
 d.to_csv(P/f'harmonized_{y}.csv.gz',index=False,compression={'method':'gzip','compresslevel':1})

from pathlib import Path
import pandas as pd,numpy as np
P=Path(__file__).resolve().parents[1]; (P/'work').mkdir(exist_ok=True)
for y in (2019,2023):
 d=pd.DataFrame(dict(np.load(P/'data'/f'harmonized_{y}.npz',allow_pickle=False)));d.to_csv(P/'work'/f'harmonized_{y}.csv.gz',index=False,compression={'method':'gzip','compresslevel':1})

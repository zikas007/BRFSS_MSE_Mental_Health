import numpy as np,pandas as pd
from pathlib import Path
P=Path(__file__).parent/'data'
for y in (2019,2023):pd.DataFrame(dict(np.load(P/f'harmonized_{y}.npz'))).to_csv(P/f'harmonized_{y}.csv.gz',index=False)

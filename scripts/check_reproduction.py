from pathlib import Path
import pandas as pd,numpy as np
P=Path(__file__).resolve().parents[1];keys=['year','model','outcome','contrast'];a=pd.read_csv(P/'results/associations.csv').sort_values(keys).reset_index(drop=True);b=pd.read_csv(P/'results/reference_associations.csv').sort_values(keys).reset_index(drop=True)
pd.testing.assert_frame_equal(a[keys+['n','design_df']],b[keys+['n','design_df']],check_dtype=False)
np.testing.assert_allclose(a[['estimate','se','lo','hi','se_singleton_remove']],b[['estimate','se','lo','hi','se_singleton_remove']],rtol=1e-6,atol=1e-7)
print(f'{len(a)} contrasts reproduced within tolerance')

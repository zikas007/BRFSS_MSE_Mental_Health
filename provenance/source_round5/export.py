from pathlib import Path
P=Path(__file__).resolve().parent
exec((P/'analysis.py').read_text().split('for year,r in raw.items():')[0])
# compact lossless numerical arrays; keys are column names
for year,r in raw.items():
 d=prepare(r,year);d=d[d.state.isin(common)&d.weight.gt(0)&d.stratum.notna()&d.psu.notna()].copy()
 np.savez_compressed(P/f'harmonized_{year}.npz',**{c:d[c].to_numpy() for c in d});print(year,len(d),flush=True)

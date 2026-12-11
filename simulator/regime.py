import numpy as np, json
from scipy import stats, special
def exact_disk(ac, r): return stats.ncx2.cdf(ac**2, 2, r**2) if r>0 else stats.chi2.cdf(ac**2, 2)
def gm(x): q=x**2/2; return q/(1-np.exp(-q))
th3 = np.deg2rad(0.40); th0 = th3/1.177
res = {}
for f in (140e9, 220e9, 300e9):
    lam = 3e8/f; w0 = lam/(np.pi*th0); zR = np.pi*w0**2/lam
    for d in (50, 90, 100, 300, 700):
        w = w0*np.sqrt(1+(d/zR)**2); s = w/2; x = w0/s
        errs = [abs(gm(x)*np.exp(-r**2/2) - exact_disk(x, r)/exact_disk(x, 0))/(exact_disk(x, r)/exact_disk(x, 0)) for r in np.linspace(0, 3, 31)]
        errs1 = [abs(gm(x)*np.exp(-r**2/2) - exact_disk(x, r)/exact_disk(x, 0))/(exact_disk(x, r)/exact_disk(x, 0)) for r in np.linspace(0, 1, 11)]
        res[f"{int(f/1e9)}GHz_{d}m"] = dict(w0_cm=100*w0, zR_m=zR, ratio=x, gmax=gm(x), maxerr_3sz=max(errs), maxerr_1sz=max(errs1))
for k,v in res.items(): print(k, {a: round(b,4) for a,b in v.items()})
json.dump(res, open("aperture_regime.json","w"), indent=1)

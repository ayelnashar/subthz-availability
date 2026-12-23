"""Rain model against measured 156 GHz statistics (Section III-H).
Data: L. Luini, "A Long-term Experimental Investigation on the Impact of Rainfall on Short 6G D-band Links",
Zenodo, 2023, doi: 10.5281/zenodo.7816983 (CC BY 4.0), the data set of reference [39] of the paper.
The measured rain rate at each exceedance level enters (7) and (8); the P.530-19 annual prediction uses the
measured R0.01. Usage: python3 rain_measurements.py OUT"""
import json, os, sys
import numpy as np
from subthz_composite import rain_specific_attenuation_db_per_km, p530_effective_pathlength_km, p530_r_current
OUT = sys.argv[1] if len(sys.argv) > 1 else "out"; os.makedirs(OUT, exist_ok=True)
P = [1.0, 0.5, 0.1, 0.05, 0.01, 0.005]                       # % of time
DATA = {"Milan, 325 m": (0.325, [4.23, 6.2, 11.7, 17.1, 42.1, 72.1], [1.61, 2.05, 3.14, 3.72, 5.5, 8.5]),
        "Athens, 100 m": (0.100, [1.05, 2.1, 7.8, 15.5, 45.7, 58.0], [0.25, 0.47, 0.67, 1.0, 1.83, 2.3])}
F = 156.0; C0 = 0.12 + 0.4 * np.log10(F / 10) ** 0.8
C1 = 0.07 ** C0 * 0.12 ** (1 - C0); C2 = 0.855 * C0 + 0.546 * (1 - C0); C3 = 0.139 * C0 + 0.043 * (1 - C0)
res = {}
for site, (d, R, A) in DATA.items():
    R, A, p = map(np.array, (R, A, P)); R001 = float(R[P.index(0.01)])
    model = rain_specific_attenuation_db_per_km(F, R) * np.array([p530_effective_pathlength_km(d, r) for r in R])
    p530 = float(rain_specific_attenuation_db_per_km(F, R001)) * d * p530_r_current(d, R001, F) * C1 * p ** (-(C2 + C3 * np.log10(p)))
    res[site] = dict(exceedance_pct=P, rain_rate_mmph=R.tolist(), measured_dB=A.tolist(), model_dB=model.round(2).tolist(),
                     P530_19_dB=p530.round(2).tolist(), model_rms_error_dB=float(np.sqrt(np.mean((model - A) ** 2))))
json.dump(res, open(f"{OUT}/rain_measurements.json", "w"), indent=1)
print(json.dumps(res, indent=1))

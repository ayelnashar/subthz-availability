"""Rain attenuation calculation against measured 156 GHz statistics (Section III-H).
Data: L. Luini, "A Long-term Experimental Investigation on the Impact of Rainfall on Short 6G D-band Links",
Zenodo, 2023, doi: 10.5281/zenodo.7816983 (CC BY 4.0), the data set of reference [39] of the paper.
The measured rain rate at each exceedance level enters (7) and (8) with vertical polarization, as on both links;
the P.530-19 annual prediction, (32) to (34), uses the measured R0.01. Usage: python3 rain_measurements.py OUT"""
import json, os, sys
import numpy as np
from subthz_composite import p530_effective_pathlength_km
OUT = sys.argv[1] if len(sys.argv) > 1 else "out"; os.makedirs(OUT, exist_ok=True)
P = [1.0, 0.5, 0.1, 0.05, 0.01, 0.005]                       # % of time
DATA = {"Milan, 325 m": (0.325, [4.23, 6.2, 11.7, 17.1, 42.1, 72.1], [1.61, 2.05, 3.14, 3.72, 5.5, 8.5]),
        "Athens, 100 m": (0.100, [1.05, 2.1, 7.8, 15.5, 45.7, 58.0], [0.25, 0.47, 0.67, 1.0, 1.83, 2.3])}
F = 156.0; C0 = 0.12 + 0.4 * np.log10(F / 10) ** 0.8
C1 = 0.07 ** C0 * 0.12 ** (1 - C0); C2 = 0.855 * C0 + 0.546 * (1 - C0); C3 = 0.139 * C0 + 0.043 * (1 - C0)
def p838_vertical(f):
    """k and alpha of ITU-R P.838-3 for vertical polarization, the polarization of both links in [39]."""
    x = np.log10(f); g = lambda a, b, c: sum(ai * np.exp(-((x - bi) / ci) ** 2) for ai, bi, ci in zip(a, b, c))
    k = 10 ** (g((-3.80595, -3.44965, -0.39902, 0.50167), (0.56934, -0.22911, 0.73042, 1.07319), (0.81061, 0.51059, 0.11899, 0.27195)) - 0.16398 * x + 0.63297)
    a = g((-0.07771, 0.56727, -0.20238, -48.2991, 48.5833), (2.33840, 0.95545, 1.14520, 0.791669, 0.791459), (-0.76284, 0.54039, 0.26809, 0.116226, 0.116479)) - 0.053739 * x + 0.83433
    return k, a
KV, AV = p838_vertical(F); res = {}
for site, (d, R, A) in DATA.items():
    R, A, p = map(np.array, (R, A, P)); R001 = float(R[P.index(0.01)])
    model = KV * R ** AV * np.array([p530_effective_pathlength_km(d, r) for r in R])
    r = 1 / (0.477 * d ** 0.633 * R001 ** (0.073 * AV) * F ** 0.123 - 10.579 * (1 - np.exp(-0.024 * d)))     # P.530-19, (32)
    A001 = KV * R001 ** AV * d * r
    p530 = np.where(p == 0.01, A001, A001 * C1 * p ** (-(C2 + C3 * np.log10(p))))                            # (33) at 0.01%, (34) elsewhere
    res[site] = dict(exceedance_pct=P, rain_rate_mmph=R.tolist(), measured_dB=A.tolist(), model_dB=model.round(2).tolist(),
                     P530_19_dB=p530.round(2).tolist(), model_rms_error_dB=float(np.sqrt(np.mean((model - A) ** 2))))
json.dump(res, open(f"{OUT}/rain_measurements.json", "w"), indent=1)
print(json.dumps(res, indent=1))

"""Writes tests/cases.json and tests/reference_values.json with the Python simulator (simulator/subthz_composite.py).
200 random links: carrier, distance, antennas, climate, blockage and pointing drawn over the ranges of the browser tool.
Usage: python tests/make_reference.py"""
import json, os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, os.path.join(ROOT, "simulator"))
import subthz_composite as S

rng = np.random.default_rng(2026); U = rng.uniform; cases = []; ref = []
CL = [(19.8, 0.6, 28.5, 59, 1013.25), (28.0, 5.0, 11.1, 77, 1013.25), (99.3, 11.0, 27.5, 80, 1013.25), (18.5, 0.39, 26.5, 23, 937),
      (102.7, 4.39, 26.7, 76, 1007), (37.7, 3.29, 15.0, 62, 755), (23.2, 5.46, 5.9, 90, 1009)]
for i in range(200):
    R, p0, T, RH, P = CL[rng.integers(len(CL))]; G = round(U(34, 52), 1); r = lambda x, n: float(round(x, n))
    c = dict(f=r(U(90, 350), 2), d=r(np.exp(U(np.log(30), np.log(2000))), 1), B=r(U(0.5, 8), 2), Pt=r(U(-5, 20), 1), NF=r(U(6, 14), 1), Gt=G, Gr=G,
             R001=R, p0=p0, T=T, RH=RH, P=P, sig=1.3, lam=r(np.exp(U(np.log(1e-3), np.log(5e-2))), 5), tau=r(U(0.2, 2), 2), med=r(U(3, 15), 1),
             sln=r(U(0.2, 1.0), 2), cap=r(U(18, 50), 1), sway=r(U(0.0, 0.12), 3), jit=r(U(0.0, 0.2), 3), thr=r(U(4, 20), 1))
    N = max(2, int(np.floor(np.sqrt(10 ** (G / 10) / np.pi) + 0.5))); S.RAIN_CLIMATE["case"] = dict(R001=R, p_rain=p0 / 100, latlon=(0, 0)); S.CLIMATE_MET["case"] = (T, RH)
    L = S.CompositeLink(S.LinkBudget(Pt_dbm=c["Pt"], Gt_dbi=G, Gr_dbi=G, B_hz=c["B"] * 1e9, NF_db=c["NF"]), c["f"] * 1e9, c["d"], N_array=N, symrate_hz=c["B"] * 1e9,
                        climate="case", mod_snr_req_db=c["thr"], lam_bl=c["lam"], tau_bl=c["tau"], sigma_sway_mdeg=1000 * c["sway"], jitter_var_m2=c["jit"] ** 2)
    L.block_excess_db, L.block_sigma_ln, L.block_cap_db = c["med"], c["sln"], c["cap"]
    g = S.gaseous_attenuation_db_per_km(c["f"], T, RH, P)
    snr = c["Pt"] + 2 * G - S.fspl_scalar(c["f"] * 1e9, c["d"]) - g * c["d"] / 1000 - L.lb.noise_power_dbm()
    S._AF_TABLE.clear(); v = dict(gas=g, snr=snr); x = snr - c["thr"]
    for k, parts in (("all", ("block", "sway", "rain")), ("rain", ("rain",)), ("block", ("block",)), ("point", ("sway",))):
        v[k] = 1 - L.loss_cdf_exact(x, parts) if x >= 0 else 1.0
    cases.append(c); ref.append({k: float(w) for k, w in v.items()})
paper = {"max_distance_m": {"99%": [2165, 1173, 722], "99.9%": [767, 447, 294], "99.99%": [174, 108, 76], "99.999%": [74, 46, 33]},
         "distance_10Gbps_m": {"1": [178, 110, 78], "2/19": [354, 214, 148], "2/30": [417, 250, 171], "4": [1095, 628, 404], "4s": [631, 371, 248]},
         "distance_20Gbps_m": {"2/30": [164, 101, 72], "4": [568, 335, 226], "4s": [303, 184, 128]}}
json.dump(cases, open(os.path.join(ROOT, "tests", "cases.json"), "w"), indent=0); json.dump(dict(links=ref, paper=paper), open(os.path.join(ROOT, "tests", "reference_values.json"), "w"), indent=0)

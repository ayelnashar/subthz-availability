"""Beam-width and pointing checks quoted in Sections III-E, IV-A, IV-I and IV-J (Dubai scenario).
  geometry     : aligned gain pi N^2, half-power beamwidth, side length and Fraunhofer distance of an N x N half-wave array
  pointing     : outer crossings with the angular error in one plane at one end vs both planes at both ends
  depth_cap    : 99.999% crossing for blockage-depth caps of 20, 35 and 50 dB
  ber_penalty  : extra SNR for BPSK at a mean BER of 1e-6 relative to the aligned link
Usage: python3 beam_checks.py OUT"""
import json, os, sys
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import erfc
from subthz_composite import C0, ULA, CompositeLink, LinkBudget
OUT = sys.argv[1] if len(sys.argv) > 1 else "out"; os.makedirs(OUT, exist_ok=True)
BANDS = (140, 220, 300); res = {}


def link(f, d, nel=56, cap=35.0):
    L = CompositeLink(LinkBudget(Pt_dbm=5, Gt_dbi=40, Gr_dbi=40, B_hz=2e9, NF_db=10), f * 1e9, d, N_array=nel,
                      symrate_hz=2e9, climate="Dubai (arid)", mod_snr_req_db=8.0, lam_bl=0.01, tau_bl=0.5,
                      sigma_sway_mdeg=30.0, tau_sway_s=8.0, jitter_var_m2=0.02)
    L.block_excess_db, L.block_sigma_ln, L.block_cap_db = 8.0, 0.6, cap
    return L


def outer(A, tier, lo=30.0, hi=4000.0):
    """Outer crossing by bisection; None if the tier is missed at the 30 m search limit."""
    if A(lo) < tier: return None
    while hi - lo > 0.02:
        m = 0.5 * (lo + hi); lo, hi = (m, hi) if A(m) >= tier else (lo, m)
    return round(lo, 1)


# ---- geometry
for n in (56, 256):
    u = ULA(n, 300e9); w = 0.886 * 2 / n
    h = brentq(lambda t: u.gain_loss_db(t, 300e9) + 10 * np.log10(2), 0.2 * w, 0.6 * w)
    res[f"geometry_{n}"] = dict(gain_dBi=10 * np.log10(np.pi * n ** 2), hpbw_deg=2 * np.degrees(h),
                                side_cm={f: 100 * n * C0 / (2e9 * f) for f in BANDS},
                                fraunhofer_m={f: 2 * ((n - 1) * C0 / (2e9 * f)) ** 2 / (C0 / (1e9 * f)) for f in BANDS})

# ---- pointing error in one plane at one end vs both planes at both ends (losses add in dB)
Z = np.random.default_rng(5).standard_normal((4, 200_000))
def avail_planes(f, d, k):
    L = link(f, d); s = np.hypot(L.sigma_fast, L.sigma_sway); M = L.static_margin_db()
    ls = sum(-L.ula.gain_loss_db(s * z, L.f) for z in Z[:k])
    p, h = L.total_loss_pmf(parts=("block", "rain")); c = np.cumsum(p)
    i = np.floor((M - ls) / h + 1e-9).astype(int)
    return float(np.mean(np.where(i < 0, 0.0, c[np.clip(i, 0, c.size - 1)])))
res["pointing_outer_m"] = {f"{f} GHz {100 * t:g}%": {"one plane, one end": outer(lambda d: avail_planes(f, d, 1), t),
                                                       "two planes, both ends": outer(lambda d: avail_planes(f, d, 4), t)}
                           for f in BANDS for t in (0.99, 0.999, 0.9999)}

# ---- 99.999% and the blockage-depth cap
res["outer_99.999_by_depth_cap_m"] = {f"{cap:g} dB": {f"{f} GHz": outer(lambda d: link(f, d, cap=cap).availability_exact(), 0.99999)
                                                      for f in BANDS} for cap in (20.0, 35.0, 50.0)}
res["availability_140GHz_90m_pct"] = [100 * link(140, 90.0).loss_cdf_exact(link(140, 90.0).static_margin_db() + x) for x in (0.0, 3.0)]

# ---- BER penalty: beta = (HPBW / (2.3548 sigma_theta))^2, g = u^(1/beta)
g0 = brentq(lambda g: 0.5 * erfc(np.sqrt(g)) - 1e-6, 5, 20)
def ber(g, b): return quad(lambda v: 0.5 * erfc(np.sqrt(g * v ** (1 / b))), 0, 1, epsabs=1e-14, epsrel=1e-10, points=[0.5, 0.9, 0.99])[0]
pen = lambda b: 10 * np.log10(brentq(lambda g: ber(g, b) - 1e-6, 0.99 * g0, 3000) / g0)
res["ber_penalty_dB"] = {f"{n} elements, {s} deg": dict(beta=(np.degrees(0.886 * 2 / n) / (2.354820 * s)) ** 2,
                                                         penalty=pen((np.degrees(0.886 * 2 / n) / (2.354820 * s)) ** 2))
                         for n in (56, 256) for s in (0.03, 0.06, 0.12)}
res["ber_penalty_dB_fig11_beta"] = {b: pen(b) for b in (31.6, 7.9, 2.0)}
json.dump(res, open(f"{OUT}/beam_checks.json", "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))

"""Gross throughput versus distance for one stream, dual polarization and 4 x 4 line-of-sight MIMO (Fig. 7, Table 5).
Every stream uses the 2 GHz channel and the rate table of Section IV-F, with 5 dBm per stream unless `shared` is set.
Blockage, pointing and rain losses are common to all streams, because the streams share one path.

  one stream : SNR = SNR0 - L
  dual pol.  : SINR = 1 / (1/SNR + 1/XPD); XPD = 19 dB (mean measured on a 330 m, 220 GHz link, no cancellation)
               or 30 dB (assumed residual isolation with cross-polarization interference cancellation)
  4 x 4      : two polarizations x two antennas per end with spacing s = sqrt(lambda d / 2), where the 2 x 2
               line-of-sight channel is orthogonal and combining adds 3 dB per stream
  rain depol.: optional sensitivity check; the 30 GHz relation XPD = U - V log10(A) of ITU-R P.530-19 (108)-(110) with
               U0 = 9 dB is applied to each rain fade, reduced by 20 log10(f / 30 GHz) and added as leakage power.
               The Recommendation relates equal-probability statistics and scales between 4 and 30 GHz in (111).

Usage: python3 throughput.py OUT"""
import csv, json, os, sys
import numpy as np
from subthz_composite import C0, CompositeLink, LinkBudget, RAIN_CLIMATE, _lognormal_rain_sampler
OUT = sys.argv[1] if len(sys.argv) > 1 else "out"; os.makedirs(OUT, exist_ok=True)

MCS = [(5.0, 1.0), (7.0, 1.5), (11.0, 2.0), (14.0, 3.0), (20.0, 4.5), (22.0, 5.0)]     # SNR threshold (dB), bit/s/Hz
B_GHZ = 2.0; BANDS = (140, 220, 300)
CASES = {"1 stream": dict(streams=1), "dual pol., XPD 30 dB": dict(streams=2, xpd=30.0), "dual pol., XPD 19 dB": dict(streams=2, xpd=19.0),
         "4 x 4, XPD 30 dB": dict(streams=4, xpd=30.0, gain=3.0103)}
UR = np.concatenate(([0.0], np.linspace(0, 0.99, 400)[1:], 1 - np.logspace(-2, -7, 400)[1:], [1.0]))
WR = np.diff(UR); UM = 0.5 * (UR[1:] + UR[:-1])                                        # wet-rain quantile nodes
_cache = {}


def state(f, d):
    """Static SNR, CDF of blockage plus pointing loss, and wet rain attenuation nodes."""
    if (f, d) not in _cache:
        L = CompositeLink(LinkBudget(Pt_dbm=5, Gt_dbi=40, Gr_dbi=40, B_hz=2e9, NF_db=10), f * 1e9, d, N_array=56,
                          symrate_hz=2e9, climate="Dubai (arid)", mod_snr_req_db=0.0, lam_bl=0.01, tau_bl=0.5,
                          sigma_sway_mdeg=30.0, tau_sway_s=8.0, jitter_var_m2=0.02)
        L.block_excess_db, L.block_sigma_ln, L.block_cap_db = 8.0, 0.6, 35.0
        p, h = L.total_loss_pmf(parts=("block", "sway")); cp = RAIN_CLIMATE["Dubai (arid)"]
        A = L.rain_fade_db(_lognormal_rain_sampler(UM, cp["R001"], cp["p_rain"]))
        _cache[(f, d)] = (L.static_snr_db(), np.cumsum(p), h, A, cp["p_rain"])
    return _cache[(f, d)]


def xpd_rain(f, A): return 9.0 + 30 * np.log10(30.0) - 22.6 * np.log10(np.maximum(A, 1e-3)) - 20 * np.log10(f / 30.0)


def availability(f, d, thr, streams=1, xpd=None, gain=0.0, shared=False, rain_depol=False):
    """Probability that every stream meets the SINR threshold thr (dB)."""
    s0, c, h, A, pr = state(f, d)
    s0 = s0 + gain - (10 * np.log10(streams) if shared else 0.0)
    def need(x):                                                                         # SNR needed for SINR thr
        r = 10 ** (-thr / 10) - x
        return np.where(r > 0, -10 * np.log10(np.maximum(r, 1e-30)), np.inf)
    def cdf(m): i = np.floor(m / h + 1e-9); return np.where(m < 0, 0.0, c[np.clip(np.nan_to_num(i, neginf=0), 0, c.size - 1).astype(int)])
    x = 0.0 if xpd is None else 10 ** (-xpd / 10)
    xw = x + (10 ** (-xpd_rain(f, A) / 10) if (rain_depol and xpd is not None) else 0.0)
    return float((1 - pr) * cdf(s0 - need(x)) + pr * np.sum(WR * cdf(s0 - need(np.broadcast_to(xw, A.shape)) - A)))


def rate(f, d, target, streams=1, **kw):
    se = max([e for t, e in MCS if availability(f, d, t, streams=streams, **kw) >= target] or [0.0])
    return streams * se * B_GHZ


def max_distance(f, target, gbps, streams=1, hi=4000.0, **kw):
    ok = lambda d: rate(f, d, target, streams=streams, **kw) >= gbps
    lo = 30.0
    if not ok(lo): return None
    while hi - lo > 0.05:
        m = 0.5 * (lo + hi); lo, hi = (m, hi) if ok(m) else (lo, m)
    return lo


if __name__ == "__main__":
    res = {"cases": CASES, "distance_for_rate_m": {}, "rate_at_distance_Gbps": {}, "steps_m": {}}
    # step positions: outer distance at which each spectral efficiency is lost
    rows = []
    for f in BANDS:
        for tgt in (0.99, 0.999, 0.9999):
            for name, kw in CASES.items():
                n = kw["streams"]
                for t, e in MCS:
                    A = lambda d: availability(f, d, t, **kw); lo, hi = 30.0, 4000.0
                    if A(lo) < tgt: dm = None
                    else:
                        while hi - lo > 0.02:
                            m = 0.5 * (lo + hi); lo, hi = (m, hi) if A(m) >= tgt else (lo, m)
                        dm = lo
                    rows.append([f, 100 * tgt, name, n * e * B_GHZ, "" if dm is None else round(dm, 2)])
    with open(f"{OUT}/fig_throughput_steps.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["band_GHz", "availability_pct", "case", "gross_rate_Gbps", "outer_distance_m"]); w.writerows(rows)
    P = {140: (100, 300, 500, 750), 220: (100, 200, 300, 400), 300: (100, 200, 300)}
    V = dict(CASES); V.update({"dual pol., XPD 30 dB, shared 5 dBm": dict(streams=2, xpd=30.0, shared=True),
                               "4 x 4, XPD 30 dB, shared 5 dBm": dict(streams=4, xpd=30.0, gain=3.0103, shared=True),
                               "dual pol., XPD 30 dB, rain depol.": dict(streams=2, xpd=30.0, rain_depol=True),
                               "4 x 4, XPD 30 dB, rain depol.": dict(streams=4, xpd=30.0, gain=3.0103, rain_depol=True)})
    for f in BANDS:
        for d in P[f]:
            res["rate_at_distance_Gbps"][f"{f} GHz, {d} m"] = {k: {f"{100 * t:g}%": rate(f, d, t, **kw) for t in (0.99, 0.999, 0.9999)} for k, kw in V.items()}
            res["rate_at_distance_Gbps"][f"{f} GHz, {d} m"]["spacing_m"] = float(np.sqrt(C0 / (f * 1e9) * d / 2))
        res["distance_for_rate_m"][f"{f} GHz"] = {k: {f"{g} Gb/s at {100 * t:g}%": max_distance(f, t, g, **kw) for g in (10, 20) for t in (0.99, 0.999, 0.9999)}
                                                  for k, kw in V.items()}
    # tolerance of the 2 x 2 line-of-sight channel to a link length other than the design length
    q = np.linspace(0.5, 2.0, 1501); g = 10 * np.log10(np.sin(0.5 * np.pi / q) ** 2 + 1e-12); ok = q[g >= -1.0]
    res["los_mimo_1dB_range_of_d_over_design"] = [float(ok.min()), float(ok.max())]
    json.dump(res, open(f"{OUT}/throughput.json", "w"), indent=1, default=float); print(json.dumps({k: res[k] for k in list(res)[1:]}, indent=1, default=float))

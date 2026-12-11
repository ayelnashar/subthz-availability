"""
subthz_composite.py
===================================================================
Proposal 1 core: composite time-series availability engine for fixed
point-to-point sub-THz links.

Couples three impairments on a SHARED clock so their interactions are
*observed*, not assumed:

  (1) Dynamic blockage      -- alternating renewal (free/blocked) process
  (2) Antenna misalignment  -- fast Gaussian jitter + slow correlated
                               tower-sway (AR(1)/OU) angular process
  (3) Atmospheric fade      -- gaseous (ITU-R P.676, from v4) + rain fade
                               driven by an ITU-R P.837/P.530-style
                               time-correlated rain-rate series

The engine reuses the v4 physics unchanged (FSPL, P.676 line-by-line,
ULA array factor, LinkBudget). It exposes:

  CompositeLink.simulate()          -> time series of instantaneous SNR/margin
  CompositeLink.availability()      -> fraction of time margin >= 0
  CompositeLink.outage_cdf()        -> composite margin CDF (for the design curves)

Validation limits (see __main__):
  * all impairments OFF   -> availability = 1 if static SNR margin > 0 else 0
  * Bernoulli blockage    -> long-run blocked fraction = p_block = lam*tau/(1+lam*tau)
  * rain OFF, gas ON       -> matches v4 LinkBudget.snr_db exactly
"""

import numpy as np

# ------------------------------------------------------------------
# v4 physics (re-implemented identically here so this module is
# self-contained; signatures/behaviour match SubTHz_Simulator_v4).
# In the notebook these are imported from the existing cells instead.
# ------------------------------------------------------------------
C0 = 299_792_458.0
KB = 1.380_649e-23
T0 = 290.0


def fspl_scalar(f_hz, d_m):
    return 20.0 * np.log10(4.0 * np.pi * d_m * f_hz / C0)


# --- ITU-R P.676 Annex 1 line-by-line model ---------------------------------
# Spectroscopic coefficients of Annex 1, Table 1 (44 oxygen lines: f0, a1..a6)
# and Table 2 (35 water-vapour lines: f0, b1..b6), as tabulated in P.676-12/-13.
# Transcribed from the tables distributed with ITU-Rpy 0.4.0 (P.676-12) and
# cross-checked against its implementation: at p = 1013.25 hPa (dry),
# T = 288.15 K and rho = 7.5 g/m^3 the model returns 0.923189, 2.486814 and
# 5.247089 dB/km at 140, 220 and 300 GHz. v3 used a reduced 41/11-line model
# with a separate water continuum, which read 12-31 % low.
_O2_TAB = np.array([
    [50.474214, 0.975, 9.651, 6.69, 0.0, 2.566, 6.85],
    [50.987745, 2.529, 8.653, 7.17, 0.0, 2.246, 6.8],
    [51.50336, 6.193, 7.709, 7.64, 0.0, 1.947, 6.729],
    [52.021429, 14.32, 6.819, 8.11, 0.0, 1.667, 6.64],
    [52.542418, 31.24, 5.983, 8.58, 0.0, 1.388, 6.526],
    [53.066934, 64.29, 5.201, 9.06, 0.0, 1.349, 6.206],
    [53.595775, 124.6, 4.474, 9.55, 0.0, 2.227, 5.085],
    [54.130025, 227.3, 3.8, 9.96, 0.0, 3.17, 3.75],
    [54.67118, 389.7, 3.182, 10.37, 0.0, 3.558, 2.654],
    [55.221384, 627.1, 2.618, 10.89, 0.0, 2.56, 2.952],
    [55.783815, 945.3, 2.109, 11.34, 0.0, -1.172, 6.135],
    [56.264774, 543.4, 0.014, 17.03, 0.0, 3.525, -0.978],
    [56.363399, 1331.8, 1.654, 11.89, 0.0, -2.378, 6.547],
    [56.968211, 1746.6, 1.255, 12.23, 0.0, -3.545, 6.451],
    [57.612486, 2120.1, 0.91, 12.62, 0.0, -5.416, 6.056],
    [58.323877, 2363.7, 0.621, 12.95, 0.0, -1.932, 0.436],
    [58.446588, 1442.1, 0.083, 14.91, 0.0, 6.768, -1.273],
    [59.164204, 2379.9, 0.387, 13.53, 0.0, -6.561, 2.309],
    [59.590983, 2090.7, 0.207, 14.08, 0.0, 6.957, -0.776],
    [60.306056, 2103.4, 0.207, 14.15, 0.0, -6.395, 0.699],
    [60.434778, 2438.0, 0.386, 13.39, 0.0, 6.342, -2.825],
    [61.150562, 2479.5, 0.621, 12.92, 0.0, 1.014, -0.584],
    [61.800158, 2275.9, 0.91, 12.63, 0.0, 5.014, -6.619],
    [62.41122, 1915.4, 1.255, 12.17, 0.0, 3.029, -6.759],
    [62.486253, 1503.0, 0.083, 15.13, 0.0, -4.499, 0.844],
    [62.997984, 1490.2, 1.654, 11.74, 0.0, 1.856, -6.675],
    [63.568526, 1078.0, 2.108, 11.34, 0.0, 0.658, -6.139],
    [64.127775, 728.7, 2.617, 10.88, 0.0, -3.036, -2.895],
    [64.67891, 461.3, 3.181, 10.38, 0.0, -3.968, -2.59],
    [65.224078, 274.0, 3.8, 9.96, 0.0, -3.528, -3.68],
    [65.764779, 153.0, 4.473, 9.55, 0.0, -2.548, -5.002],
    [66.302096, 80.4, 5.2, 9.06, 0.0, -1.66, -6.091],
    [66.836834, 39.8, 5.982, 8.58, 0.0, -1.68, -6.393],
    [67.369601, 18.56, 6.818, 8.11, 0.0, -1.956, -6.475],
    [67.900868, 8.172, 7.708, 7.64, 0.0, -2.216, -6.545],
    [68.431006, 3.397, 8.652, 7.17, 0.0, -2.492, -6.6],
    [68.960312, 1.334, 9.65, 6.69, 0.0, -2.773, -6.65],
    [118.750334, 940.3, 0.01, 16.64, 0.0, -0.439, 0.079],
    [368.498246, 67.4, 0.048, 16.4, 0.0, 0.0, 0.0],
    [424.76302, 637.7, 0.044, 16.4, 0.0, 0.0, 0.0],
    [487.249273, 237.4, 0.049, 16.0, 0.0, 0.0, 0.0],
    [715.392902, 98.1, 0.145, 16.0, 0.0, 0.0, 0.0],
    [773.83949, 572.3, 0.141, 16.2, 0.0, 0.0, 0.0],
    [834.145546, 183.1, 0.145, 14.7, 0.0, 0.0, 0.0],
])
_H2O_TAB = np.array([
    [22.23508, 0.1079, 2.144, 26.38, 0.76, 5.087, 1.0],
    [67.80396, 0.0011, 8.732, 28.58, 0.69, 4.93, 0.82],
    [119.99594, 0.0007, 8.353, 29.48, 0.7, 4.78, 0.79],
    [183.310087, 2.273, 0.668, 29.06, 0.77, 5.022, 0.85],
    [321.22563, 0.047, 6.179, 24.04, 0.67, 4.398, 0.54],
    [325.152888, 1.514, 1.541, 28.23, 0.64, 4.893, 0.74],
    [336.227764, 0.001, 9.825, 26.93, 0.69, 4.74, 0.61],
    [380.197353, 11.67, 1.048, 28.11, 0.54, 5.063, 0.89],
    [390.134508, 0.0045, 7.347, 21.52, 0.63, 4.81, 0.55],
    [437.346667, 0.0632, 5.048, 18.45, 0.6, 4.23, 0.48],
    [439.150807, 0.9098, 3.595, 20.07, 0.63, 4.483, 0.52],
    [443.018343, 0.192, 5.048, 15.55, 0.6, 5.083, 0.5],
    [448.001085, 10.41, 1.405, 25.64, 0.66, 5.028, 0.67],
    [470.888999, 0.3254, 3.597, 21.34, 0.66, 4.506, 0.65],
    [474.689092, 1.26, 2.379, 23.2, 0.65, 4.804, 0.64],
    [488.490108, 0.2529, 2.852, 25.86, 0.69, 5.201, 0.72],
    [503.568532, 0.0372, 6.731, 16.12, 0.61, 3.98, 0.43],
    [504.482692, 0.0124, 6.731, 16.12, 0.61, 4.01, 0.45],
    [547.67644, 0.9785, 0.158, 26.0, 0.7, 4.5, 1.0],
    [552.02096, 0.184, 0.158, 26.0, 0.7, 4.5, 1.0],
    [556.935985, 497.0, 0.159, 30.86, 0.69, 4.552, 1.0],
    [620.700807, 5.015, 2.391, 24.38, 0.71, 4.856, 0.68],
    [645.766085, 0.0067, 8.633, 18.0, 0.6, 4.0, 0.5],
    [658.00528, 0.2732, 7.816, 32.1, 0.69, 4.14, 1.0],
    [752.033113, 243.4, 0.396, 30.86, 0.68, 4.352, 0.84],
    [841.051732, 0.0134, 8.177, 15.9, 0.33, 5.76, 0.45],
    [859.965698, 0.1325, 8.055, 30.6, 0.68, 4.09, 0.84],
    [899.303175, 0.0547, 7.914, 29.85, 0.68, 4.53, 0.9],
    [902.611085, 0.0386, 8.429, 28.65, 0.7, 5.1, 0.95],
    [906.205957, 0.1836, 5.11, 24.08, 0.7, 4.7, 0.53],
    [916.171582, 8.4, 1.441, 26.73, 0.7, 5.15, 0.78],
    [923.112692, 0.0079, 10.293, 29.0, 0.7, 5.0, 0.8],
    [970.315022, 9.009, 1.919, 25.5, 0.64, 4.94, 0.67],
    [987.926764, 134.6, 0.257, 29.85, 0.68, 4.55, 0.9],
    [1780.0, 17506.0, 0.952, 196.3, 2.0, 24.15, 5.0],
])
P_TOTAL_HPA = 1013.25     # total surface pressure, all sites (assumed)


def _water_vapor_density(T_C, RH_percent, P_hPa=P_TOTAL_HPA):
    """ITU-R P.453-14 eqs. (8)-(10): saturation vapour pressure over water with
    the pressure enhancement factor EF; returns (rho [g/m^3], e [hPa])."""
    EF = 1.0 + 1e-4 * (7.2 + P_hPa * (0.0320 + 5.9e-6 * T_C ** 2))
    e_s = EF * 6.1121 * np.exp((18.678 - T_C / 234.5) * T_C / (T_C + 257.14))
    e = RH_percent / 100.0 * e_s
    return 216.7 * e / (T_C + 273.15), e


def gaseous_attenuation_db_per_km(f_ghz, T_C=20.0, RH_percent=60.0, P_hPa=P_TOTAL_HPA):
    """ITU-R P.676 Annex 1 specific attenuation [dB/km]: oxygen lines with line
    mixing, dry continuum, and water-vapour lines (Eqs. (1)-(9)). p is the dry
    pressure P_total - e."""
    f = np.atleast_1d(np.asarray(f_ghz, dtype=float))[None, :]
    rho, e = _water_vapor_density(T_C, RH_percent, P_hPa)
    T = T_C + 273.15; th = 300.0 / T; p = P_hPa - e
    f0, a1, a2, a3, a4, a5, a6 = [c[:, None] for c in _O2_TAB.T]
    S = a1 * 1e-7 * p * th ** 3 * np.exp(a2 * (1 - th))
    df = a3 * 1e-4 * (p * th ** (0.8 - a4) + 1.1 * e * th)
    df = np.sqrt(df ** 2 + 2.25e-6)
    dl = (a5 + a6 * th) * 1e-4 * (p + e) * th ** 0.8
    F = f / f0 * ((df - dl * (f0 - f)) / ((f0 - f) ** 2 + df ** 2) + (df - dl * (f0 + f)) / ((f0 + f) ** 2 + df ** 2))
    N_ox = np.sum(S * F, axis=0)
    d = 5.6e-4 * (p + e) * th ** 0.8
    ff = f[0]
    N_d = ff * p * th ** 2 * (6.14e-5 / (d * (1 + (ff / d) ** 2)) + 1.4e-12 * p * th ** 1.5 / (1 + 1.9e-5 * ff ** 1.5))
    g0, b1, b2, b3, b4, b5, b6 = [c[:, None] for c in _H2O_TAB.T]
    S = b1 * 1e-1 * e * th ** 3.5 * np.exp(b2 * (1 - th))
    df = b3 * 1e-4 * (p * th ** b4 + b5 * e * th ** b6)
    df = 0.535 * df + np.sqrt(0.217 * df ** 2 + 2.1316e-12 * g0 ** 2 / th)
    F = f / g0 * (df / ((g0 - f) ** 2 + df ** 2) + df / ((g0 + f) ** 2 + df ** 2))
    N_w = np.sum(S * F, axis=0)
    gamma = 0.1820 * ff * (N_ox + N_d + N_w)
    return gamma if gamma.size > 1 else float(gamma[0])


class ULA:
    """Uniform linear array — array factor identical to v4."""
    def __init__(self, N, fc_hz, d_spacing=None, steer_deg=0.0):
        self.N = N; self.fc = fc_hz
        lam_c = C0 / fc_hz
        self.d = (lam_c / 2.0) if d_spacing is None else d_spacing
        self.steer = np.deg2rad(steer_deg)
        n = np.arange(N)
        self.phase_weights = np.exp(-1j * 2 * np.pi * self.d / lam_c * n * np.sin(self.steer))

    def array_factor(self, theta_rad, f_hz):
        lam = C0 / f_hz
        n = np.arange(self.N)
        steering = np.exp(1j * 2 * np.pi * self.d / lam
                          * np.outer(np.sin(np.atleast_1d(theta_rad)), n))
        return steering @ self.phase_weights

    def gain_loss_db(self, theta_err_rad, f_hz):
        """Pointing-error gain loss [dB] (<=0) relative to boresight, vectorized.
        Evaluated in chunks so long time series stay memory-bounded."""
        th = np.atleast_1d(np.asarray(theta_err_rad, dtype=float))
        out = np.empty(th.shape, dtype=float)
        CH = 50_000
        for i in range(0, th.size, CH):
            af = self.array_factor(th[i:i+CH], f_hz)
            out[i:i+CH] = 20.0 * np.log10(np.abs(af) / self.N + 1e-12)
        return out if np.ndim(theta_err_rad) else float(out[0])


class LinkBudget:
    """P2P link budget — matches v4."""
    def __init__(self, Pt_dbm=10.0, Gt_dbi=45.0, Gr_dbi=15.0,
                 B_hz=2.16e9, NF_db=10.0, T_C=20.0):
        self.Pt = Pt_dbm; self.Gt = Gt_dbi; self.Gr = Gr_dbi
        self.B = B_hz; self.NF = NF_db; self.T_C = T_C

    def rx_power_dbm(self, f_hz, d_m, RH_percent=60.0):
        L_fspl = fspl_scalar(f_hz, d_m)
        gamma = gaseous_attenuation_db_per_km(f_hz / 1e9, self.T_C, RH_percent)
        return self.Pt + self.Gt + self.Gr - L_fspl - gamma * (d_m / 1000.0)

    def noise_power_dbm(self, B_hz=None):
        B = self.B if B_hz is None else B_hz
        return 10.0 * np.log10(KB * T0 * B / 1e-3) + self.NF

    def snr_db(self, f_hz, d_m, RH_percent=60.0, B_hz=None):
        return self.rx_power_dbm(f_hz, d_m, RH_percent) - self.noise_power_dbm(B_hz)


# ==================================================================
# NEW MODULE 1 — ITU-R P.837 / P.530 rain fade
# ==================================================================
# ITU-R P.838-3 (03/2005), Eqs. (2)-(3) with Tables 1 and 3: k_H and alpha_H
# regressions, valid 1-1000 GHz. Horizontal polarisation on a horizontal path.
# At 140/220/300 GHz: k = 1.55829/1.64304/1.62858, alpha = 0.65323/0.63569/0.62965.
# (v3 used an interpolated three-anchor approximation, about 20 % low in gamma_R.)
_P838_KH = ([-5.33980, -0.35351, -0.23789, -0.94158], [-0.10008, 1.26970, 0.86036, 0.64552],
            [1.13098, 0.45400, 0.15354, 0.16817], -0.18961, 0.71147)
_P838_AH = ([-0.14318, 0.29591, 0.32177, -5.37610, 16.1721], [1.82442, 0.77564, 0.63773, -0.96230, -3.29980],
            [-0.55187, 0.19822, 0.13164, 1.47828, 3.43990], 0.67849, -1.95537)


def p838_coefficients(f_ghz):
    """(k, alpha) of ITU-R P.838-3 for horizontal polarisation."""
    lf = np.log10(np.asarray(f_ghz, dtype=float))
    a, b, c, m, cc = _P838_KH
    logk = sum(a[j] * np.exp(-((lf - b[j]) / c[j]) ** 2) for j in range(4)) + m * lf + cc
    a, b, c, m, cc = _P838_AH
    alpha = sum(a[j] * np.exp(-((lf - b[j]) / c[j]) ** 2) for j in range(5)) + m * lf + cc
    return 10.0 ** logk, alpha


def rain_specific_attenuation_db_per_km(f_ghz, R_mmph):
    """gamma_R = k R^alpha [dB/km], ITU-R P.838-3 (horizontal polarisation)."""
    k, alpha = p838_coefficients(f_ghz)
    R = np.asarray(R_mmph, dtype=float)
    return k * np.where(R > 0, R, 0.0) ** alpha


def p530_effective_pathlength_km(d_km, R_mmph, f_ghz=100.0):
    """Distance factor of the classical ITU-R P.530 method (P.530-13 sec. 2.4.1),
    r = 1/(1 + d/d0), d0 = 35 exp(-0.015 R) km, R capped at 100 mm/h.
    P.530-13 evaluates it at the site R0.01 to obtain A0.01 (tested to at least
    40 GHz). Here it is EXTENDED to the instantaneous rain rate R(t) of the
    synthetic time series, which is a modelling choice of this work, not an
    ITU procedure. Returns effective path length [km]."""
    R = np.minimum(np.maximum(R_mmph, 1e-6), 100.0)
    d0 = 35.0 * np.exp(-0.015 * R)
    r = 1.0 / (1.0 + d_km / d0)
    return d_km * r


def p530_r_current(d_km, R001, f_ghz):
    """Distance factor of ITU-R P.530-19, Eq. (32):
    r = 1 / (0.477 d^0.633 R0.01^(0.073 alpha) f^0.123 - 10.579 (1 - exp(-0.024 d))),
    with d <= 30 km (60 km stated), R0.01 >= 3 mm/h, f >= 6 GHz; stated
    applicability at least to 175 GHz (220/300 GHz extrapolate). Annual-statistics
    factor evaluated at the site R0.01; used as a sensitivity, not the baseline."""
    f = max(f_ghz, 6.0); d = min(d_km, 30.0); R = max(R001, 3.0)
    alpha = float(p838_coefficients(f)[1])
    den = 0.477 * d ** 0.633 * R ** (0.073 * alpha) * f ** 0.123 - 10.579 * (1 - np.exp(-0.024 * d))
    return float(1.0 / den)


def p530_annual_rain_exceedance_pct(d_km, R001, f_ghz, A_db, lat_deg):
    """ITU-R P.530-19 sec. 2.4.1 annual prediction: A0.01 = gamma_R(R0.01) d r,
    A_p/A0.01 = C1 p^-(C2 + C3 log10 p) with C0 = 0.12 + 0.4 [log10(f/10)]^0.8
    (f >= 10 GHz), C1 = 0.07^C0 0.12^(1-C0), C2 = 0.855 C0 + 0.546 (1-C0),
    C3 = 0.139 C0 + 0.043 (1-C0). Returns p [%] at which A_p = A_db (bisection on
    log p over the method's range 0.001..1 %; NaN outside the fitted interval). The recommendation's frequency range ends at 175 GHz;
    use above it is an extrapolation. lat_deg is kept for interface clarity."""
    A001 = float(rain_specific_attenuation_db_per_km(f_ghz, R001)) * d_km * p530_r_current(d_km, R001, f_ghz)
    C0 = 0.12 + 0.4 * np.log10(f_ghz / 10.0) ** 0.8 if f_ghz >= 10 else 0.12
    C1 = 0.07 ** C0 * 0.12 ** (1 - C0); C2 = 0.855 * C0 + 0.546 * (1 - C0); C3 = 0.139 * C0 + 0.043 * (1 - C0)
    Ap = lambda p: A001 * C1 * p ** (-(C2 + C3 * np.log10(p)))
    lo, hi = np.log10(1e-3), np.log10(1.0)
    if A_db < Ap(10 ** hi): return float("nan")
    if A_db > Ap(10 ** lo): return float("nan")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if Ap(10 ** mid) >= A_db else (lo, mid)
    return 10 ** (0.5 * (lo + hi))


# Rain-rate climate: SCENARIO INPUTS. R0.01 values are intended to represent
# ITU-R P.837-8 site values; no map extraction (grid points, weights) is
# included in this package, so they are treated as assumed inputs. Within-rain
# intensity uses a lognormal (Moupfouma-type) law per ITU-R P.837 practice;
# the scale is set so the generated series reproduces the site R0.01 at the
# 0.01% exceedance point BY CONSTRUCTION. p_rain (fraction of time raining)
# is a climate input. Faithful first-order rain-rate model, not a campaign.
RAIN_CLIMATE = {
    #  name                 R0.01[mm/h]  p_rain   lat/lon (provenance)
    "Dubai (arid)":        dict(R001=19.8, p_rain=0.006, latlon=(25.20, 55.27)),
    "Kuala Lumpur (trop)": dict(R001=99.3, p_rain=0.110, latlon=(3.14, 101.69)),
    "Frankfurt (temp)":    dict(R001=28.0, p_rain=0.050, latlon=(50.11, 8.68)),
}


# Annual-mean surface temperature [deg C] and relative humidity [%] per site,
# from station climate normals (Dubai Intl. 1991-2020: 28.5 C, 59 %; Kuala
# Lumpur: about 27.5 C, 80 %; Frankfurt 1991-2020: 11.1 C, about 77 %).
# Water-vapour density follows from (2): 16.5, 21.2 and 7.8 g/m^3. These are
# representative values; site planning should use ITU-R P.836 maps.
CLIMATE_MET = {
    "Dubai (arid)":        (28.5, 59.0),
    "Kuala Lumpur (trop)": (27.5, 80.0),
    "Frankfurt (temp)":    (11.1, 77.0),
}


def _lognormal_rain_sampler(u, R001, p_rain, sigma_ln=1.30):
    """Within-rain instantaneous rate (mm/h) via lognormal inverse-CDF.

    The lognormal scale is fixed so that the rate exceeded at the conditional
    probability (0.0001 / p_rain) equals R001 -- i.e. the UNCONDITIONAL 0.01%
    point matches the ITU-R P.837 map value exactly (validated in __main__).
    u ~ Uniform(0,1) are within-rain quantiles.
    """
    from scipy.special import erfinv
    from math import sqrt, log
    q_cond = 1.0 - (0.0001 / max(p_rain, 1e-6))
    q_cond = min(max(q_cond, 0.90), 0.999990)
    z_q = sqrt(2.0) * float(erfinv(2.0 * q_cond - 1.0))   # N(0,1) quantile
    ln_m = log(R001) - sigma_ln * z_q                     # median so tail hits R001
    zz = np.sqrt(2.0) * erfinv(np.clip(2.0 * u - 1.0, -0.999999, 0.999999))
    return np.exp(ln_m + sigma_ln * zz)


# ==================================================================
# NEW MODULE 2 — time-correlated impairment processes
# ==================================================================
def blockage_series(n, dt, lam, tau, rng):
    """Alternating renewal (free/blocked) process, sampled EXACTLY on a time grid.

    Free durations ~ Exp(rate lam), blocked durations ~ Exp(mean tau). The
    process is generated in continuous time (stationary start: initial state
    drawn with P(blocked) = lam*tau/(1+lam*tau), first sojourn exponential by
    memorylessness) and the state is read at t_k = k*dt. Unlike rounding each
    sojourn up to whole steps, this keeps the blocked time fraction unbiased
    for any dt. Returns a boolean array (True = blocked) of length n.
    """
    if lam <= 0 or n <= 0:
        return np.zeros(max(n, 0), dtype=bool)
    T = n * dt
    pb = lam * tau / (1.0 + lam * tau)
    state0 = bool(rng.random() < pb)
    bounds = np.empty(0)
    t_end = 0.0
    while t_end <= T:
        m = int(1.2 * (T - t_end) * lam) + 16           # cycles (free+blocked pairs)
        free = rng.exponential(1.0 / lam, m)
        blkd = rng.exponential(tau, m)
        dur = np.empty(2 * m)
        if state0:            # sequence blocked, free, blocked, ...
            dur[0::2], dur[1::2] = blkd, free
        else:                 # sequence free, blocked, free, ...
            dur[0::2], dur[1::2] = free, blkd
        bounds = np.concatenate([bounds, t_end + np.cumsum(dur)])
        t_end = bounds[-1]
    tk = np.arange(n) * dt
    k = np.searchsorted(bounds, tk, side="right")        # sojourns completed before t_k
    return (k % 2 == 0) == state0


def sway_jitter_series(n, dt, sigma_fast_rad, sigma_sway_rad, tau_sway_s, rng):
    """Composite pointing-error angle [rad] time series.

    theta(t) = fast i.i.d. Gaussian (sigma_fast) + slow OU/AR(1) tower-sway
    (stationary std sigma_sway, correlation time tau_sway). The slow term is
    what makes sway persist near the misalignment margin for many steps,
    which is the coupling the i.i.d. model in v4 cannot represent.
    """
    from scipy.signal import lfilter
    fast = rng.normal(0.0, sigma_fast_rad, n)
    sway = np.zeros(n)
    if sigma_sway_rad > 0 and tau_sway_s > 0 and n > 0:
        a = np.exp(-dt / tau_sway_s)                     # AR(1) coefficient
        innov = sigma_sway_rad * np.sqrt(1 - a**2) * rng.normal(size=n)
        innov[0] = rng.normal(0.0, sigma_sway_rad)       # stationary start
        sway = lfilter([1.0], [1.0, -a], innov)
    return fast + sway


_RAIN_SCALE_CACHE = {}


def _calibrate_rain_scale(climate, sigma_ln=1.30, tau_rain_s=600.0):
    """Solve for a multiplicative scale on the lognormal so the REALIZED
    correlated+gated series reproduces ITU R0.01 at the 99.99th percentile.
    Cached per (climate, sigma, tau). Corrects the finite-correlation bias."""
    key = (climate, sigma_ln, tau_rain_s)
    if key in _RAIN_SCALE_CACHE:
        return _RAIN_SCALE_CACHE[key]
    target = RAIN_CLIMATE[climate]["R001"]
    rng = np.random.default_rng(2024)
    # generate one long reference series at unit scale
    R_unit = _raw_rain_series(2_000_000, 1.0, climate, rng, tau_rain_s, sigma_ln)
    r001_unit = np.percentile(R_unit, 99.99)
    scale = target / r001_unit if r001_unit > 0 else 1.0
    _RAIN_SCALE_CACHE[key] = scale
    return scale


def _raw_rain_series(n, dt, climate, rng, tau_rain_s, sigma_ln):
    """Uncalibrated rain series (unit scale) — internal."""
    cp = RAIN_CLIMATE[climate]
    p_rain, R001 = cp["p_rain"], cp["R001"]
    mean_wet = tau_rain_s
    mean_dry = tau_rain_s * (1 - p_rain) / max(p_rain, 1e-6)
    wet = np.zeros(n, dtype=bool)
    t = 0; state = rng.random() < p_rain
    while t < n:
        dur = rng.exponential(mean_wet if state else mean_dry)
        end = min(t + int(np.ceil(dur / dt)), n)
        wet[t:end] = state; t = end; state = not state
    from scipy.special import erf
    from scipy.signal import lfilter
    a = np.exp(-dt / tau_rain_s)
    innov = np.sqrt(1 - a**2) * rng.normal(size=n)
    xs = lfilter([1.0], [1.0, -a], innov)
    u = 0.5 * (1.0 + erf(xs / np.sqrt(2.0)))
    rate = _lognormal_rain_sampler(u, R001, p_rain, sigma_ln)
    return np.where(wet, rate, 0.0)


def wind_series(n, dt, rng, mean_wind=6.0, sigma_wind=4.0, tau_wind_s=1800.0):
    """Shared wind-speed [m/s] time series (AR(1)/OU), correlation time ~30 min.

    Wind is the common physical driver behind storm-correlated impairments:
    high wind brings both convective rain (fade) AND tower deflection (sway).
    Returns the wind-speed series and a normalized 'storminess' s in [0,1]
    used to modulate rain occurrence/intensity and sway amplitude.
    """
    from scipy.signal import lfilter
    a = np.exp(-dt / tau_wind_s)
    innov = sigma_wind * np.sqrt(1 - a**2) * rng.normal(size=n)
    w = np.clip(lfilter([1.0], [1.0, -a], innov) + mean_wind, 0.0, None)
    z = (w - mean_wind) / (sigma_wind + 1e-9)
    s = 1.0 / (1.0 + np.exp(-1.5 * z))
    return w, s


def coupled_rain_sway(n, dt, climate, rng, tau_rain_s, tau_sway_s,
                      sigma_fast_rad, sigma_sway_rad, sigma_ln=1.30,
                      mean_wind=6.0, sigma_wind=4.0, tau_wind_s=1800.0,
                      rain_wind_gain=1.0, sway_wind_gain=1.0, coupled=True):
    """Generate rain-rate and pointing-error jointly through a shared wind
    driver, so rain fades and sway excursions physically co-occur.

    coupled=True : one wind series modulates BOTH rain and sway -> genuine
                   temporal correlation between fade and misalignment.
    coupled=False: rain follows an INDEPENDENT wind draw while the sway
                   realization is unchanged -> correlation removed, marginals
                   preserved, sway held fixed for a paired comparison.

    Returns (R_mmph, theta_rad, wind, storminess).
    """
    from scipy.special import erf
    from scipy.signal import lfilter

    # Both wind series are always drawn, so the random stream (and hence the
    # sway realization) is identical in the coupled and decoupled cases. The
    # sway always follows wind A; rain follows wind A (coupled) or the
    # independent wind B (decoupled). A paired comparison then differs only in
    # whether the rain coincides with the sway-driving storms.
    w_a, s_a = wind_series(n, dt, rng, mean_wind, sigma_wind, tau_wind_s)
    r2 = np.random.default_rng(rng.integers(1 << 31))
    w_b, s_b = wind_series(n, dt, r2, mean_wind, sigma_wind, tau_wind_s)
    w_sway, s_sway = w_a, s_a
    w_rain, s_rain = (w_a, s_a) if coupled else (w_b, s_b)

    cp = RAIN_CLIMATE[climate]
    p_rain, R001 = cp["p_rain"], cp["R001"]
    # RAIN: always driven by the rain-side wind s_rain (onset + intensity),
    # identically in coupled and decoupled cases -> identical rain marginal.
    thr = np.quantile(s_rain, 1.0 - p_rain)         # top-p_rain storminess => wet
    wet = s_rain >= thr
    a = np.exp(-dt / tau_rain_s)
    innov = np.sqrt(1 - a**2) * rng.normal(size=n)
    xs = lfilter([1.0], [1.0, -a], innov)
    from scipy.special import erfinv as _erfinv
    storm_norm = np.sqrt(2.0) * _erfinv(np.clip(2.0 * s_rain - 1.0, -0.999, 0.999))
    xs = 0.5 * xs + 0.8 * storm_norm                # rain intensity tracks storm
    u = 0.5 * (1.0 + erf(xs / np.sqrt(2.0)))
    rate = _lognormal_rain_sampler(u, R001, p_rain, sigma_ln) * (1.0 + rain_wind_gain * s_rain)
    R = np.where(wet, rate, 0.0)

    # SWAY: always driven by the sway-side wind s_sway (amplitude scales w/ storm),
    # identically in both cases -> identical sway marginal. The ONLY difference
    # between coupled and decoupled is whether s_sway IS s_rain (set above).
    base_sway = sigma_sway_rad * (1.0 + sway_wind_gain * s_sway)
    fast = rng.normal(0.0, sigma_fast_rad, n)
    a2 = np.exp(-dt / tau_sway_s)
    slow = lfilter([1.0], [1.0, -a2], np.sqrt(1 - a2**2) * rng.normal(size=n))
    theta = fast + base_sway * slow
    return R, theta, w_rain, s_rain


def wet_rain_series(n, dt, climate, rng, tau_rain_s=600.0, sigma_ln=1.30):
    """Rain rate [mm/h] conditioned on the WET state: same time-correlated,
    R0.01-anchored lognormal as rain_rate_series, without the dry gating.
    Used by the rain-stratified Monte-Carlo (weight p_rain)."""
    from scipy.special import erf
    from scipy.signal import lfilter
    cp = RAIN_CLIMATE[climate]
    a = np.exp(-dt / tau_rain_s)
    innov = np.sqrt(1 - a**2) * rng.normal(size=n)
    innov[0] = rng.normal()
    xs = lfilter([1.0], [1.0, -a], innov)
    u = 0.5 * (1.0 + erf(xs / np.sqrt(2.0)))
    return _lognormal_rain_sampler(u, cp["R001"], cp["p_rain"], sigma_ln)


def rain_rate_series(n, dt, climate, rng, tau_rain_s=600.0, sigma_ln=1.30):
    """Time-correlated rain-rate [mm/h] series for a climate zone.

    Two-state wet/dry occupancy at fraction p_rain (renewal process, mean wet
    spell ~ tau_rain_s). Within wet periods the instantaneous rate is a
    time-correlated lognormal (AR(1) on the Gaussian driving the lognormal),
    with the scale anchored so the unconditional 0.01% rate = site R0.01
    (ITU-R P.837). Produces realistic multi-minute cellular fades, not i.i.d.
    """
    # Anchoring is exact by construction in _lognormal_rain_sampler (the
    # conditional tail is solved analytically to hit R0.01). No empirical
    # scale needed; see validate_rain_anchoring() for the correct large-sample
    # check that avoids the high-variance tail-percentile estimator.
    return _raw_rain_series(n, dt, climate, rng, tau_rain_s, sigma_ln)


def validate_rain_anchoring(climate, sigma_ln=1.30, n_iid=50_000_000):
    """Correct anchoring check: draw n_iid INDEPENDENT within-rain quantiles,
    form the unconditional rate (0 w.p. 1-p_rain), and read the 0.01% point.
    Uses independent samples (not the correlated series) so the tail estimator
    is low-variance. Returns (generated_R001, itu_R001)."""
    cp = RAIN_CLIMATE[climate]
    p_rain, R001 = cp["p_rain"], cp["R001"]
    rng = np.random.default_rng(7)
    # fraction p_rain are wet; among wet, uniform quantiles -> anchored sampler
    n_wet = int(n_iid * p_rain)
    u = rng.random(n_wet)
    wet_rates = _lognormal_rain_sampler(u, R001, p_rain, sigma_ln)
    full = np.zeros(n_iid); full[:n_wet] = wet_rates
    return float(np.percentile(full, 99.99)), R001


# ==================================================================
# COMPOSITE LINK — the joint engine
# ==================================================================
_AF_TABLE = {}


class CompositeLink:
    """Fixed P2P sub-THz link with jointly-evolving impairments."""

    def __init__(self, lb, f_hz, d_m, N_array=256, steer_deg=0.0,
                 symrate_hz=2.0e9, margin_target_snr_db=None, mod_snr_req_db=12.0,
                 climate="Dubai (arid)", RH_percent=None,
                 # blockage
                 lam_bl=0.10, tau_bl=1.0,
                 # misalignment
                 sigma_fast_urad=None, jitter_var_m2=0.02,
                 sigma_sway_mdeg=3.0, tau_sway_s=8.0,
                 # rain
                 enable_rain=True, tau_rain_s=600.0,
                 # switches for validation
                 enable_blockage=True, enable_sway=True,
                 # wind coupling (Option B): shared storm driver for rain+sway
                 wind_coupling=False, rain_wind_gain=1.5, sway_wind_gain=3.0,
                 mean_wind=6.0, sigma_wind=4.0, tau_wind_s=1800.0):
        self.lb = lb; self.f = f_hz; self.d = d_m; self.N = N_array
        self.symrate = symrate_hz
        self.ula = ULA(N_array, f_hz, steer_deg=steer_deg)
        self.climate = climate
        # Gaseous absorption at the site's annual-mean surface temperature and
        # relative humidity (CLIMATE_MET) unless RH_percent is given explicitly.
        T_site, RH_site = CLIMATE_MET.get(climate, (lb.T_C, 60.0))
        self.RH = RH_percent if RH_percent is not None else RH_site
        if RH_percent is None:
            import copy
            self.lb = copy.copy(lb); self.lb.T_C = T_site
        # SNR threshold that defines outage (required demod SNR incl. margin)
        self.snr_req = mod_snr_req_db if margin_target_snr_db is None else margin_target_snr_db
        # blockage params
        self.lam_bl, self.tau_bl = lam_bl, tau_bl
        # misalignment: fast jitter sigma from lateral variance if not given
        if sigma_fast_urad is not None:
            self.sigma_fast = sigma_fast_urad * 1e-6
        else:
            self.sigma_fast = np.sqrt(jitter_var_m2) / d_m      # rad, as in v4
        self.sigma_sway = np.deg2rad(sigma_sway_mdeg / 1000.0)  # mdeg -> rad
        self.tau_sway = tau_sway_s
        # rain
        self.enable_rain = enable_rain; self.tau_rain = tau_rain_s
        self.enable_blockage = enable_blockage; self.enable_sway = enable_sway
        self.wind_coupling = wind_coupling
        self.rain_wind_gain = rain_wind_gain; self.sway_wind_gain = sway_wind_gain
        self.mean_wind = mean_wind; self.sigma_wind = sigma_wind; self.tau_wind_s = tau_wind_s
        # blockage excess attenuation when blocked (dB) — heavy for sub-THz LoS
        self.block_excess_db = 30.0

    # ---- static reference SNR (gas only, boresight, no dynamics) ----
    def rain_fade_db(self, R_mmph):
        """Rain fade [dB] for instantaneous rain rate(s) R. One routine for the
        stationary statistics, the time series and the wet pool.
        p530_mode 'classical': P.838-3 gamma_R(R) x classical distance factor at R(t)
        (instantaneous extension of P.530-13, see p530_effective_pathlength_km);
        'current': gamma_R(R) x d x r of P.530-19 (32) at the site R0.01."""
        R = np.asarray(R_mmph, dtype=float); dk = self.d / 1000.0; fg = self.f / 1e9
        if getattr(self, "p530_mode", "classical") == "current":
            deff = dk * p530_r_current(dk, RAIN_CLIMATE[self.climate]["R001"], fg)
        else:
            deff = p530_effective_pathlength_km(dk, R, fg)
        return rain_specific_attenuation_db_per_km(fg, R) * deff

    def static_snr_db(self):
        return self.lb.snr_db(self.f, self.d, self.RH, B_hz=self.symrate)

    # ---- full time-series simulation ----
    def simulate(self, T_s=3600.0, dt=0.05, seed=0, return_components=False,
                 coupled_override=None, rain_mode=None):
        """rain_mode: None = natural wet/dry process; 'dry' = rain off;
        'wet' = rain conditioned on the wet state (for stratified Monte-Carlo)."""
        rng = np.random.default_rng(seed)
        n = int(round(T_s / dt))
        snr0 = self.static_snr_db()
        snr = np.full(n, snr0)
        comp = {}
        # (1) blockage (always independent — pedestrians/vehicles, not weather)
        if self.enable_blockage and self.lam_bl > 0:
            blk = blockage_series(n, dt, self.lam_bl, self.tau_bl, rng)
            # Per-EVENT depth: obstructions vary from grazing to full. Depth is
            # lognormal with median block_excess_db and log-sigma block_sigma_ln
            # (0 => constant depth, legacy behavior), constant within an event.
            sig_ln = getattr(self, "block_sigma_ln", 0.6)
            if sig_ln > 0:
                edges = np.diff(blk.astype(int), prepend=0)
                event_id = np.cumsum(edges == 1)          # label blocked events
                n_ev = int(event_id.max()) + 1
                depths = np.clip(self.block_excess_db *
                                 np.exp(sig_ln * rng.normal(size=n_ev)), 1.0, getattr(self, "block_cap_db", 35.0))
                depth_series = depths[event_id]
            else:
                depth_series = self.block_excess_db
            snr = snr - np.where(blk, depth_series, 0.0)
            comp["blocked"] = blk
            comp["block_depth_db"] = np.where(blk, depth_series, 0.0)

        # (2+3) misalignment + rain
        use_wind = self.wind_coupling and self.enable_sway and self.enable_rain
        if use_wind:
            cpl = self.wind_coupling if coupled_override is None else coupled_override
            R, theta, wind, storm = coupled_rain_sway(
                n, dt, self.climate, rng, self.tau_rain, self.tau_sway,
                self.sigma_fast, self.sigma_sway, mean_wind=self.mean_wind,
                sigma_wind=self.sigma_wind, tau_wind_s=self.tau_wind_s,
                rain_wind_gain=self.rain_wind_gain, sway_wind_gain=self.sway_wind_gain,
                coupled=cpl)
            gl = self.ula.gain_loss_db(theta, self.f)
            snr = snr + gl
            d_km = self.d / 1000.0
            rain_db = self.rain_fade_db(R)
            snr = snr - rain_db
            comp["theta_rad"] = theta; comp["gain_loss_db"] = gl
            comp["rain_mmph"] = R; comp["rain_db"] = rain_db
            comp["wind"] = wind; comp["storminess"] = storm
        else:
            # independent paths (original behaviour)
            if self.enable_sway:
                theta = sway_jitter_series(n, dt, self.sigma_fast,
                                           self.sigma_sway, self.tau_sway, rng)
                gl = self._gain_loss_lookup(theta)
                snr = snr + gl
                comp["theta_rad"] = theta; comp["gain_loss_db"] = gl
            if self.enable_rain and rain_mode != 'dry':
                if rain_mode == 'wet':
                    R = wet_rain_series(n, dt, self.climate, rng, self.tau_rain)
                else:
                    R = rain_rate_series(n, dt, self.climate, rng, self.tau_rain)
                d_km = self.d / 1000.0
                rain_db = self.rain_fade_db(R)
                snr = snr - rain_db
                comp["rain_mmph"] = R; comp["rain_db"] = rain_db

        margin = snr - self.snr_req
        if return_components:
            comp["snr_db"] = snr; comp["margin_db"] = margin
            return margin, comp
        return margin

    def _gain_loss_lookup(self, theta, n_grid=400_001):
        """Array-pattern loss by linear interpolation on a dense angle grid
        (spacing < 1e-5 of the half-power beamwidth); identical to direct
        evaluation to well below 0.001 dB, and ~100x faster for long series."""
        tmax = float(np.max(np.abs(theta))) * 1.0001 + 1e-12
        key = (round(tmax, 12), n_grid)
        if getattr(self, "_glk", None) != key:
            self._glg = np.linspace(-tmax, tmax, n_grid)
            self._glv = self.ula.gain_loss_db(self._glg, self.f)
            self._glk = key
        return np.interp(theta, self._glg, self._glv)

    # ------------------------------------------------------------------
    # Exact stationary (annual) statistics for INDEPENDENT impairments.
    # The total loss L = L_b + L_s + L_r has the distribution of the sum of
    # three independent marginals; its pmf is obtained by convolving the
    # marginals on a fine dB grid. No rare-event sampling is involved, so
    # arid-climate rain (0.6% of time, ~1 storm/day) is represented exactly.
    # ------------------------------------------------------------------
    def loss_pmfs(self, h=0.01, Lmax=90.0, K=200_000):
        if self.wind_coupling:
            raise ValueError("independent-impairment statistics are invalid for a wind-coupled "
                             "link; use the chronological simulate() instead")
        from scipy.special import ndtri
        nb = int(round(Lmax / h)) + 1
        # Quantile nodes on a partition of (0,1): uniform in the body, log-spaced
        # in both tails down to 1e-13, so tail probabilities are resolved far
        # below 1/K (no staircase at 1e-6 levels). Each node carries its cell width.
        tail = np.logspace(-13, -3, K // 4)
        e = np.unique(np.concatenate(([0.0], tail, np.linspace(1e-3, 1 - 1e-3, K), 1 - tail[::-1], [1.0])))
        u = 0.5 * (e[1:] + e[:-1]); wu = np.diff(e)
        def hist(vals, w):
            idx = np.minimum(np.ceil(np.asarray(vals) / h - 1e-9).astype(np.int64), nb)   # nb = overflow
            return np.bincount(np.clip(idx, 0, nb), weights=wu * w, minlength=nb + 1)
        out = {}
        # blockage
        pb = (self.lam_bl * self.tau_bl / (1 + self.lam_bl * self.tau_bl)) if (self.enable_blockage and self.lam_bl > 0) else 0.0
        p = np.zeros(nb + 1); p[0] = 1 - pb
        if pb > 0:
            sig_ln = getattr(self, "block_sigma_ln", 0.6)
            depth = np.clip(self.block_excess_db * np.exp(sig_ln * ndtri(u)), 1.0, getattr(self, "block_cap_db", 35.0)) if sig_ln > 0 \
                else np.full(u.size, self.block_excess_db)
            p += hist(depth, pb)
        out["block"] = p
        # misalignment (stationary Gaussian angle: fast jitter + OU sway)
        p = np.zeros(nb + 1); p[0] = 1.0
        if self.enable_sway:
            sig = float(np.hypot(self.sigma_fast, self.sigma_sway))
            th = sig * ndtri(u)
            key = (self.N, float(self.f), self.ula.d, self.ula.steer)
            if key not in _AF_TABLE:                      # dense angle table, cached per array/band
                g = np.linspace(-0.05, 0.05, 1_000_001)
                _AF_TABLE[key] = (g, self.ula.gain_loss_db(g, self.f))
            g, v = _AF_TABLE[key]
            inside = np.abs(th) < 0.05
            Ls = np.empty_like(th)
            Ls[inside] = -np.interp(th[inside], g, v)
            if (~inside).any(): Ls[~inside] = -self.ula.gain_loss_db(th[~inside], self.f)
            p = hist(np.maximum(Ls, 0.0), 1.0)
        out["sway"] = p
        # rain (dry w.p. 1-p_rain; R0.01-anchored lognormal when wet)
        p = np.zeros(nb + 1); p[0] = 1.0
        if self.enable_rain:
            cp = RAIN_CLIMATE[self.climate]; pr = cp["p_rain"]
            R = _lognormal_rain_sampler(u, cp["R001"], pr)
            A = self.rain_fade_db(R)
            p = np.zeros(nb + 1); p[0] = 1 - pr
            p += hist(A, pr)
        out["rain"] = p
        return out, h

    def total_loss_pmf(self, parts=("block", "sway", "rain"), **kw):
        from scipy.signal import fftconvolve
        pm, h = self.loss_pmfs(**kw)
        nb = pm["block"].size - 1
        tot = None
        for k in parts:                      # losses are >= 0: P(L<=x), x<Lmax, needs only in-range mass
            q = pm[k][:nb]
            tot = q.copy() if tot is None else np.clip(fftconvolve(tot, q)[:nb], 0, None)
        return tot, h

    def loss_cdf_exact(self, x_db, parts=("block", "sway", "rain"), **kw):
        """P(L <= x) for the summed loss of the given impairments."""
        pmf, h = self.total_loss_pmf(parts, **kw)
        c = np.cumsum(pmf)
        idx = np.floor(np.asarray(x_db, float) / h + 1e-9).astype(int)
        res = np.where(idx < 0, 0.0, c[np.clip(idx, 0, c.size - 1)])
        return res if np.ndim(x_db) else float(res)

    def static_margin_db(self):
        return self.static_snr_db() - self.snr_req

    def availability_exact(self, parts=("block", "sway", "rain"), **kw):
        return self.loss_cdf_exact(self.static_margin_db(), parts, **kw)

    def wet_rain_pool(self, n=4_000_000, dt_r=60.0, seed=4242):
        """Wet-conditioned rain attenuation [dB] from a long rain-only run.
        Rain decorrelates over ~600 s, so a 60 s step loses nothing while
        giving ~4e5 independent storm intervals (a 2e5 s, 0.1 s run gives ~330)."""
        R = wet_rain_series(n, dt_r, self.climate, np.random.default_rng(seed))
        return self.rain_fade_db(R)

    def simulate_stratified(self, T_s=200_000.0, dt=0.1, seed=0, return_components=False):
        """Rain-stratified Monte-Carlo. Dry stratum: time series without rain.
        Wet stratum: a second rain-free time series whose samples are paired at
        random with wet-conditioned rain fades from wet_rain_pool(); the three
        impairments are independent, so this pairing preserves the joint
        stationary distribution. Estimators weight the strata by (1-p_rain, p_rain).
        Returns margin arrays (dry, wet) and p_rain."""
        if self.wind_coupling:
            raise ValueError("independent-impairment statistics are invalid for a wind-coupled "
                             "link; use the chronological simulate() instead")
        pr = RAIN_CLIMATE[self.climate]["p_rain"] if self.enable_rain else 0.0
        dry = self.simulate(T_s, dt, seed, False, rain_mode='dry')
        wet = None
        if pr > 0:
            base = self.simulate(T_s, dt, seed + 7919, False, rain_mode='dry')
            pool = self.wet_rain_pool(seed=seed + 4242)
            wet = base - pool[np.random.default_rng(seed + 1).integers(0, pool.size, base.size)]
        return dry, wet, pr

    def availability_stratified(self, T_s=200_000.0, dt=0.1, seed=0):
        dry, wet, pr = self.simulate_stratified(T_s, dt, seed)
        a = float(np.mean(dry >= 0))
        return a if wet is None else (1 - pr) * a + pr * float(np.mean(wet >= 0))

    def availability(self, T_s=3600.0, dt=0.05, seed=0):
        margin = self.simulate(T_s, dt, seed)
        return float(np.mean(margin >= 0.0))

    def outage_cdf(self, T_s=3600.0, dt=0.05, seed=0, grid_db=None):
        """Composite margin CDF: P(margin <= x). Availability at tier x is
        1 - CDF(0) shifted; the fade margin needed for a target outage p is
        the (p)-quantile of -margin. Returns (grid, cdf)."""
        margin = self.simulate(T_s, dt, seed)
        if grid_db is None:
            grid_db = np.linspace(margin.min() - 1, margin.max() + 1, 400)
        cdf = np.array([np.mean(margin <= x) for x in grid_db])
        return grid_db, cdf

    def required_fade_margin_db(self, avail_target, T_s=3600.0, dt=0.05, seed=0):
        """Fade margin [dB] that must be ADDED so that availability meets the
        target. = the (1 - avail_target) upper quantile of the SNR deficit
        below the requirement, i.e. how much extra link margin closes the gap.
        """
        margin = self.simulate(T_s, dt, seed)
        deficit = -margin                       # >0 where in outage
        q = 100.0 * avail_target
        return float(np.percentile(deficit, q))


# ==================================================================
# VALIDATION
# ==================================================================
if __name__ == "__main__":
    print("=" * 64)
    print("VALIDATION — composite engine sanity limits")
    print("=" * 64)
    lb = LinkBudget(Gt_dbi=40, Gr_dbi=25, NF_db=10)
    f, d, N = 140e9, 200.0, 256
    sr = 2e9

    # ---- Limit A: all impairments OFF -> deterministic on static margin ----
    link = CompositeLink(lb, f, d, N_array=N, symrate_hz=sr,
                         mod_snr_req_db=12.0, climate="Dubai (arid)",
                         enable_blockage=False, enable_sway=False, enable_rain=False)
    snr0 = link.static_snr_db()
    av = link.availability(T_s=200, dt=0.05, seed=1)
    print(f"\n[A] impairments OFF: static SNR = {snr0:6.2f} dB, "
          f"req = 12 dB -> margin {'>' if snr0>12 else '<'} 0, "
          f"availability = {av:.3f}  (expect {1.0 if snr0>12 else 0.0})")

    # ---- Limit B: only Bernoulli-like blockage -> blocked fraction = p_block
    lam, tau = 0.20, 0.40
    link_b = CompositeLink(lb, f, d, N_array=N, symrate_hz=sr, mod_snr_req_db=-100.0,
                           lam_bl=lam, tau_bl=tau,
                           enable_blockage=True, enable_sway=False, enable_rain=False)
    # margin req set very low so ONLY a blockage (30 dB hit) can cause outage;
    # but with req=-100 even blocked stays up -> instead measure blocked fraction directly
    _, comp = link_b.simulate(T_s=20000, dt=0.02, seed=3, return_components=True)
    frac_blocked = np.mean(comp["blocked"])
    p_block = lam * tau / (1.0 + lam * tau)
    print(f"[B] blockage renewal: measured blocked fraction = {frac_blocked:.4f}, "
          f"analytic p_block = {p_block:.4f}  (match => renewal is correct)")

    # ---- Limit C: rain OFF, gas ON -> matches LinkBudget.snr_db exactly ----
    T_c, RH_c = CLIMATE_MET["Dubai (arid)"]
    snr_lb = LinkBudget(Gt_dbi=40, Gr_dbi=25, NF_db=10, T_C=T_c).snr_db(f, d, RH_c, B_hz=sr)
    snr0_dubai = CompositeLink(lb, f, d, N_array=N, symrate_hz=sr, climate="Dubai (arid)",
                               enable_blockage=False, enable_sway=False,
                               enable_rain=False).static_snr_db()
    print(f"[C] gas-only base SNR from engine = {snr0_dubai:.4f} dB, "
          f"from LinkBudget at the site T, RH = {snr_lb:.4f} dB  (identical => physics reused)")

    # ---- Limit D: rain model reproduces ITU-R P.837 R0.01 (large-sample) ----
    print("\n[D] RAIN ANCHORING — model 0.01% rate vs ITU-R P.837 R0.01:")
    for cz in ("Dubai (arid)", "Kuala Lumpur (trop)", "Frankfurt (temp)"):
        r001_gen, r001_itu = validate_rain_anchoring(cz)
        err = 100 * (r001_gen - r001_itu) / r001_itu
        print(f"    {cz:20s} model {r001_gen:6.1f} mm/h  |  ITU {r001_itu:6.1f} "
              f"mm/h  |  err {err:+4.1f}%")

    # ---- Demonstration: full joint run, and the INTERACTION test ----
    print("\n" + "=" * 64)
    print("INTERACTION TEST — is joint outage > sum of marginals?")
    print("=" * 64)
    common = dict(lb=lb, f_hz=f, d_m=d, N_array=N, symrate_hz=sr,
                  mod_snr_req_db=12.0, climate="Dubai (arid)",
                  lam_bl=0.05, tau_bl=1.0, sigma_sway_mdeg=4.0, tau_sway_s=8.0)
    T, DT, SEED = 6000, 0.05, 11

    def outage(**over):
        kw = dict(common); kw.update(over)
        L = CompositeLink(**kw)
        return 1.0 - L.availability(T_s=T, dt=DT, seed=SEED)

    o_block = outage(enable_blockage=True, enable_sway=False, enable_rain=False)
    o_sway = outage(enable_blockage=False, enable_sway=True, enable_rain=False)
    o_rain = outage(enable_blockage=False, enable_sway=False, enable_rain=True)
    o_joint = outage(enable_blockage=True, enable_sway=True, enable_rain=True)
    o_sum = o_block + o_sway + o_rain
    print(f"  outage | blockage only     : {o_block:.4e}")
    print(f"  outage | misalignment only : {o_sway:.4e}")
    print(f"  outage | rain only         : {o_rain:.4e}")
    print(f"  outage | SUM of marginals  : {o_sum:.4e}")
    print(f"  outage | JOINT (coupled)   : {o_joint:.4e}")
    ratio = o_joint / o_sum if o_sum > 0 else float('nan')
    print(f"  joint / sum ratio          : {ratio:.3f}")
    print("  (ratio != 1 => impairments interact; this is the Proposal-1 claim)")

    # ---- Required-fade-margin design point ----
    print("\n" + "=" * 64)
    print("DESIGN OUTPUT — required fade margin vs availability tier")
    print("=" * 64)
    Lj = CompositeLink(**common)
    for tier in (0.99, 0.999, 0.9999):
        fm = Lj.required_fade_margin_db(tier, T_s=T, dt=DT, seed=SEED)
        print(f"  availability {tier*100:7.3f}%  ->  required fade margin ~ {fm:5.1f} dB")
    print("\nEngine OK.")

"""Numerical verification of M. Shehata's misalignment report (tasks 6.1-6.4).
Gaussian beam, per-axis std sigma_z; aperture: diamond |x|+|y|<=a (diagonal horn) or disk radius a_c."""
import numpy as np, json
from scipy import integrate, special, stats
rng = np.random.default_rng(1)
sz = 1.0
def dens(x, y, xc, yc): return np.exp(-((x - xc)**2 + (y - yc)**2) / (2 * sz**2)) / (2 * np.pi * sz**2)
def num_diamond(a, xc, yc):   # integrate over |x|+|y|<=a
    f = lambda y, x: dens(x, y, xc, yc)
    return integrate.dblquad(f, -a, a, lambda x: -(a - abs(x)), lambda x: a - abs(x), epsabs=1e-13, epsrel=1e-10)[0]
def exact_diamond(a, xc, yc):  # report eq. (3)
    e = special.erf
    return 0.25 * (e((a - xc - yc) / (2 * sz)) - e((-a - xc - yc) / (2 * sz))) * (e((a + xc - yc) / (2 * sz)) - e((-a + xc - yc) / (2 * sz)))
def num_disk(ac, xc, yc):
    f = lambda r, t: dens(r * np.cos(t), r * np.sin(t), xc, yc) * r
    return integrate.dblquad(f, 0, 2 * np.pi, 0, ac, epsabs=1e-13, epsrel=1e-10)[0]
def exact_disk(ac, xc, yc):    # report eq. (11): noncentral chi-square CDF, 2 dof, nc = rc^2/sz^2
    rc2 = xc**2 + yc**2
    return stats.ncx2.cdf(ac**2 / sz**2, 2, rc2 / sz**2) if rc2 > 0 else stats.chi2.cdf(ac**2 / sz**2, 2)
out = {}
err = []
for a in (0.05, 0.2, 0.5, 1.0, 2.0):
    for xc, yc in ((0, 0), (0.3, -0.2), (1.0, 0.5), (2.0, 1.5)):
        err.append(abs(num_diamond(a, xc, yc) - exact_diamond(a, xc, yc)) / num_diamond(a, xc, yc))
out["eq3_vs_2D_max_rel_err"] = max(err)
err = []
for ac in (0.05, 0.2, 0.5, 1.0, 2.0):
    for xc, yc in ((0, 0), (0.3, -0.2), (1.0, 0.5), (2.0, 1.5)):
        err.append(abs(num_disk(ac, xc, yc) - exact_disk(ac, xc, yc)) / num_disk(ac, xc, yc))
out["eq11_vs_2D_max_rel_err"] = max(err)
# small-aperture approximation (4)/(15) vs exact normalized-at-offset capture, r up to 3 sigma_z
def gmax_sq(a): return a**2 / (np.pi * sz**2 * special.erf(a / (2 * sz))**2)
def gmax_ci(ac): x = ac**2 / (2 * sz**2); return x / (1 - np.exp(-x))
appx = {}
for ratio in (0.01, 0.05, 0.1, 0.3, 0.5, 1.0):
    es, ec, eu = [], [], []
    for r in np.linspace(0, 3, 13):
        xc, yc = r / np.sqrt(2), r / np.sqrt(2)
        Gs = exact_diamond(ratio, xc, yc) / exact_diamond(ratio, 0, 0); As = gmax_sq(ratio) * np.exp(-r**2 / 2)
        Gc = exact_disk(ratio, xc, yc) / exact_disk(ratio, 0, 0); Ac = gmax_ci(ratio) * np.exp(-r**2 / 2)
        es.append(abs(As - Gs) / Gs); ec.append(abs(Ac - Gc) / Gc); eu.append(abs(np.exp(-r**2 / 2) - Gc) / Gc)
    appx[str(ratio)] = dict(gmax_sq=gmax_sq(ratio), gmax_circ=gmax_ci(ratio), max_rel_err_sq=max(es), max_rel_err_circ=max(ec), max_rel_err_circ_unit_peak=max(eu))
out["small_aperture"] = appx
# fading PDF: MC vs power law, KS test
ks = {}
for beta in (31.6, 7.9, 2.0):
    sr = sz / np.sqrt(beta); xc = rng.normal(0, sr, 2_000_000); yc = rng.normal(0, sr, 2_000_000)
    g = np.exp(-(xc**2 + yc**2) / (2 * sz**2))          # g_max = 1 (normalized)
    ks[str(beta)] = float(stats.kstest(g, lambda t: np.clip(t, 0, 1)**beta).pvalue)
out["fading_pdf_KS_pvalues"] = ks
# closed-form average BER vs quadrature; P1 convention Pb = (A/2) erfc(B sqrt(C g gamma))
def ber_closed(A, B, C, beta, gm, gb):
    u = B * np.sqrt(C * gm * gb)
    return A / (2 * gm**beta * (B**2 * C * gb)**beta) * (u**(2 * beta) * special.erfc(u) + special.gammainc(beta + 0.5, u**2) * special.gamma(beta + 0.5) / np.sqrt(np.pi))
def ber_quad(A, B, C, beta, gm, gb):
    f = lambda g: 0.5 * A * special.erfc(B * np.sqrt(C * g * gb)) * beta * g**(beta - 1) / gm**beta
    return integrate.quad(f, 0, gm, epsabs=0, epsrel=1e-12, limit=400)[0]
mx = 0
for A, B, C in ((1, 1, 0.5), (1, 1, 1), (2 / 2, np.sin(np.pi / 4), 2), (4 / 4 * (1 - 1 / 4), np.sqrt(3 * 4 / (2 * 15)), 1)):
    for beta in (0.5, 2.0, 7.9, 31.6):
        for gm in (1.0, 1.0025, 1.2):
            for gbdb in (0, 5, 10, 20, 30):
                gb = 10**(gbdb / 10); q = ber_quad(A, B, C, beta, gm, gb)
                if q > 1e-300: mx = max(mx, abs(ber_closed(A, B, C, beta, gm, gb) - q) / q)
out["eq30_closed_vs_quadrature_max_rel_err"] = mx
# operating regime: aperture-to-footprint ratio for a 40 dBi horn
lam = 3e8 / 300e9; G = 10**4; eta = 0.6; D = lam / np.pi * np.sqrt(G / eta); ac = D / 2
th3 = np.deg2rad(0.40)
reg = {}
for d in (50, 100, 300, 700):
    w = d * th3 / 1.177; s = w / 2; x = ac**2 / (2 * s**2)
    reg[str(d)] = dict(ac_over_sigma=ac / s, gmax_circ=x / (1 - np.exp(-x)))
out["regime_300GHz_40dBi"] = dict(aperture_diameter_m=D, per_distance=reg)
json.dump(out, open("misalignment_verification.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))

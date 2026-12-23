"""Regenerate Figs. 1, 2, 3, 6, 7, 8, 9, 10 and Table 6.
Usage: python3 figs_v7.py OUT [full|quick] [elements]
  elements = 56 (default): 1.8 deg beam, consistent with 40 dBi; 256: 0.40 deg narrow beam.
Curves: exact stationary (annual) statistics, i.e. the distribution of the summed
loss of the three independent impairments obtained by convolving their marginals.
Markers: rain-stratified time-series Monte-Carlo (dry run + wet-conditioned run,
weighted by the ITU-R P.837 wet fraction), with the exact blockage sampler.
Rain varies on a 600 s time scale, so a 2e5 s wet run holds only ~330
independent storms. The wet-stratum rain samples are therefore drawn from a
separate long rain-only run (4e6 samples at 60 s, ~4e5 storm correlation
times) and paired at random with the 0.1 s blockage/misalignment samples;
the three processes are independent, so the pairing leaves the joint
stationary distribution unchanged."""
import os, sys, csv, time, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from subthz_composite import (CompositeLink, LinkBudget, RAIN_CLIMATE,
                              rain_specific_attenuation_db_per_km, wet_rain_series,
                              p530_effective_pathlength_km, p530_annual_rain_exceedance_pct)

OUT = sys.argv[1] if len(sys.argv) > 1 else "p1_out"
QUICK = len(sys.argv) > 2 and sys.argv[2] == "quick"
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
def log(m): print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)
NUM = {}                                     # numbers quoted in the paper

BANDS = [140e9, 220e9, 300e9]
BLBL = {140e9: "140 GHz", 220e9: "220 GHz", 300e9: "300 GHz"}
BCOL = {140e9: "#2E75B6", 220e9: "#ED7D31", 300e9: "#C00000"}
BMRK = {140e9: "o", 220e9: "s", 300e9: "^"}
CLIM = ["Dubai (arid)", "Kuala Lumpur (trop)", "Frankfurt (temp)"]
CCOL = {"Dubai (arid)": "#C00000", "Kuala Lumpur (trop)": "#2E75B6", "Frankfurt (temp)": "#70AD47"}
CMRK = {"Dubai (arid)": "o", "Kuala Lumpur (trop)": "s", "Frankfurt (temp)": "^"}
IMP = dict(lam_bl=0.01, tau_bl=0.5, sigma_sway_mdeg=30.0, tau_sway_s=8.0, jitter_var_m2=0.02)
REQ = 8.0
NA = int(sys.argv[3]) if len(sys.argv) > 3 else 56     # array elements per side (56: HPBW 1.81 deg; 256: 0.40 deg)
T_MC = 60_000.0 if QUICK else 200_000.0
DT = 0.1

def lb(): return LinkBudget(Pt_dbm=5, Gt_dbi=40, Gr_dbi=40, B_hz=2e9, NF_db=10)
def mk(f, d, clim="Dubai (arid)", req=REQ, p530_mode="classical", depth=(8.0, 0.6, 35.0), **ov):
    kw = dict(IMP); kw.update(ov)
    L = CompositeLink(lb(), f, d, N_array=NA, symrate_hz=2e9, climate=clim, mod_snr_req_db=req,
                      enable_blockage=True, enable_sway=True, enable_rain=True, **kw)
    L.block_excess_db, L.block_sigma_ln, L.block_cap_db = depth; L.p530_mode = p530_mode
    return L

_POOL = {}
def rain_pool(L, n=4_000_000, dt_r=60.0, seed=4242):
    """Wet-conditioned rain attenuation samples from a long rain-only run."""
    key = (L.f, L.d, L.climate, getattr(L, "p530_mode", "classical"))
    if key not in _POOL:
        R = wet_rain_series(n, dt_r, L.climate, np.random.default_rng(seed))
        _POOL[key] = L.rain_fade_db(R)
    return _POOL[key]

def strat_losses(L, seed, T=None):
    """Stratified MC: per-impairment and total losses for dry and wet strata."""
    out = {}
    for tag, mode, sd in (("dry", "dry", seed), ("wet", "wet", seed + 7919)):
        _, c = L.simulate(T or T_MC, DT, sd, return_components=True, rain_mode="dry")
        n = c["margin_db"].size
        lb_ = c.get("block_depth_db", np.zeros(n))
        ls_ = -c.get("gain_loss_db", np.zeros(n))
        if tag == "wet":
            pool = rain_pool(L)
            pair_rng = np.random.default_rng(np.random.SeedSequence([sd, 1]))
            lr_ = pool[pair_rng.integers(0, pool.size, n)]
        else:
            lr_ = np.zeros(n)
        out[tag] = dict(block=lb_, sway=ls_, rain=lr_, total=lb_ + ls_ + lr_)
        if tag == "wet":                       # rain-only statistic from the full pool
            out[tag]["rain_pool"] = rain_pool(L)
    return out, RAIN_CLIMATE[L.climate]["p_rain"]
def strat_prob(S, pr, key, fn):
    wk = "rain_pool" if key == "rain" else key
    return (1 - pr) * np.mean(fn(S["dry"][key])) + pr * np.mean(fn(S["wet"][wk]))

# ---------------------------------------------------------------- Figs 1-2
# With a narrow beam availability is not monotone in distance: at short range the
# lateral mast jitter maps to a large pointing angle, so availability rises with
# distance, peaks, then falls. The range search therefore locates the peak first and
# bisects only on the falling side; a tier above the peak is "not reachable".
DGRID = np.array([30, 40, 50, 60, 70, 80, 90, 100, 120, 140, 170, 200, 250, 300], float)
def avail_fn(f, clim, parts=("block", "sway", "rain"), mode="classical", **ov):
    return lambda d: mk(f, d, clim, p530_mode=mode, **ov).availability_exact(parts=parts)
def peak(A):
    a = np.array([A(d) for d in DGRID]); k = int(np.argmax(a))
    lo, hi = DGRID[max(k - 1, 0)], DGRID[min(k + 1, DGRID.size - 1)]
    for _ in range(12):                                   # golden-section refinement
        m1, m2 = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        if A(m1) >= A(m2): hi = m2
        else: lo = m1
    d = 0.5 * (lo + hi); return d, A(d)
def min_range(f, clim, tier, parts=("block", "sway", "rain"), mode="classical", it=22, **ov):
    """Lower crossing on the rising side of the availability peak; None if the
    tier is missed, or if it already holds at the smallest tested distance (30 m)."""
    A = avail_fn(f, clim, parts, mode, **ov); dpk, apk = peak(A)
    lo, hi = DGRID[0], dpk
    if apk < tier or A(lo) >= tier: return None
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if A(mid) >= tier else (mid, hi)
    return 0.5 * (lo + hi)
def max_range(f, clim, tier, parts=("block", "sway", "rain"), mode="classical", hi=6000.0, it=26, **ov):
    A = avail_fn(f, clim, parts, mode, **ov); dpk, apk = peak(A)
    if apk < tier: return None
    lo = dpk
    if A(hi) >= tier: return hi
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if A(mid) >= tier else (lo, mid)
    return 0.5 * (lo + hi)
rnd = lambda v: None if v is None else round(v)

TIERS = [0.99, 0.995, 0.999, 0.9999, 0.99999]; TLBL = ["99%", "99.5%", "99.9%", "99.99%", "99.999%"]
x = np.arange(len(TIERS)); bw = 0.25
NUM["peak_avail"] = {}
for f in BANDS:
    dpk, apk = peak(avail_fn(f, "Dubai (arid)")); NUM["peak_avail"][f"{BLBL[f]} Dubai (arid)"] = [round(dpk), 100 * apk]
for cz in CLIM[1:]:
    dpk, apk = peak(avail_fn(300e9, cz)); NUM["peak_avail"][f"300 GHz {cz}"] = [round(dpk), 100 * apk]
log(f"peak single-link availability (d, %) {NUM['peak_avail']}")

def bar_panel(ax, series, colors, labels, lower=None):
    for k, key in enumerate(series):
        vals = series[key]
        h = [0 if v is None else v for v in vals]
        bars = ax.bar(x + (k - 1) * bw, h, bw, color=colors[key], label=labels[key])
        for xi, v in zip(x + (k - 1) * bw, vals):
            if v is None:
                ax.text(xi, 15, "not\nreachable", ha="center", va="bottom", fontsize=6.5, color=colors[key], rotation=90)
            else:
                j = int(round(xi - (k - 1) * bw))
                lo_ = lower[key][j] if (lower and j >= 3) else None   # interval shown for the highest tiers
                txt = f"{lo_:.0f}–{v:.0f}" if lo_ is not None else f"{v:.0f}"
                ax.text(xi, v, txt, ha="center", va="bottom", fontsize=7.5 if lo_ is None else 7)
    ax.set_xticks(x); ax.set_xticklabels(TLBL)
    ax.set_xlabel("Availability tier"); ax.set_ylabel("Maximum link range (m)")
    ax.legend(fontsize=9); ax.grid(alpha=.3, axis="y")

mr_b = {f: [max_range(f, "Dubai (arid)", t) for t in TIERS] for f in BANDS}
NUM["fig1"] = {BLBL[f]: [rnd(v) for v in mr_b[f]] for f in BANDS}
NUM["fig1_lower"] = {BLBL[f]: [rnd(min_range(f, "Dubai (arid)", t)) for t in TIERS] for f in BANDS}
log(f"fig1 lower roots {NUM['fig1_lower']}")
log(f"fig1 {NUM['fig1']}")
fig, ax = plt.subplots(figsize=(8, 5))
bar_panel(ax, mr_b, BCOL, BLBL, lower={f: NUM["fig1_lower"][BLBL[f]] for f in BANDS})
ceil_txt = "Peak availability:\n" + "\n".join(
    "{}: {:.4f}% at {} m".format(BLBL[f], NUM['peak_avail'][BLBL[f] + ' Dubai (arid)'][1], NUM['peak_avail'][BLBL[f] + ' Dubai (arid)'][0]) for f in BANDS)
ax.text(2.55, 0.42 * max(v for v in mr_b[BANDS[0]] if v), ceil_txt, fontsize=8, va="bottom",
        bbox=dict(boxstyle="round", fc="white", ec="0.7"))
ax.set_title("Single-link range vs availability tier per band, Dubai scenario\n"
             "(+5 dBm, 40/40 dBi, 2 GHz, NF 10 dB; bars: outer crossing, nearest m)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_p1a_maxrange_bands.png", dpi=140); plt.close(fig)
with open(f"{OUT}/fig_p1a_maxrange_bands.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["availability_tier"] + [BLBL[f] + " outer" for f in BANDS] + [BLBL[f] + " inner" for f in BANDS])
    for j, tl in enumerate(TLBL): w.writerow([tl] + [rnd(mr_b[f][j]) for f in BANDS] + [NUM["fig1_lower"][BLBL[f]][j] for f in BANDS])

mr_c = {cz: [max_range(300e9, cz, t) for t in TIERS] for cz in CLIM}
NUM["fig2"] = {cz: [rnd(v) for v in mr_c[cz]] for cz in CLIM}
NUM["fig2_lower"] = {cz: [rnd(min_range(300e9, cz, t)) for t in TIERS] for cz in CLIM}
# attribution: same ranges with rain switched off (humidity/gas still differs between climates)
NUM["fig2_norain"] = {cz: [rnd(max_range(300e9, cz, t, parts=("block", "sway"))) for t in TIERS] for cz in CLIM}
NUM["fig2_current_p530"] = {cz: [rnd(max_range(300e9, cz, t, mode="current")) for t in TIERS] for cz in CLIM}
NUM["fig1_current_p530"] = {BLBL[f]: [rnd(max_range(f, "Dubai (arid)", t, mode="current")) for t in TIERS] for f in BANDS}
log(f"fig2 {NUM['fig2']}  no-rain {NUM['fig2_norain']}  current-P.530 {NUM['fig2_current_p530']}  fig1 current {NUM['fig1_current_p530']}")
fig, ax = plt.subplots(figsize=(8, 5))
bar_panel(ax, mr_c, CCOL, {c: c for c in CLIM}, lower=NUM["fig2_lower"])
ceil_txt = "Peak availability:\n" + "\n".join(
    "{}: {:.4f}% at {} m".format(cz.split(" (")[0], NUM['peak_avail']['300 GHz ' + cz][1], NUM['peak_avail']['300 GHz ' + cz][0]) for cz in CLIM)
ax.text(2.55, 0.42 * max(v for v in mr_c[CLIM[2]] if v), ceil_txt, fontsize=8, va="bottom",
        bbox=dict(boxstyle="round", fc="white", ec="0.7"))
ax.set_title("Single-link range vs availability tier at 300 GHz, by climate scenario\n"
             "(R0.01 19.8 / 99.3 / 28.0 mm/h; water vapour 16.6 / 21.3 / 7.8 g/m³: Dubai / Kuala Lumpur / Frankfurt)",
             fontsize=10.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_p1b_maxrange_climate.png", dpi=140); plt.close(fig)
with open(f"{OUT}/fig_p1b_maxrange_climate.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["availability_tier"] + CLIM + [c + " (rain off)" for c in CLIM])
    for j, tl in enumerate(TLBL):
        w.writerow([tl] + [rnd(mr_c[cz][j]) for cz in CLIM] + [NUM["fig2_norain"][cz][j] for cz in CLIM])

# ---------------------------------------------------------------- Fig 3
L3 = mk(300e9, 700.0)
M0 = L3.static_margin_db(); NUM["fig3_static_margin"] = round(M0, 2)
xg = np.linspace(-30, 10, 801)
def cdf_margin(parts):              # P(margin <= x) = P(L >= M0 - x)
    return 1 - L3.loss_cdf_exact(M0 - xg - 1e-6, parts=parts)
curves = [("Joint (all)", ("block", "sway", "rain"), "total", "black", "-", "o"),
          ("Blockage only", ("block",), "block", "#C00000", ":", "D"),
          ("Rain only", ("rain",), "rain", "#2E75B6", "--", "s"),
          ("Misalignment only", ("sway",), "sway", "#70AD47", "-.", "^")]
S3, pr3 = strat_losses(L3, 20, T=(T_MC if QUICK else 1_000_000.0))   # long run: deep blockage tail
MK3 = {}
fig, ax = plt.subplots(figsize=(8, 5))
xm = np.arange(-28, 9, 2.0)
for lab, parts, key, col, ls, mkr in curves:
    y = cdf_margin(parts) * 100
    ax.plot(xg, y, ls, color=col, lw=2 if key == "total" else 1.6, label=lab + " (convolution)")
    ym = np.array([strat_prob(S3, pr3, key, lambda v: v >= M0 - xx) for xx in xm]) * 100
    MK3[lab] = ym
    ok = ym > 0
    ax.plot(xm[ok], ym[ok], mkr, mfc="none", mec=col, ms=6, mew=1.2)
    NUM.setdefault("fig3_outage_pct", {})[lab] = float(1 - L3.loss_cdf_exact(M0, parts=parts)) * 100
ax.plot([], [], "o", mfc="none", mec="0.3", label="markers: stratified MC")
ax.axvline(0, color="gray", lw=1); ax.text(.3, 2e-3, "outage\nthreshold", fontsize=8, color="gray")
if M0 - 35.0 > -30:
    ax.annotate("blockage depth\ncapped at 35 dB", xy=(M0 - 35.0, 3e-3), xytext=(M0 - 33.5, 1.5e-3), fontsize=7.5,
                color="gray", arrowprops=dict(arrowstyle="->", color="gray", lw=0.8))
ax.set_xlabel("Link margin (dB)"); ax.set_ylabel("P(margin ≤ x)  [%]")
ax.set_yscale("log"); ax.set_ylim(1e-3, 250); ax.set_xlim(-30, 10)
ax.set_title(f"Composite margin CDF, Dubai, 300 GHz, 700 m (static margin {M0:.1f} dB)\n"
             "lines: numerical stationary convolution; markers: rain-stratified Monte-Carlo")
ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=.3, which="both")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_p1c_margin_cdf.png", dpi=140); plt.close(fig)
NUM["fig3_rain_only_minL_wet_p50"] = None
log(f"fig3 static margin {M0:.2f}; outage % {NUM['fig3_outage_pct']}")
with open(f"{OUT}/fig_p1c_margin_cdf.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["margin_dB"] + [c[0] + " exact %" for c in curves])
    cols = [cdf_margin(c[1]) * 100 for c in curves]
    for i in range(xg.size): w.writerow([round(xg[i], 2)] + [f"{c[i]:.6g}" for c in cols])
with open(f"{OUT}/fig_p1c_margin_cdf_markers.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["margin_dB"] + [c[0] + " MC %" for c in curves] + ["dry_samples", "wet_samples"])
    nd, nw = S3["dry"]["total"].size, S3["wet"]["total"].size
    for i, xx in enumerate(xm): w.writerow([xx] + [f"{MK3[c[0]][i]:.6g}" for c in curves] + [nd, nw])

# ---------------------------------------------------------------- Fig 6
_fs0 = plt.rcParams["font.size"]; plt.rcParams["font.size"] = 9
from matplotlib.lines import Line2D
mM = np.arange(1, 13, dtype=float); cfM = np.linspace(1, 16, 151)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.3))
rows6 = []; grid6 = []; err = {}; relerr = {}
for cz in CLIM:
    for f in (300e9, 140e9):
        L = mk(f, 700.0, cz, req=0.0)
        pm, h = L.loss_pmfs(); cdfk = {k: np.cumsum(v[:-1]) for k, v in pm.items()}
        prod = lambda M: np.prod([cdfk[k][int(np.floor(M / h + 1e-9))] for k in ("block", "sway", "rain")])
        Up = np.array([1 - prod(M) for M in cfM]) * 100
        Ue = (1 - np.array(L.loss_cdf_exact(cfM))) * 100
        err[(cz, f)] = (Ue - Up); relerr[(cz, f)] = (Ue - Up) / Ue * 100
        grid6.extend((cz, BLBL[f], float(M), float(p), float(u), float(u-p), float(100*(u-p)/u))
                     for M, p, u in zip(cfM, Up, Ue))
        if f == 300e9:
            S, pr = strat_losses(L, 9)
            Um = np.array([strat_prob(S, pr, "total", lambda v: v > M) for M in mM]) * 100
            a1.semilogy(cfM, Ue, "-", color=CCOL[cz], lw=1.8)
            a1.semilogy(cfM, Up, "--", color=CCOL[cz], lw=1.4)
            a1.semilogy(mM, Um, CMRK[cz], mfc="none", mec=CCOL[cz], ms=6, mew=1.3)
            for i, M in enumerate(mM):
                j = int(np.argmin(abs(cfM - M))); rows6.append([cz, "300 GHz", M, Up[j], Ue[j], Um[i]])
        a2.plot(cfM, Ue - Up, "-" if f == 300e9 else ":", color=CCOL[cz], lw=1.6)
for tier, lbl in [(1, "99%"), (0.1, "99.9%"), (0.01, "99.99%")]:
    a1.axhline(tier, color="gray", ls=":", lw=0.8); a1.text(0.65, tier * 1.12, lbl, fontsize=7, color="gray", ha="left")
a1.set_xlabel("Fade margin (dB)"); a1.set_ylabel("Unavailability (%)"); a1.set_xlim(0.5, 16); a1.set_ylim(3e-3, 20)
a1.set_title("(a) 300 GHz, 700 m", fontsize=9.5); a1.grid(alpha=.3, which="both")
h1 = [Line2D([], [], color=CCOL[c], lw=1.8, label=c.split(" (")[0]) for c in CLIM] + [
      Line2D([], [], color="0.3", lw=1.8, label="numerical convolution"),
      Line2D([], [], color="0.3", lw=1.4, ls="--", label="product (21)–(24)"),
      Line2D([], [], color="0.3", ls="none", marker="o", mfc="none", label="stratified MC")]
a1.legend(handles=h1, fontsize=7.5, loc="upper right")
a2.set_xlabel("Fade margin (dB)"); a2.set_ylabel("Outage missed by the product (pp)")
a2.set_title("(b) Convolution minus product unavailability, 700 m", fontsize=9.5)
a2.set_xlim(0.5, 16); a2.set_ylim(bottom=0); a2.grid(alpha=.3)
h2 = [Line2D([], [], color=CCOL[c], lw=1.6, label=c.split(" (")[0]) for c in CLIM] + [
      Line2D([], [], color="0.3", lw=1.6, label="300 GHz"), Line2D([], [], color="0.3", lw=1.6, ls=":", label="140 GHz")]
a2.legend(handles=h2, fontsize=7.5, loc="upper right")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_p1f_closedform.png", dpi=140); plt.close(fig)
mx = {f"{c} {BLBL[f]}": float(err[(c, f)].max()) for (c, f) in err}
d_pm = [abs(r[3] - r[5]) for r in rows6]; d_em = [abs(r[4] - r[5]) for r in rows6]
NUM["fig6"] = dict(max_conv_minus_prod_pp_M1_16=mx, overall_max=max(mx.values()),
                    prod_vs_mc_max_pp_300=max(d_pm), conv_vs_mc_max_pp_300=max(d_em),
                    rel_shortfall_range_pct={f"{c} {BLBL[f]}": [float(relerr[(c, f)].min()), float(relerr[(c, f)].max())] for (c, f) in err})
log(f"fig6 {NUM['fig6']}")
with open(f"{OUT}/fig_p1f_grid.csv", "w", newline="") as fh:
    writer = csv.writer(fh)
    writer.writerow(["climate", "band", "margin_dB", "product_outage_pct", "convolution_outage_pct", "shortfall_pp", "shortfall_pct"])
    writer.writerows(grid6)
with open(f"{OUT}/fig_p1f_closedform.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["climate", "band", "margin_dB", "product_unavail_%", "convolution_unavail_%", "stratified_MC_unavail_%"])
    for r in rows6: w.writerow([r[0], r[1], r[2], f"{r[3]:.5g}", f"{r[4]:.5g}", f"{r[5]:.5g}"])
plt.rcParams["font.size"] = _fs0

# ---------------------------------------------------------------- Fig 7
MCS = [(5.0, 1.0), (7.0, 1.5), (11.0, 2.0), (14.0, 3.0), (20.0, 4.5), (22.0, 5.0)]
def rate_gbps(snr):
    se = 0.0
    for th, s in MCS:
        if snr >= th: se = s
    return se * 2.0
PCTS = [50, 90, 99, 99.9]; res7 = {}
for f in BANDS:
    L = mk(f, 500.0, req=0.0); s0 = L.static_snr_db()
    pmf, h = L.total_loss_pmf(); c = np.cumsum(pmf)
    vals = []
    for p in PCTS:
        i = int(np.searchsorted(c, p / 100.0)); Lq = i * h      # bin i holds losses in ((i-1)h, ih]
        vals.append(rate_gbps(s0 - Lq))
    res7[f] = vals
NUM["fig7"] = {BLBL[f]: res7[f] for f in BANDS}
NUM["fig7_static_snr"] = {BLBL[f]: round(mk(f, 500.0, req=0.0).static_snr_db(), 2) for f in BANDS}
log(f"fig7 {NUM['fig7']}  static SNR {NUM['fig7_static_snr']}")
x4 = np.arange(4)
fig, ax = plt.subplots(figsize=(8, 5))
for k, f in enumerate(BANDS):
    bars = ax.bar(x4 + (k - 1) * bw, res7[f], bw, color=BCOL[f], label=BLBL[f])
    ax.bar_label(bars, fmt="%.0f", fontsize=7.5, padding=2)
ax.set_xticks(x4); ax.set_xticklabels([f"{p:g}%" for p in PCTS])
ax.set_xlabel("Fraction of modelled time the rate is equalled or exceeded"); ax.set_ylabel("Gross PHY rate (Gb/s)")
ax.set_title("Gross-rate exceedance at 500 m, Dubai scenario\n(assumed MCS ladder, 2 GHz channel; no coding overhead, BLER or retransmission)")
ax.legend(fontsize=9); ax.grid(alpha=.3, axis="y"); ax.set_ylim(0, 11.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_p1g_throughput.png", dpi=140); plt.close(fig)
with open(f"{OUT}/fig_p1g_throughput.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["sustained_percent"] + [BLBL[f] for f in BANDS])
    for i, p in enumerate(PCTS): w.writerow([p] + [res7[f][i] for f in BANDS])
    w.writerow([]); w.writerow(["MCS ladder: SNR threshold dB", "bit/s/Hz"])
    for th, se in MCS: w.writerow([th, se])

# ---------------------------------------------------------------- Fig 8
from matplotlib.lines import Line2D
_fs0 = plt.rcParams["font.size"]; plt.rcParams["font.size"] = 9
V = np.logspace(1, 4, 400)
gr = [rain_specific_attenuation_db_per_km(f / 1e9, 19.8) for f in BANDS]
fig, ax = plt.subplots(figsize=(7.2, 4.4))
for f in BANDS:
    g = 0.7 * (f / 1e9 / 37.0) * (10.0 / V)
    ax.loglog(V, g, "-", color=BCOL[f], lw=1.8)
    ax.loglog(V, 5 * g, "--", color=BCOL[f], lw=1.3)
rmean = float(np.mean(gr))
ax.axhline(rmean, color="black", ls="-.", lw=1.6)
Vx = 5 * 0.7 * (300 / 37.0) * 10.0 / gr[2]              # humid 300 GHz dust = 300 GHz rain
ax.plot(Vx, gr[2], "o", color="black", ms=5)
ax.annotate(f"humid dust = rain at 300 GHz\n(V ≈ {Vx:.0f} m)", (Vx, gr[2]), xytext=(900, 22),
            fontsize=7.5, arrowprops=dict(arrowstyle="-", color="0.3", lw=0.8))
ax.axvline(100, color="0.4", ls=":", lw=1.0)
ax.text(112, 30, "severe haboob (V = 100 m)", fontsize=7.5, color="0.3", va="center")
ax.set_xlabel("Visibility (m)"); ax.set_ylabel("Specific attenuation (dB/km)")
ax.set_xlim(10, 1e4); ax.set_ylim(1e-3, 60); ax.grid(alpha=.25, which="major")
ax.set_title("Dust scenario versus rain at the Dubai 0.01% rate", fontsize=9.5)
hh = [Line2D([], [], color=BCOL[f], lw=1.8, label=BLBL[f]) for f in BANDS] + [
      Line2D([], [], color="0.3", lw=1.8, label="dust, dry"),
      Line2D([], [], color="0.3", lw=1.3, ls="--", label="dust, humid (×5)"),
      Line2D([], [], color="black", lw=1.6, ls="-.", label=f"rain, R = 19.8 mm/h ({min(gr):.1f}–{max(gr):.1f} dB/km)")]
ax.legend(handles=hh, fontsize=8, loc="lower left", framealpha=0.95)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_p1h_dust.png", dpi=140); plt.close(fig)
NUM["fig8_crossover_visibility_m_300GHz_humid"] = float(Vx)
with open(f"{OUT}/fig_p1h_dust.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["visibility_m"] + [f"{BLBL[f]} dry dB/km" for f in BANDS] + [f"{BLBL[f]} humid x5 dB/km" for f in BANDS])
    for v in np.logspace(1, 4, 31): w.writerow([f"{v:.4g}"] + [f"{0.7*(f/1e9/37.0)*(10.0/v):.5g}" for f in BANDS] + [f"{3.5*(f/1e9/37.0)*(10.0/v):.5g}" for f in BANDS])
    w.writerow([]); w.writerow(["P.838-3 rain at 19.8 mm/h dB/km"] + [f"{g:.4f}" for g in gr])
plt.rcParams["font.size"] = _fs0

# ---------------------------------------------------------------- Fig 9
mg = np.linspace(1, 20, 191); mm = np.arange(2, 20.1, 2.0); FULL9 = {}
fig, ax = plt.subplots(figsize=(8, 5.2))
rows9 = []
for cz in CLIM:
    L = mk(300e9, 700.0, cz, req=0.0)
    uj = (1 - np.array(L.loss_cdf_exact(mg))) * 100
    ur = (1 - np.array(L.loss_cdf_exact(mg, parts=("rain",)))) * 100
    S, pr = strat_losses(L, 7)
    mj = np.array([strat_prob(S, pr, "total", lambda v: v > M) for M in mm]) * 100
    mr_ = np.array([strat_prob(S, pr, "rain", lambda v: v > M) for M in mm]) * 100
    ax.semilogy(mg, uj, "-", color=CCOL[cz], lw=1.9, label=f"{cz}: joint")
    ax.semilogy(mg, ur, "--", color=CCOL[cz], lw=1.4, label=f"{cz}: rain-only ablation")
    ua = np.array([p530_annual_rain_exceedance_pct(0.7, RAIN_CLIMATE[cz]["R001"], 300.0, M, RAIN_CLIMATE[cz]["latlon"][0]) for M in mg])
    ok = (ua > 0) & (ua < 1.0)
    ax.semilogy(mg[ok], ua[ok], ":", color=CCOL[cz], lw=1.6, label=f"{cz}: P.530-19 annual rain")
    FULL9[cz] = (uj, ur, ua, mj, mr_)
    ax.semilogy(mm[mj > 0], mj[mj > 0], CMRK[cz], color=CCOL[cz], ms=6)
    ax.semilogy(mm[mr_ > 0], mr_[mr_ > 0], CMRK[cz], mfc="none", mec=CCOL[cz], ms=6, mew=1.2)
    for M in (4, 8, 12, 16):
        i = int(np.argmin(abs(mg - M))); rows9.append([cz, M, uj[i], ur[i], ua[i]])
ax.plot([], [], "o", color="0.3", label="filled/open markers: stratified MC")
for tier, lbl in [(0.1, "99.9%"), (0.01, "99.99%")]:
    ax.axhline(tier, color="gray", ls=":", lw=0.9); ax.text(19.8, tier * 1.12, lbl, fontsize=7, color="gray", ha="right")
ax.set_xlabel("Fade margin (dB)"); ax.set_ylabel("Unavailability (%)")
ax.set_ylim(1e-4, 30); ax.set_xlim(0.5, 20.5)
ax.set_title("Composite outage vs rain-only comparators, 300 GHz, 700 m\n"
             "solid: composite; dashed: same-engine rain only; dotted: P.530-19 annual (extrapolated above 175 GHz)", fontsize=10)
ax.legend(fontsize=7.2, ncol=2, loc="upper right"); ax.grid(alpha=.3, which="both")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_p1i_baseline.png", dpi=140); plt.close(fig)
NUM["fig9"] = [[r[0], r[1], round(r[2], 5), round(r[3], 6), round(float(r[4]), 6)] for r in rows9]
log(f"fig9 {NUM['fig9']}")
with open(f"{OUT}/fig_p1i_baseline.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["climate", "margin_dB", "composite_%", "rain_only_ablation_%", "P530_19_annual_%"])
    for cz in CLIM:
        uj, ur, ua, _, _ = FULL9[cz]
        for i, M in enumerate(mg): w.writerow([cz, round(M, 2), f"{uj[i]:.6g}", f"{ur[i]:.6g}", f"{ua[i]:.6g}"])
with open(f"{OUT}/fig_p1i_baseline_markers.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["climate", "margin_dB", "composite_MC_%", "rain_only_MC_%"])
    for cz in CLIM:
        _, _, _, mj, mr_ = FULL9[cz]
        for i, M in enumerate(mm): w.writerow([cz, M, f"{mj[i]:.6g}", f"{mr_[i]:.6g}"])

# ---------------------------------------------------------------- Fig 10
from matplotlib.lines import Line2D
_fs0 = plt.rcParams["font.size"]; plt.rcParams["font.size"] = 9
lams = np.array([0.001, 0.002, 0.005, 0.01, 0.02, 0.05]); lfine = np.logspace(-3, np.log10(0.05), 40)
SEEDS10, T10 = ((31,), T_MC) if QUICK else ((31, 41, 42, 43), 1_000_000.0)   # paper: 4 seeds x 1e6 s per stratum
MCJ = {f: [dict(exact=100 - mk(f, 700.0, lam_bl=l).availability_exact() * 100,
               mc_mean=float(np.mean([100 - mk(f, 700.0, lam_bl=l).availability_stratified(T10, DT, s) * 100 for s in SEEDS10])))
           for l in lams] for f in BANDS}
mcv = {f: 100 - np.array([x["mc_mean"] for x in MCJ[f]]) for f in BANDS}
fig, ax = plt.subplots(figsize=(7.2, 4.4))
hh = []
for f in BANDS:
    ue = 100 - np.array([mk(f, 700.0, lam_bl=l).availability_exact() for l in lfine]) * 100
    ax.loglog(lfine, ue, "-", color=BCOL[f], lw=1.8)
    ax.loglog(lams, 100 - mcv[f], BMRK[f], mfc="none", mec=BCOL[f], ms=7, mew=1.4)
    hh.append(Line2D([], [], color=BCOL[f], lw=1.8, marker=BMRK[f], mfc="none", ms=7, label=BLBL[f]))
for tier, lbl in [(1, "99%"), (0.1, "99.9%"), (0.01, "99.99%")]:
    ax.axhline(tier, color="gray", ls=":", lw=0.8); ax.text(0.0013, tier * 0.88, lbl, fontsize=7, color="gray", ha="left", va="top")
hh += [Line2D([], [], color="0.3", lw=1.8, label="convolution"), Line2D([], [], color="0.3", ls="none", marker="o", mfc="none", label="stratified MC")]
ax.set_xlabel("Blockage arrival rate λ (s⁻¹)"); ax.set_ylabel("Unavailability (%)")
ax.set_xlim(0.0008, 0.06); ax.set_ylim(1e-3, 5); ax.grid(alpha=.3, which="both")
ax.legend(handles=hh, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_p1j_blocksens.png", dpi=140); plt.close(fig)
with open(f"{OUT}/fig_p1j_blocksens.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["lambda_per_s"] + [BLBL[f] + " convolution unavail %" for f in BANDS] + [BLBL[f] + " MC mean unavail %" for f in BANDS])
    for i, l in enumerate(lams): w.writerow([l] + [MCJ[f][i]["exact"] for f in BANDS] + [MCJ[f][i]["mc_mean"] for f in BANDS])
NUM["fig10"] = {BLBL[f]: [round(x["exact"], 4) for x in MCJ[f]] for f in BANDS}
NUM["fig10_mc"] = {BLBL[f]: [round(x["mc_mean"], 4) for x in MCJ[f]] for f in BANDS}
log(f"fig10 max |MC - convolution| pp: {max(abs(x['mc_mean'] - x['exact']) for f in BANDS for x in MCJ[f]):.4f}")
plt.rcParams["font.size"] = _fs0

# ---------------------------------------------------------------- Table: blockage-depth / dwell / motion sensitivity
SENS = [("Baseline: median 8 dB, σ_ln 0.6, cap 35 dB", {}),
        ("Median depth 4 dB", dict(depth=(4.0, 0.6, 35.0))),
        ("Median depth 12 dB", dict(depth=(12.0, 0.6, 35.0))),
        ("σ_ln 0.3", dict(depth=(8.0, 0.3, 35.0))),
        ("σ_ln 0.9", dict(depth=(8.0, 0.9, 35.0))),
        ("Depth cap 20 dB", dict(depth=(8.0, 0.6, 20.0))),
        ("Depth cap 50 dB", dict(depth=(8.0, 0.6, 50.0))),
        ("Mean dwell 0.25 s, λ unchanged", dict(tau_bl=0.25)),
        ("Mean dwell 1 s, λ = 0.005 s⁻¹ (same λτ)", dict(tau_bl=1.0, lam_bl=0.005)),
        ("No lateral translation (angular sway kept)", dict(jitter_var_m2=0.0))]
sens = []
for name, ov in (SENS[:2] if QUICK else SENS):
    row = [name]
    for f in BANDS:
        for t in (0.999, 0.9999):
            hi_ = max_range(f, "Dubai (arid)", t, **ov); lo_ = min_range(f, "Dubai (arid)", t, **ov) if hi_ else None
            row.append(None if hi_ is None else [rnd(lo_), rnd(hi_)])
    sens.append(row); log(f"sens {row}")
NUM["depth_sensitivity"] = sens
with open(f"{OUT}/table_depth_sensitivity.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["change"] + [f"{BLBL[f]} {t}" for f in BANDS for t in ("99.9% [inner,outer] m", "99.99% [inner,outer] m")])
    for r in sens: w.writerow(r)

json.dump(NUM, open(f"{OUT}/numbers_v8.json", "w"), indent=1, default=float)
log("done")

"""Figs. 1-11 of the paper at journal column width (3.35 in), from the stored results.
Lines that are closed forms (Fig. 5 mixture law (19), Fig. 8 dust law (25), Fig. 11
analysis (30)/(31)) are evaluated on a fine grid; the Fig. 10 convolution lines are
evaluated with the simulator at 40 rates. Two-panel figures are stacked.
Usage: python3 figs_ojcoms.py DATA_DIR CODE_DIR OUT_DIR"""
import sys, csv, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.special import erfc, gammainc, gamma
from scipy import stats

DATA, CODE, OUT = sys.argv[1:4]
sys.path.insert(0, CODE); os.makedirs(OUT, exist_ok=True)

W = 3.35                                   # OJCOMS column width (in)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 6.5, "axes.linewidth": 0.6, "grid.linewidth": 0.4,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2, "lines.markersize": 4,
    "legend.handlelength": 2.2, "legend.borderpad": 0.3, "legend.labelspacing": 0.25,
    "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42})

BANDS = ["140 GHz", "220 GHz", "300 GHz"]
BCOL = {"140 GHz": "#2E75B6", "220 GHz": "#ED7D31", "300 GHz": "#C00000"}
BMRK = {"140 GHz": "o", "220 GHz": "s", "300 GHz": "^"}
CLIM = ["Dubai (arid)", "Kuala Lumpur (trop)", "Frankfurt (temp)"]
CCOL = {"Dubai (arid)": "#C00000", "Kuala Lumpur (trop)": "#2E75B6", "Frankfurt (temp)": "#70AD47"}
CMRK = {"Dubai (arid)": "o", "Kuala Lumpur (trop)": "s", "Frankfurt (temp)": "^"}
short = lambda c: c.split(" (")[0]
NUMS = json.load(open(f"{DATA}/numbers_v8.json"))
J45 = json.load(open(f"{DATA}/numbers_fig45.json"))

def rcsv(name):
    with open(f"{DATA}/{name}") as fh: return list(csv.reader(fh))
def fnum(s): return None if s in ("", None) else float(s)
def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=600); fig.savefig(f"{OUT}/{name}.pdf"); plt.close(fig)
def curve(ax, x, y, xm=None, ym=None, color="k", ls="-", lw=1.3, marker=None, filled=False, ms=3.8, z=2, label=None, mec=None):
    """Draw one curve (line plus optional simulation markers) and return ONE legend handle with the same look."""
    st = dict(mfc=color if filled else "white", mec=mec or color, ms=ms, mew=0.8)
    ax.plot(x, y, ls=ls, color=color, lw=lw, zorder=z)
    if marker: ax.plot(xm, ym, ls="none", marker=marker, zorder=z + 0.5, **st)
    return Line2D([], [], color=color, ls=ls, lw=lw, marker=marker, label=label, **st)
DARK = {"Dubai (arid)": "#B00000", "Kuala Lumpur (trop)": "#1F4E9E", "Frankfurt (temp)": "#2E7D1E"}      # Fig 6: thin overlaid curves
TINT = {"Dubai (arid)": "#F4A3A3", "Kuala Lumpur (trop)": "#9CC7F0", "Frankfurt (temp)": "#BFE3A1"}      # Fig 6: wide curves underneath
def tier(ax, y, x, lbl, f=1.12, va="bottom", ha="left"):
    ax.axhline(y, color="0.65", ls="-", lw=0.5, zorder=1); ax.text(x, y * f, lbl, fontsize=6, color="gray", ha=ha, va=va)
def label_below(ax, s):
    ax.annotate(s, xy=(0.5, 0), xycoords=ax.xaxis.label, xytext=(0, -3), textcoords="offset points",
                ha="center", va="top", fontsize=8)

# ------------------------------------------------------------------ Figs 1-2
TL = ["99%", "99.5%", "99.9%", "99.99%", "99.999%"]; bw = 0.27
def bar_fig(series, colors, labels, name, ytop):
    x = np.arange(len(TL))
    fig, ax = plt.subplots(figsize=(W, 2.45))
    for k, key in enumerate(series):
        for j, v in enumerate(series[key]):
            xi = x[j] + (k - 1) * bw
            if v is None:
                ax.text(xi, 25, "not reachable", ha="center", va="bottom", fontsize=5.5, color=colors[key], rotation=90)
                continue
            ax.bar(xi, v, bw, color=colors[key], label=labels[key] if j == 0 else None, lw=0)
            ax.text(xi, v + 0.012 * ytop, f"{v:.0f}", ha="center", va="bottom", fontsize=5)
    ax.set_xticks(x); ax.set_xticklabels(TL); ax.set_ylim(0, ytop); ax.set_xlim(-0.5, len(TL) - 0.5)
    ax.set_xlabel("Availability tier"); ax.set_ylabel("Maximum link range (m)")
    ax.grid(alpha=.3, axis="y"); ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95)
    fig.tight_layout(pad=0.3); save(fig, name)

r = rcsv("fig_p1a_maxrange_bands.csv"); hdr = r[0]
s1 = {b: [fnum(row[hdr.index(b + " outer")]) for row in r[1:6]] for b in BANDS}
assert all(v is None for b in BANDS for v in NUMS["fig1_lower"][b])            # every interval starts at the 30 m search limit
assert s1 == {b: [None if v is None else float(v) for v in NUMS["fig1"][b]] for b in BANDS}
bar_fig(s1, BCOL, {b: b for b in BANDS}, "fig01_range_bands", 2550)

r = rcsv("fig_p1b_maxrange_climate.csv"); hdr = r[0]
s2 = {c: [fnum(row[hdr.index(c)]) for row in r[1:6]] for c in CLIM}
assert s2 == {c: [None if v is None else float(v) for v in NUMS["fig2"][c]] for c in CLIM}
bar_fig(s2, CCOL, {c: short(c) for c in CLIM}, "fig02_range_climate", 1000)

# ------------------------------------------------------------------ Fig 3
r = rcsv("fig_p1c_margin_cdf.csv"); hdr = r[0]; A = np.array([[float(v) for v in row] for row in r[1:]])
rm = rcsv("fig_p1c_margin_cdf_markers.csv"); B = np.array([[float(v) for v in row] for row in rm[1:]])
M0 = NUMS["fig3_static_margin"]
cur = [("Joint", "black", "-", "o", 1.4), ("Blockage alone", "#C00000", ":", "D", 1.2),
       ("Rain alone", "#2E75B6", "--", "s", 1.2), ("Pointing error alone", "#70AD47", "-.", "^", 1.2)]
fig, ax = plt.subplots(figsize=(W, 2.55))
hs = []
for k, (lab, col, ls, mk, lw) in enumerate(cur):
    ok = B[:, k + 1] > 0
    hs.append(curve(ax, A[:, 0], A[:, k + 1], B[ok, 0], B[ok, k + 1], col, ls, lw, mk, ms=3.5, z=2 + k, label=lab))
ax.set_yscale("log")
ax.axvline(0, color="gray", lw=0.8); ax.text(-0.5, 2.0e-3, "outage\nthreshold", fontsize=6, color="gray", ha="right")
# the 35 dB depth cap lies at M0 - 35 < -30 dB, outside the plotted range
ax.set_xlabel("Link margin $x$ (dB)"); ax.set_ylabel(r"Pr(margin $\leq x$) (%)")
ax.set_ylim(1e-3, 250); ax.set_xlim(-30, 10); ax.grid(alpha=.3, which="both")
ax.legend(handles=hs, loc="upper left", framealpha=0.95, handlelength=3)
fig.tight_layout(pad=0.3); save(fig, "fig03_margin_cdf")

# ------------------------------------------------------------------ Fig 4 (stacked)
R = np.array(J45["fig4_rows"]); SW = np.array(J45["fig4_sweep"]); Ms = np.array(J45["fig4_sweep_margins"])
n = R.shape[0]; se = lambda v: v.std(ddof=1) / np.sqrt(n)
sc, sd = R[:, 0].mean(), R[:, 1].mean()
assert abs(sc - J45["fig4"]["sway_c"]) < 1e-9 and abs(sd - J45["fig4"]["sway_d"]) < 1e-9
fig, a2 = plt.subplots(figsize=(W, 2.5))          # single panel: the mechanism means are quoted in the text
d = 100 * (SW[:, :, 0] - SW[:, :, 1]); m_ = d.mean(0); ci = stats.t.ppf(0.975, n - 1) * d.std(0, ddof=1) / np.sqrt(n)
dC = 100 * (SW[:, :, 3] - SW[:, :, 4]).mean(0)
assert np.allclose(m_, J45["fig4"]["sweep_mean_pp"]) and np.allclose(dC, J45["fig4"]["sweep_eventC_pp"])
J45w = json.load(open(f"{DATA}/numbers_fig45_beam56.json"))["fig4"]          # same 64 seeds, 56-element beam
c1 = a2.errorbar(Ms, m_, yerr=ci, fmt="o-", color="#C00000", capsize=2.5, ms=3.5, lw=1.1, elinewidth=0.7, label="0.40° beam: total outage")
c2, = a2.plot(Ms, dC, "s--", color="#2E75B6", mfc="white", ms=3.5, lw=1.0, label="0.40° beam: Pr($C$)")
c3 = a2.errorbar(Ms, J45w["sweep_mean_pp"], yerr=J45w["sweep_ci_pp"], fmt="^-.", color="#3B7D23", mfc="white", capsize=2.5, ms=3.5, lw=1.0, elinewidth=0.7, label="1.8° beam: total outage")
a2.axhline(0, color="k", lw=0.6)
a2.set_xlabel("Fade margin $M$ (dB)"); a2.set_ylabel("Coupled minus control (pp)")
a2.legend(handles=[c1, c2, c3], loc="lower right", framealpha=0.95, handlelength=3); a2.grid(alpha=0.3)
fig.tight_layout(pad=0.3); save(fig, "fig04_coupling")

# ------------------------------------------------------------------ Fig 5 (stacked)
rhos = np.concatenate(([0.0], np.logspace(-4, np.log10(0.5), 300)))
rho_m = np.array([0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5])
mc5 = {(float(k.split("_")[0]), float(k.split("_")[1])): v for k, v in J45["fig5_mc"].items()}
n5 = J45.get("fig5_n", 20_000_000)
NCOL = {1: "#7F7F7F", 2: "#2E75B6", 3: "#C00000"}; NMRK = {1: "o", 2: "s", 3: "^"}; NLS = {1: ":", 2: "-", 3: "--"}
fig, axes = plt.subplots(2, 1, figsize=(W, 5.0), sharex=False)
for ax, pb, tag in zip(axes, [0.005, 0.02], ["(a)", "(b)"]):
    hs = []
    for N in (1, 2, 3):
        y = rhos * pb + (1 - rhos) * pb ** N if N > 1 else np.full_like(rhos, pb)
        ym = np.array([mc5[(pb, r_)][N - 1] for r_ in rho_m]); ok = n5 * ym >= 30
        hs.append(curve(ax, rhos, y, rho_m[ok], ym[ok], NCOL[N], NLS[N], 1.3, NMRK[N], ms=4, z=1 + N,
                        label=f"$N$ = {N} path" + ("s" if N > 1 else "")))
    ax.set_yscale("log"); ax.legend(handles=hs, loc="lower right", framealpha=0.95, handlelength=3)
    for nm, lev in {"99.9%": 1e-3, "99.99%": 1e-4, "99.999%": 1e-5}.items(): tier(ax, lev, 0.56, nm, 0.82, "top", "right")
    ax.text(0.03, 0.05, f"$p_b$ = {pb*100:g}%", transform=ax.transAxes, fontsize=7.5, ha="left", va="bottom",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", lw=0.5))
    ax.set_xscale("symlog", linthresh=1e-3, linscale=0.4); ax.set_xlim(-1e-4, 0.6)
    ax.set_xticks([0, 1e-3, 1e-2, 1e-1, 0.5]); ax.set_xticklabels(["0", "0.001", "0.01", "0.1", "0.5"])
    ax.set_ylim(1e-7, 5e-2); ax.grid(alpha=0.3, which="both")
    ax.set_xlabel(r"Common-cause fraction $\rho$"); ax.set_ylabel("Blockage outage probability")
fig.tight_layout(pad=0.3, h_pad=1.6)
for ax, tag in zip(axes, ["(a)", "(b)"]): label_below(ax, tag)
fig.tight_layout(pad=0.3, h_pad=1.6); save(fig, "fig05_diversity")

# ------------------------------------------------------------------ Fig 6 (stacked)
g = rcsv("fig_p1f_grid.csv")[1:]; mk6 = rcsv("fig_p1f_closedform.csv")[1:]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(W, 4.9))
hc, hp, h300, h140 = [], [], [], []
for k, cz in enumerate(CLIM):
    rows = np.array([[float(v) for v in rw[2:6]] for rw in g if rw[0] == cz and rw[1] == "300 GHz"])
    mm = np.array([[float(rw[2]), float(rw[5])] for rw in mk6 if rw[0] == cz])
    sz = {"Dubai (arid)": 3.2, "Kuala Lumpur (trop)": 4, "Frankfurt (temp)": 5}[cz]; z = {"Dubai (arid)": 4, "Kuala Lumpur (trop)": 3, "Frankfurt (temp)": 2}[cz]
    hc.append(curve(a1, rows[:, 0], rows[:, 2], mm[:, 0], mm[:, 1], TINT[cz], "-", 2.6, CMRK[cz], ms=sz, z=z, mec=DARK[cz], label=f"{short(cz)}, convolution"))
    hp.append(curve(a1, rows[:, 0], rows[:, 1], color=DARK[cz], ls="--", lw=1.0, z=3.8 if cz.startswith("K") else z, label=f"{short(cz)}, product"))
    for band, col, ls, lw, zz, hh_ in (("300 GHz", TINT[cz], "-", 2.6, 2, h300), ("140 GHz", DARK[cz], ":", 1.3, 3, h140)):
        rows = np.array([[float(v) for v in rw[2:6]] for rw in g if rw[0] == cz and rw[1] == band])
        hh_.append(curve(a2, rows[:, 0], rows[:, 3], color=col, ls=ls, lw=lw, z=zz, label=f"{short(cz)}, {band}"))
a1.set_yscale("log")
for t_, lbl in [(1, "99%"), (0.1, "99.9%"), (0.01, "99.99%")]: tier(a1, t_, 0.7, lbl)
a1.set_xlim(0.5, 16); a1.set_ylim(3e-3, 60); a1.grid(alpha=.3, which="both")
a1.set_xlabel("Fade margin (dB)"); a1.set_ylabel("Unavailability (%)")
a1.legend(handles=hc + hp, loc="upper right", ncol=2, framealpha=0.95, columnspacing=0.8, fontsize=6)
a2.set_xlim(0.5, 16); a2.set_ylim(bottom=0); a2.grid(alpha=.3)
a2.set_xlabel("Fade margin (dB)"); a2.set_ylabel("Outage missed by product (pp)")
a2.legend(handles=h300 + h140, loc="upper right", ncol=2, framealpha=0.95, columnspacing=0.8, fontsize=6)
fig.tight_layout(pad=0.3, h_pad=1.6); label_below(a1, "(a)"); label_below(a2, "(b)")
fig.tight_layout(pad=0.3, h_pad=1.6); save(fig, "fig06_product")

# ------------------------------------------------------------------ Fig 7 (stacked)
T7 = [[float(w[0]), float(w[1]), w[2], float(w[3]), float(w[4]) if w[4] else None] for w in rcsv("fig_throughput_steps.csv")[1:]]
def steps(band, avail, case):
    """Rate versus distance as a staircase: each rate holds up to its outer distance."""
    r_ = sorted([(w[4], w[3]) for w in T7 if w[0] == band and w[1] == avail and w[2] == case and w[4] is not None], key=lambda t: -t[1])
    xs, ys, d0 = [], [], 30.0
    for d_, g_ in r_:
        if d_ > d0: xs += [d0, d_]; ys += [g_, g_]; d0 = d_
    return xs + [d0], ys + [0.0]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(W, 4.5))
hs = []
for av, ls, lw in ((99.0, "--", 1.0), (99.9, "-", 1.5)):
    for b, f in zip(BANDS, (140.0, 220.0, 300.0)):
        hs.append(curve(a1, *steps(f, av, "1 stream"), color=BCOL[b], ls=ls, lw=lw, label=f"{b}, {av:g}%"))
a1.set_ylim(0, 14.5); a1.set_yticks(range(0, 11, 2)); a1.legend(handles=hs, loc="upper center", ncol=2, framealpha=0.95, columnspacing=1.2, fontsize=6, handlelength=3)
hs = []
for case, lab, col, ls in (("1 stream", "1 stream", "#2E75B6", "-"), ("dual pol., XPD 19 dB", "2 polarizations, 19 dB isolation", "#ED7D31", "--"),
                           ("dual pol., XPD 30 dB", "2 polarizations, 30 dB isolation", "#C00000", "-"), ("4 x 4, XPD 30 dB", "4 × 4 MIMO, 30 dB isolation", "#3B7D23", "-")):
    hs.append(curve(a2, *steps(140.0, 99.9, case), color=col, ls=ls, lw=1.5, z=4 if "19" in case else 2, label=lab))
a2.set_ylim(0, 44); a2.legend(handles=hs, loc="upper right", framealpha=0.95, fontsize=6, handlelength=3)
for ax in (a1, a2):
    ax.set_xscale("log"); ax.set_xlim(30, 3000); ax.set_xticks([30, 50, 100, 200, 500, 1000, 2000]); ax.set_xticklabels(["30", "50", "100", "200", "500", "1000", "2000"]); ax.minorticks_off()
    ax.grid(alpha=.3); ax.set_axisbelow(True); ax.set_xlabel("Distance (m)"); ax.set_ylabel("Gross PHY rate (Gb/s)")
fig.tight_layout(pad=0.3, h_pad=1.6); label_below(a1, "(a)"); label_below(a2, "(b)")
fig.tight_layout(pad=0.3, h_pad=1.6); save(fig, "fig07_rate")

# ------------------------------------------------------------------ Fig 8
r = rcsv("fig_p1h_dust.csv"); gr = [float(v) for v in r[-1][1:4]]
V = np.logspace(1, 4, 400)
fig, ax = plt.subplots(figsize=(W, 2.5))
hd, hu = [], []
for b, f in zip(BANDS, (140.0, 220.0, 300.0)):
    gd = 0.7 * (f / 37.0) * (10.0 / V)
    hd.append(curve(ax, V, gd, color=BCOL[b], label=f"{b}, dry dust")); hu.append(curve(ax, V, 5 * gd, color=BCOL[b], ls="--", lw=1.0, label=f"{b}, humid dust"))
ax.set_xscale("log"); ax.set_yscale("log")
# cross-check against exported points
chk = np.array([[float(v) for v in row] for row in r[1:32]])
assert np.allclose(chk[:, 1], 0.7 * (140 / 37.0) * 10 / chk[:, 0], rtol=1e-3)
rmean = float(np.mean(gr)); ax.axhline(rmean, color="black", ls="-.", lw=1.2)
Vx = 5 * 0.7 * (300 / 37.0) * 10.0 / gr[2]
assert abs(Vx - NUMS["fig8_crossover_visibility_m_300GHz_humid"]) < 0.01
ax.plot(Vx, gr[2], "o", color="black", ms=3.5)
ax.annotate(f"humid dust = rain\nat 300 GHz ($V$ ≈ {Vx:.0f} m)", (Vx, gr[2]), xytext=(600, 3.0), va="center", fontsize=6,
            arrowprops=dict(arrowstyle="-", color="0.3", lw=0.6))
ax.axvline(100, color="0.4", ls=":", lw=0.8)
ax.text(112, 28, "severe dust storm ($V$ = 100 m)", fontsize=6, color="0.3", va="center")
ax.set_xlabel("Visibility $V$ (m)"); ax.set_ylabel("Specific attenuation (dB/km)")
ax.set_xlim(10, 1e4); ax.set_ylim(3e-4, 60); ax.grid(alpha=.25, which="major")
hr = Line2D([], [], color="black", lw=1.2, ls="-.", label="rain, Dubai $R_{0.01}$")
ax.legend(handles=hd + [hr] + hu, loc="lower left", ncol=2, framealpha=0.95, columnspacing=0.8, fontsize=6)
fig.tight_layout(pad=0.3); save(fig, "fig08_dust")

# ------------------------------------------------------------------ Fig 9
r = rcsv("fig_p1i_baseline.csv")[1:]; rm = rcsv("fig_p1i_baseline_markers.csv")[1:]
fig, ax = plt.subplots(figsize=(W, 2.8))
hj, hrn, hpp = [], [], []
for cz in CLIM:
    a = np.array([[float(v) for v in rw[1:5]] for rw in r if rw[0] == cz]); m = np.array([[float(v) for v in rw[1:4]] for rw in rm if rw[0] == cz])
    sz = {"Dubai (arid)": 2.8, "Kuala Lumpur (trop)": 3.6, "Frankfurt (temp)": 4.8}[cz]; z = {"Dubai (arid)": 4, "Kuala Lumpur (trop)": 3, "Frankfurt (temp)": 2}[cz]
    j_, k_ = m[:, 1] > 0, m[:, 2] > 0; ok = (a[:, 3] > 0) & (a[:, 3] < 1.0)
    hj.append(curve(ax, a[:, 0], a[:, 1], m[j_, 0], m[j_, 1], CCOL[cz], "-", 1.3, CMRK[cz], True, sz, z, short(cz)))
    hrn.append(curve(ax, a[:, 0], a[:, 2], m[k_, 0], m[k_, 2], CCOL[cz], "--", 1.0, CMRK[cz], False, 3.5, z, short(cz)))
    hpp.append(curve(ax, a[ok, 0], a[ok, 3], color=CCOL[cz], ls=":", lw=1.2, z=z, label=short(cz)))
ax.set_yscale("log")
tier(ax, 0.1, 20.3, "99.9%", ha="right"); tier(ax, 0.01, 0.6, "99.99%")
ax.set_xlabel("Fade margin (dB)"); ax.set_ylabel("Unavailability (%)")
ax.set_ylim(1e-4, 30); ax.set_xlim(0.5, 20.5); ax.grid(alpha=.3, which="both"); ax.set_xticks(np.arange(2, 21, 2))
for x0, ttl, hh_ in ((0.005, "Joint outage", hj), (0.336, "Rain alone", hrn), (0.667, "P.530-19 prediction", hpp)):
    lg = ax.legend(handles=hh_, loc="upper left", bbox_to_anchor=(x0, 1.0), title=ttl, title_fontsize=6, fontsize=6, framealpha=0.95, handlelength=2.6, borderaxespad=0.35)
    lg.get_title().set_fontweight("bold"); ax.add_artist(lg)
ax.set_ylim(1e-4, 600); ax.set_yticks([10.0 ** k for k in range(-4, 3)])
fig.tight_layout(pad=0.3); save(fig, "fig09_rain_only")

# ------------------------------------------------------------------ Fig 10
from subthz_composite import CompositeLink, LinkBudget
IMP = dict(lam_bl=0.01, tau_bl=0.5, sigma_sway_mdeg=30.0, tau_sway_s=8.0, jitter_var_m2=0.02)
def mk(f, d, **ov):                                    # 56 x 56 half-wave array (40 dBi, 1.81 deg)
    kw = dict(IMP); kw.update(ov)
    L = CompositeLink(LinkBudget(Pt_dbm=5, Gt_dbi=40, Gr_dbi=40, B_hz=2e9, NF_db=10), f, d, N_array=56,
                      symrate_hz=2e9, climate="Dubai (arid)", mod_snr_req_db=8.0,
                      enable_blockage=True, enable_sway=True, enable_rain=True, **kw)
    L.block_excess_db, L.block_sigma_ln, L.block_cap_db = 8.0, 0.6, 35.0; L.p530_mode = "classical"
    return L
r = rcsv("fig_p1j_blocksens.csv"); hdr = r[0]; Jm = np.array([[float(v) for v in row] for row in r[1:]])
lfine = np.logspace(-3, np.log10(0.05), 40)
fig, ax = plt.subplots(figsize=(W, 2.5)); hh = []
for k, (b, f) in enumerate(zip(BANDS, (140e9, 220e9, 300e9))):
    ue = 100 - np.array([mk(f, 700.0, lam_bl=l).availability_exact() for l in lfine]) * 100
    chk = 100 - mk(f, 700.0, lam_bl=0.01).availability_exact() * 100
    assert abs(chk - Jm[3, 1 + k]) < 1e-9, (b, chk, Jm[3, 1 + k])           # engine = exported run
    hh.append(curve(ax, lfine, ue, Jm[:, 0], Jm[:, 4 + k], BCOL[b], "-", 1.3, BMRK[b], ms=4.5, label=b))
ax.set_xscale("log"); ax.set_yscale("log")
for t_, lbl in [(1, "99%"), (0.1, "99.9%"), (0.01, "99.99%")]: tier(ax, t_, 0.00105, lbl, 0.86, "top")
ax.set_xlabel(r"Blockage arrival rate $\lambda$ (s$^{-1}$)"); ax.set_ylabel("Unavailability (%)")
ax.set_xlim(0.0009, 0.06); ax.set_ylim(1e-3, 5); ax.grid(alpha=.3, which="both")
ax.legend(handles=hh, loc="lower right", framealpha=0.95, handlelength=3)
fig.tight_layout(pad=0.3); save(fig, "fig10_blockage_rate")

# ------------------------------------------------------------------ Fig 11 (stacked)
M16 = 16
COEF = {"BPSK": (1.0, 1.0, 1.0),
        "16QAM": ((4 / np.log2(M16)) * (1 - 1 / np.sqrt(M16)), np.sqrt(3 * np.log2(M16) / (2 * (M16 - 1))), 1.0)}
def ber_awgn(kind, gb):
    A_, B_, C_ = COEF[kind]; return 0.5 * A_ * erfc(B_ * np.sqrt(C_ * gb))
def ber_avg(kind, gb, beta, gmax=1.0):
    A_, B_, C_ = COEF[kind]; u = B_ * np.sqrt(C_ * gmax * gb)
    return (A_ / 2) / (gmax ** beta * (B_ ** 2 * C_ * gb) ** beta) * (
        u ** (2 * beta) * erfc(u) + gammainc(beta + 0.5, u ** 2) * gamma(beta + 0.5) / np.sqrt(np.pi))
rk = rcsv("fig_p1k_ber.csv"); hk = rk[0]; rk = rk[1:]
def mrows(panel, kind, beta, pb=None):
    out = [(float(w[4]), float(w[6]), float(w[5])) for w in rk if w[0] == panel and w[1] == kind and w[2] == beta
           and (pb is None or abs(float(w[3]) - pb) <= 1e-4 * max(pb, 1e-12))]
    return np.array(out)
gdB = np.linspace(0, 30, 301); gl = 10 ** (gdB / 10)
BETAS = [("31.6", "#2E75B6", r"$\beta$ = 31.6 ($\sigma_\theta$ = 0.03°, tracked)"),
         ("7.9", "#ED7D31", r"$\beta$ = 7.9 ($\sigma_\theta$ = 0.06°)"),
         ("2.0", "#C00000", r"$\beta$ = 2.0 ($\sigma_\theta$ = 0.12°, untracked)")]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(W, 5.2))
h11 = []
for kind, ls, mkr in (("BPSK", "-", "o"), ("16QAM", "--", "s")):
    for beta, col, lab in [("none", "0.45", "")] + BETAS:
        y = ber_awgn(kind, gl) if beta == "none" else ber_avg(kind, gl, float(beta))
        m = mrows("a", kind, beta)
        assert np.allclose(m[:, 2], ber_awgn(kind, 10 ** (m[:, 0] / 10)) if beta == "none"
                           else ber_avg(kind, 10 ** (m[:, 0] / 10), float(beta)), rtol=2e-4)
        name = "BPSK" if kind == "BPSK" else "16-QAM"
        h11.append(curve(a1, gdB, y, m[:, 0], m[:, 1], col, ls, 1.2, mkr, ms=3.5,
                         label=f"{name}, no pointing error" if beta == "none" else name + r", $\beta$ = " + beta))
a1.set_yscale("log")
a1.set_ylim(1e-7, 30); a1.set_yticks([10.0 ** k for k in range(-7, 0)]); a1.set_xlim(0, 30)
a1.set_xlabel(r"Reference SNR per bit before pointing loss $\bar{\gamma}_b$ (dB)"); a1.set_ylabel("Average BER, available state")
a1.grid(alpha=.3, which="both"); a1.legend(handles=h11, loc="upper right", ncol=2, fontsize=6, framealpha=0.95, columnspacing=0.8, handlelength=3)
pb_base = 0.01 * 0.5 / (1 + 0.01 * 0.5); h11b = []
for pb, col, lab, mkr in ((0.0, "0.3", "$p_b$ = 0 (available state only)", "o"), (1e-4, "#70AD47", "$p_b$ = 10$^{-4}$", "^"),
                          (1e-3, "#ED7D31", "$p_b$ = 10$^{-3}$", "s"),
                          (pb_base, "#C00000", r"$p_b \approx 5\times10^{-3}$ (baseline)", "D")):
    y = (1 - pb) * ber_avg("BPSK", gl, 31.6) + pb / 2
    m = mrows("b", "BPSK", "31.6", pb)
    assert len(m) and np.allclose(m[:, 2], (1 - pb) * ber_avg("BPSK", 10 ** (m[:, 0] / 10), 31.6) + pb / 2, rtol=2e-4)
    h11b.append(curve(a2, gdB, y, m[:, 0], m[:, 1], col, "-", 1.3, mkr, ms=3.5, label=lab))
a2.set_yscale("log")
a2.set_ylim(1e-7, 5); a2.set_yticks([10.0 ** k for k in range(-7, 0)]); a2.set_xlim(0, 30)
a2.set_xlabel(r"Reference SNR per bit before pointing loss $\bar{\gamma}_b$ (dB)"); a2.set_ylabel("Long-run BER including blockage")
a2.grid(alpha=.3, which="both"); a2.legend(handles=h11b, loc="upper right", framealpha=0.95, handlelength=3)
fig.tight_layout(pad=0.3, h_pad=1.6); label_below(a1, "(a)"); label_below(a2, "(b)")
fig.tight_layout(pad=0.3, h_pad=1.6); save(fig, "fig11_ber")
print("done")

"""Figs. 4 and 5.
Fig. 4: wind-coupled vs control rain-sway runs with identical rain statistics and an
        identical pointing trace in each pair; 64 pairs of 1e6 s for each beam
        (256 elements: 0.40 deg narrow beam; 56 elements: 1.8 deg beam).
Fig. 5: mixture-law curves (19) with time-series Monte-Carlo markers from explicitly
        constructed common-cause and independent blockage processes.
Outputs: numbers_fig45.json (Fig. 5 and the narrow beam), numbers_fig45_beam56.json (1.8 deg beam).
Usage: python3 fig45_v4.py OUT [quick|replot]"""
import os, sys, json, time, numpy as np
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from subthz_composite import CompositeLink, LinkBudget, blockage_series
OUT = sys.argv[1] if len(sys.argv) > 1 else "p1_out"
os.makedirs(OUT, exist_ok=True)
MODE = sys.argv[2] if len(sys.argv) > 2 else ""
QUICK = MODE == "quick"; REPLOT = MODE == "replot"
t0 = time.time(); NUM = {}
def log(m): print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)
lb = lambda: LinkBudget(Pt_dbm=5, Gt_dbi=40, Gr_dbi=40, B_hz=2e9, NF_db=10)
def ptxt(p): return "p < 10⁻⁶" if p < 1e-6 else f"p = {p:.2g}"

rhos = np.concatenate(([0.0], np.logspace(-4, np.log10(0.5), 300))); rho_m = np.array([0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5])
TAU_Z = 60.0     # mean dwell of the common-cause regime (s); stationary law does not depend on it
PBs = [0.005, 0.02]; TAU = 0.5; DT5 = 0.5; N5 = 2_000_000 if QUICK else 20_000_000
NCOL = {1: "#7F7F7F", 2: "#2E75B6", 3: "#C00000"}; NMRK = {1: "o", 2: "s", 3: "^"}; NLS = {1: ":", 2: "-", 3: "--"}
MSWEEP = [6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]   # Fig. 4 margin sweep (dB)
TIER = {"99.9%": 1e-3, "99.99%": 1e-4, "99.999%": 1e-5}

def plot_fig5(mc5, n5):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9), sharey=True)
    for ax, pb in zip(axes, PBs):
        for N in (1, 2, 3):
            ax.semilogy(rhos, rhos * pb + (1 - rhos) * pb ** N if N > 1 else np.full_like(rhos, pb),
                        NLS[N], color=NCOL[N], lw=1.8, label=f"N = {N}, β-factor model (19)")
            ym = np.array([mc5[(pb, r)][N - 1] for r in rho_m])
            ok = n5 * ym >= 30                          # only estimates with >= 30 outage samples
            ax.semilogy(rho_m[ok], ym[ok], NMRK[N], mfc="none", mec=NCOL[N], ms=7, mew=1.4,
                        label=f"N = {N}, time-series MC")
        for name, lev in TIER.items():
            ax.axhline(lev, color="gray", lw=0.8, ls="-."); ax.text(0.55, lev * 1.15, name, ha="right", fontsize=7, color="gray")
        ax.set_xlabel("Common-cause fraction ρ"); ax.set_title(f"Single-path blockage $p_b$ = {pb*100:g}%")
        ax.set_xscale("symlog", linthresh=1e-3, linscale=0.4); ax.set_xlim(-1e-4, 0.6)
        ax.set_xticks([0, 1e-3, 1e-2, 1e-1, 0.5]); ax.set_xticklabels(["0", "0.001", "0.01", "0.1", "0.5"])
        ax.grid(alpha=0.3, which="both"); ax.set_ylim(1e-7, 5e-2)
    axes[0].set_ylabel("Blockage outage probability")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Blockage-only path diversity: lines β-factor mixture (19), markers time-series Monte-Carlo of the same law\n"
                 "(markers shown where at least 30 joint-outage samples occur)", fontsize=10)
    fig.tight_layout(rect=(0, 0.11, 1, 1)); fig.savefig(f"{OUT}/fig_p1e_diversity.png", dpi=140); plt.close(fig)

def fig4_stats(R):
    def paired(a, b):
        t, p = stats.ttest_rel(R[:, a], R[:, b]); return float(t), float(p)
    S = {}
    S["t_sway"], S["p_sway"] = paired(0, 1); S["t_rain_added"], S["p_rain_added"] = paired(2, 3)
    S["t_ep"], S["p_ep"] = paired(4, 5); S["t_total"], S["p_total"] = paired(6, 7)
    S["sway_c"], S["sway_d"] = R[:, 0].mean(), R[:, 1].mean()
    rel = lambda a, b: 100 * (R[:, a].sum() / R[:, b].sum() - 1)
    S["rel_rain_added_pct"], S["rel_episodes_pct"], S["rel_total_pct"] = rel(2, 3), rel(4, 5), rel(6, 7)
    S["rain_added_outage_c_pct"], S["rain_added_outage_d_pct"] = 100 * R[:, 2].mean(), 100 * R[:, 3].mean()
    S["total_outage_c_pct"], S["total_outage_d_pct"] = 100 * R[:, 6].mean(), 100 * R[:, 7].mean()
    S["sway_only_outage_pct"] = 100 * R[:, 9].mean(); S["wet_hours_total"] = float(R[:, 8].sum())
    return S

def plot_fig4(R, T4, SW, tag="", hpbw="0.40°"):
    S = fig4_stats(R); n = R.shape[0]; se = lambda x: x.std(ddof=1) / np.sqrt(n)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.5, 4.5), gridspec_kw=dict(width_ratios=[1, 1.4]))
    axL.bar([0, 1], [S["sway_c"], S["sway_d"]], 0.55, color=["#C00000", "#8FAADC"], edgecolor="k", lw=0.6,
            yerr=[se(R[:, 0]), se(R[:, 1])], capsize=5)
    for i, v in enumerate([S["sway_c"], S["sway_d"]]): axL.text(i, v * 0.5, f"{v:.1f} dB", ha="center", va="center", fontsize=9, color="w")
    axL.set_xticks([0, 1]); axL.set_xticklabels(["Coupled\n(shared wind)", "Decoupled\n(independent wind)"])
    axL.set_ylabel("Mean sway loss when rain fade > 0.5 dB (dB)")
    axL.set_title(f"Mechanism (+{S['sway_c']-S['sway_d']:.1f} dB, paired t = {S['t_sway']:.1f}, {ptxt(S['p_sway'])})", fontsize=9.5)
    axL.grid(alpha=0.3, axis="y")
    Ms = np.array(MSWEEP); d = 100 * (SW[:, :, 0] - SW[:, :, 1])          # pp, seeds x margins
    m_ = d.mean(0); ci = stats.t.ppf(0.975, n - 1) * d.std(0, ddof=1) / np.sqrt(n)
    dC = 100 * (SW[:, :, 3] - SW[:, :, 4]).mean(0)
    axR.errorbar(Ms, m_, yerr=ci, fmt="o-", color="#C00000", capsize=4, label="total outage, coupled − decoupled (95% paired CI)")
    axR.plot(Ms, dC, "s--", color="#2E75B6", mfc="none", label="of which sub-threshold-sum event C")
    axR.axhline(0, color="k", lw=0.8)
    axR.set_xlabel("Fade margin M (dB)"); axR.set_ylabel("Difference in outage (percentage points)")
    axR.set_title("Effect on availability depends on margin", fontsize=9.5)
    axR.legend(fontsize=7.5, loc="lower right"); axR.grid(alpha=0.3)
    fig.suptitle(f"Synthetic wind-driven rain–sway coupling, 300 GHz, 700 m, Dubai scenario, {hpbw} beam (σ_s = 0.12°, untracked; identical sway in each pair)\n"
                 f"{n} paired seeds × {T4/86400:.1f} days; {S['wet_hours_total']:.0f} h of rain in total", fontsize=9.5)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_p1d_coupling{tag}.png", dpi=140); plt.close(fig)
    with open(f"{OUT}/fig_p1d_coupling{tag}.csv", "w") as fh:
        fh.write("margin_dB,total_c_minus_d_pp_mean,ci95_pp,eventC_c_minus_d_pp,total_c_%,total_d_%,rain_added_c_%,rain_added_d_%\n")
        for j, M in enumerate(Ms):
            fh.write(f"{M},{m_[j]:.6f},{ci[j]:.6f},{dC[j]:.6f},{100*SW[:,j,0].mean():.6f},{100*SW[:,j,1].mean():.6f},"
                     f"{100*(SW[:,j,0]-SW[:,j,2]).mean():.6f},{100*(SW[:,j,1]-SW[:,j,2]).mean():.6f}\n")
    S["sweep_mean_pp"] = m_.tolist(); S["sweep_ci_pp"] = ci.tolist(); S["sweep_eventC_pp"] = dC.tolist()
    S["sweep_rain_added_rel_pct"] = (100 * ((SW[:, :, 0] - SW[:, :, 2]).sum(0) / (SW[:, :, 1] - SW[:, :, 2]).sum(0) - 1)).tolist()
    return S

if REPLOT:
    J = json.load(open(f"{OUT}/numbers_fig45.json"))
    mc5 = {(float(k.split("_")[0]), float(k.split("_")[1])): v for k, v in J["fig5_mc"].items()}
    plot_fig5(mc5, J.get("fig5_n", 20_000_000))
    S = plot_fig4(np.array(J["fig4_rows"]), J["fig4"]["T_s"], np.array(J["fig4_sweep"]))
    J = json.load(open(f"{OUT}/numbers_fig45_beam56.json"))
    S = plot_fig4(np.array(J["fig4_rows"]), J["fig4"]["T_s"], np.array(J["fig4_sweep"]), "_beam56", "1.8°")
    log("replotted"); sys.exit(0)

# ------------------------------------------------------------------ Fig 5
mc5 = {}
for pb in PBs:
    lam = pb / (1 - pb) / TAU                     # renewal: p = lam*tau/(1+lam*tau)
    for r in rho_m:
        rng = np.random.default_rng(int(1000 * pb) * 100 + int(100 * r))
        # Common-regime mixture whose stationary law is exactly (19): a regime
        # process Z (occupancy rho) selects either one common blockage process C
        # (occupancy p) shared by all paths, or N independent processes I_n
        # (occupancy p each). Path n is blocked when (Z and C) or (not Z and I_n).
        if r > 0:
            lz = r / (1 - r) / TAU_Z if r < 1 else 1e9
            Z = blockage_series(N5, DT5, lz, TAU_Z, rng)
        else:
            Z = np.zeros(N5, bool)
        C = blockage_series(N5, DT5, lam, TAU, rng)
        paths = [(Z & C) | (~Z & blockage_series(N5, DT5, lam, TAU, rng)) for _ in range(3)]
        p1 = paths[0].mean(); j2 = (paths[0] & paths[1]).mean(); j3 = (paths[0] & paths[1] & paths[2]).mean()
        mc5[(pb, r)] = (p1, j2, j3)
    log(f"fig5 pb={pb}: " + ", ".join(f"rho={r:.2f}: p1={mc5[(pb,r)][0]:.5f} N2={mc5[(pb,r)][1]:.3e} N3={mc5[(pb,r)][2]:.3e}" for r in rho_m))
plot_fig5(mc5, N5)
r02 = mc5[(0.005, 0.2)]
NUM["fig5_spot_rho0.2_pb0.5"] = dict(p1=r02[0], joint_mc=r02[1], pred=0.2 * 0.005 + 0.8 * 0.005 ** 2)
NUM["fig5_mc"] = {f"{pb}_{r}": mc5[(pb, r)] for pb in PBs for r in rho_m}; NUM["fig5_n"] = N5
log(f"fig5 spot {NUM['fig5_spot_rho0.2_pb0.5']}")

# ------------------------------------------------------------------ Fig 4
f4, d4, clim4 = 300e9, 700.0, "Dubai (arid)"
s0 = CompositeLink(lb(), f4, d4, N_array=256, symrate_hz=2e9, climate=clim4,
                   enable_blockage=False, enable_sway=False, enable_rain=False).static_snr_db()
NSEED = 4 if QUICK else 64; T4 = 2e5 if QUICK else 1e6
def run_fig4(nel):
    """Paired runs for an array with nel elements per side; returns per-seed rows and the margin sweep."""
    kw4 = dict(N_array=nel, symrate_hz=2e9, climate=clim4, mod_snr_req_db=s0 - 6.0, lam_bl=0.0, tau_bl=1.0,
               sigma_sway_mdeg=120.0, tau_sway_s=6.0, jitter_var_m2=0.02, enable_blockage=False, enable_sway=True,
               enable_rain=True, wind_coupling=True, rain_wind_gain=1.5, sway_wind_gain=2.5, tau_wind_s=900.0)
    rows = []; SWEEP = []
    for sd in range(NSEED):
        L = CompositeLink(lb(), f4, d4, **kw4)
        mc, cc = L.simulate(T_s=T4, dt=0.2, seed=3000 + sd, return_components=True)
        md, cd = L.simulate(T_s=T4, dt=0.2, seed=3000 + sd, coupled_override=False, return_components=True)
        assert np.array_equal(cc["gain_loss_db"], cd["gain_loss_db"])      # identical sway in the pair
        msw = mc + cc["rain_db"]                                             # same link without rain
        rc = cc["rain_db"] > 0.5; rd = cd["rain_db"] > 0.5
        swc = float((-cc["gain_loss_db"][rc]).mean()); swd = float((-cd["gain_loss_db"][rd]).mean())
        o_sw = float(np.mean(msw < 0))
        oc = float(np.mean(mc < 0)); od = float(np.mean(md < 0))
        ec = int(np.sum(np.diff((mc < 0).astype(int)) == 1)); ed = int(np.sum(np.diff((md < 0).astype(int)) == 1))
        nst = float(np.mean(cc["rain_db"] > 0) * T4 / 3600.0)
        rows.append((swc, swd, oc - o_sw, od - o_sw, ec, ed, oc, od, nst, o_sw))
        # margin sweep on the same paired traces: total outage, rain-added outage,
        # and the sub-threshold-sum event C = {S<=M, R<=M, S+R>M}
        Sc, Rc, Rd = -cc["gain_loss_db"], cc["rain_db"], cd["rain_db"]
        swp = []
        for M in MSWEEP:
            dM = M - 6.0
            tc_ = np.mean(mc + dM < 0); td_ = np.mean(md + dM < 0); ts_ = np.mean(msw + dM < 0)
            Cc = np.mean((Sc <= M) & (Rc <= M) & (Sc + Rc > M)); Cd = np.mean((Sc <= M) & (Rd <= M) & (Sc + Rd > M))
            swp.append((tc_, td_, ts_, Cc, Cd))
        SWEEP.append(swp)
        log(f"fig4 {nel} elements, seed {sd}: sway {swc:.2f}/{swd:.2f} dB, rain-added outage {100*(oc-o_sw):.4f}/{100*(od-o_sw):.4f} %, "
            f"total {100*oc:.3f}/{100*od:.3f} %, episodes {ec}/{ed}, wet {nst:.1f} h")
        del mc, cc, md, cd, msw
    return np.array(rows, float), np.array(SWEEP)        # seeds x 10, seeds x margins x 5
for nel, tag, hpbw in ((256, "", "0.40°"), (56, "_beam56", "1.8°")):
    R, SW = run_fig4(nel); S = plot_fig4(R, T4, SW, tag, hpbw)
    N4 = dict(NUM) if nel == 256 else {}
    N4["fig4"] = dict(seeds=NSEED, T_s=T4, elements=nel, **S); N4["fig4_rows"] = R.tolist()
    N4["fig4_sweep_margins"] = MSWEEP; N4["fig4_sweep"] = SW.tolist()
    log(f"fig4 {hpbw} beam: {N4['fig4']}")
    json.dump(N4, open(f"{OUT}/numbers_fig45{tag}.json", "w"), indent=1, default=float)
log("done")

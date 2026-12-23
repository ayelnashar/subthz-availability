"""Fig. 11 (0.40 deg beam): every curve carries bit-level Monte-Carlo markers.
Lines: closed form (30) / (31) with the unified BER (26), Table VI coefficients
(square M-QAM uses the nearest-neighbour form A = (4/log2 M)(1 - 1/sqrt M)).
Markers: random bits -> Gray mapping -> sqrt(g)-scaled symbols + AWGN -> coherent
decisions (perfect CSI) -> error counting. g drawn per symbol from (29);
blockage (panel b): each bit blocked with prob p_b -> uninformed decision."""
import numpy as np, csv, os, time, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import erfc, gammainc, gamma

OUT = sys.argv[1] if len(sys.argv) > 1 else "../p1_out"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(2026)
t0 = time.time()
M16 = 16
COEF = {'BPSK': (1.0, 1.0, 1.0),
        '16QAM': ((4 / np.log2(M16)) * (1 - 1 / np.sqrt(M16)), np.sqrt(3 * np.log2(M16) / (2 * (M16 - 1))), 1.0)}

def ber_awgn(kind, gb):
    A, B, C = COEF[kind]; return 0.5 * A * erfc(B * np.sqrt(C * gb))
def ber_avg(kind, gb, beta, gmax=1.0):
    A, B, C = COEF[kind]; u = B * np.sqrt(C * gmax * gb)
    return (A / 2) / (gmax ** beta * (B ** 2 * C * gb) ** beta) * (
        u ** (2 * beta) * erfc(u) + gammainc(beta + 0.5, u ** 2) * gamma(beta + 0.5) / np.sqrt(np.pi))

def draw_g(n, beta):
    return np.ones(n) if beta is None else rng.random(n) ** (1.0 / beta)

def sim_bpsk(gb, beta, nbits, pb=0.0, chunk=4_000_000):
    err = 0; done = 0; sig = np.sqrt(1.0 / (2 * gb))          # Eb = 1, N0 = 1/gb
    while done < nbits:
        n = min(chunk, nbits - done)
        b = rng.integers(0, 2, n); s = 1.0 - 2.0 * b
        g = draw_g(n, beta)
        y = np.sqrt(g) * s + sig * rng.standard_normal(n)
        bh = (y < 0).astype(np.int64)
        if pb > 0:
            blk = rng.random(n) < pb
            bh[blk] = rng.integers(0, 2, int(blk.sum()))          # uninformed decision
        err += int(np.count_nonzero(bh != b)); done += n
    return err / nbits, err

GRAY = {(0, 0): -3, (0, 1): -1, (1, 1): 1, (1, 0): 3}
LV = np.array([-3, -1, 1, 3]); LVB = np.array([[0, 0], [0, 1], [1, 1], [1, 0]])
def pam4(b0, b1): return np.where(b0 == 0, np.where(b1 == 0, -3, -1), np.where(b1 == 1, 1, 3)).astype(float)
def dem4(r):
    idx = np.digitize(r, [-2, 0, 2]); return LVB[idx, 0], LVB[idx, 1]
def sim_16qam(gb, beta, nbits, chunk=4_000_000):
    err = 0; done = 0; Eb = 10.0 / 4.0; sig = np.sqrt(Eb / gb / 2.0)   # Es = 10, per-dim var N0/2
    while done < nbits:
        ns = max(1, -(-min(chunk, nbits - done) // 4))
        b = rng.integers(0, 2, (ns, 4))
        a = np.sqrt(draw_g(ns, beta))
        yi = a * pam4(b[:, 0], b[:, 1]) + sig * rng.standard_normal(ns)
        yq = a * pam4(b[:, 2], b[:, 3]) + sig * rng.standard_normal(ns)
        d0, d1 = dem4(yi / a); d2, d3 = dem4(yq / a)                       # perfect CSI
        err += int((d0 != b[:, 0]).sum() + (d1 != b[:, 1]).sum() + (d2 != b[:, 2]).sum() + (d3 != b[:, 3]).sum())
        done += ns * 4
    return err / done, err

def nbits_for(p):            # ~400 expected errors, capped
    return int(np.clip(400 / max(p, 1e-12), 2e5, 4e8))

gdB = np.linspace(0, 30, 151); gl = 10 ** (gdB / 10)
mk_dB = np.arange(0, 25.1, 2.5)
BETAS = [(31.6, "#2E75B6", r"$\beta$=31.6 ($\sigma_\theta$=0.03°, tracked)"),
         (7.9, "#ED7D31", r"$\beta$=7.9 ($\sigma_\theta$=0.06°)"),
         (2.0, "#C00000", r"$\beta$=2.0 ($\sigma_\theta$=0.12°, untracked)")]
rows = []; dev = []
fig, (axL, axR) = plt.subplots(1, 2, figsize=(10, 4.6))
for kind, ls, mkr in (("BPSK", "-", "o"), ("16QAM", "--", "s")):
    sim = sim_bpsk if kind == "BPSK" else sim_16qam
    curves = [(None, "0.45", f"{kind} no misalignment")] + [(b, c, l) for b, c, l in BETAS]
    for beta, col, lab in curves:
        y = ber_awgn(kind, gl) if beta is None else ber_avg(kind, gl, beta)
        axL.semilogy(gdB, y, ls, color=col, lw=1.6 if beta else 1.2,
                     label=(lab if kind == "BPSK" else (f"{kind} no misalignment" if beta is None else None)))
        xs, ys = [], []
        for d in mk_dB:
            gb = 10 ** (d / 10)
            p = float(ber_awgn(kind, gb) if beta is None else ber_avg(kind, gb, beta))
            if p < 1e-6: continue
            sim_p, e = sim(gb, beta, nbits_for(p))
            xs.append(d); ys.append(sim_p); rows.append(["a", kind, beta if beta else "none", 0.0, d, p, sim_p, e])
            if e >= 100: dev.append(abs(sim_p - p) / p)
        axL.semilogy(xs, ys, mkr, mfc="none", mec=col, ms=5.5, mew=1.2)
    print(f"[{time.time()-t0:5.1f}s] panel a {kind} done", flush=True)
axL.set_ylim(1e-7, 20); axL.set_yticks([10.0**k for k in range(-7, 0)]); axL.set_xlim(0, 30)
axL.set_xlabel(r"Reference SNR per bit before pointing loss $\bar\gamma_b$ (dB)"); axL.set_ylabel("Average BER, available state")
axL.set_title("(a) Gaussian pointing model ($g_{max}$=1): analysis (lines) vs bit-level MC (markers)\nsolid/○ = BPSK, dashed/□ = 16-QAM",
              fontsize=9.5)
axL.grid(alpha=.3, which="both"); axL.legend(fontsize=6.8, loc="upper right")

pb_base = 0.01 * 0.5 / (1 + 0.01 * 0.5)
for pb, col, lab, mkr in ((0, "0.3", "$p_b$=0 (available state only)", "o"),
                          (1e-4, "#70AD47", "$p_b$=10$^{-4}$", "^"),
                          (1e-3, "#ED7D31", "$p_b$=10$^{-3}$", "s"),
                          (pb_base, "#C00000", r"$p_b\approx5\times10^{-3}$ (this paper's baseline)", "D")):
    y = (1 - pb) * ber_avg("BPSK", gl, 31.6) + pb / 2
    axR.semilogy(gdB, y, "-", color=col, lw=1.8, label=lab)
    if pb > 0: axR.axhline(pb / 2, color=col, ls=":", lw=0.8)
    xs, ys = [], []
    for d in mk_dB:
        gb = 10 ** (d / 10)
        p = float((1 - pb) * ber_avg("BPSK", gb, 31.6) + pb / 2)
        if p < 1e-6: continue
        sim_p, e = sim_bpsk(gb, 31.6, nbits_for(p), pb=pb)
        xs.append(d); ys.append(sim_p); rows.append(["b", "BPSK", 31.6, pb, d, p, sim_p, e])
        if e >= 100: dev.append(abs(sim_p - p) / p)
    axR.semilogy(xs, ys, mkr, mfc="none", mec=col, ms=5.5, mew=1.2)
print(f"[{time.time()-t0:5.1f}s] panel b done", flush=True)
axR.set_ylim(1e-7, 0.5); axR.set_xlim(0, 30)
axR.set_xlabel(r"Reference SNR per bit before pointing loss $\bar\gamma_b$ (dB)"); axR.set_ylabel("Long-run BER including blockage")
axR.set_title("(b) Blocked symbols as erasures with random decisions: floor $p_b/2$\n(BPSK, $\\beta$=31.6; analysis lines, bit-level MC markers)", fontsize=9.5)
axR.grid(alpha=.3, which="both"); axR.legend(fontsize=7.5, loc="upper right")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_p1k_ber.png", dpi=140); plt.close(fig)

from scipy.stats import beta as _beta
with open(f"{OUT}/fig_p1k_ber.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["panel", "modulation", "beta", "p_b", "gamma_b_dB", "analysis_BER", "bitlevel_MC_BER", "errors_counted",
                "bits", "CP95_low", "CP95_high"])
    for r in rows:
        nb_ = int(round(r[7] / r[6])) if r[6] > 0 else 0
        lo_ = _beta.ppf(0.025, r[7], nb_ - r[7] + 1) if r[7] > 0 else 0.0
        hi_ = _beta.ppf(0.975, r[7] + 1, nb_ - r[7]) if nb_ > r[7] else 1.0
        w.writerow([r[0], r[1], r[2], f"{r[3]:.4e}", r[4], f"{r[5]:.4e}", f"{r[6]:.4e}", r[7], nb_, f"{lo_:.4e}", f"{hi_:.4e}"])
print(f"markers: {len(rows)} points, max |MC-analysis|/analysis = {max(dev)*100:.1f}% over {len(dev)} points with >=100 errors")

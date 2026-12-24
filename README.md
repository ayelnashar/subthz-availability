# subthz-availability

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ayelnashar/subthz-availability/blob/main/notebook/P1_Availability_Simulator.ipynb)

This repository holds the simulator, stored results and figure scripts for:

A. Elnashar, M. Shehata, M. Alhaj, S. Muhaidat and M. Uysal, "Availability-Constrained Link Design for Fixed Sub-THz Backhaul: Joint Effects of Blockage, Misalignment, and Atmospheric Attenuation," submitted to *IEEE Open Journal of the Communications Society*.

The engine is a composite time-series availability model for fixed point-to-point links at 140, 220 and 300 GHz. It puts three impairments on one clock:

- renewal blockage with finite event depth;
- fast jitter and correlated tower sway on a half-wave array;
- ITU-R P.676 gaseous attenuation, plus P.838-3 rain on a synthetic rain process calibrated to the site 0.01% rate.

Independent-loss availability is computed by numerical stationary convolution on a 0.001 dB grid and checked by rain-stratified Monte-Carlo simulation.

Two pointing beams are used at the same 40 dBi gain:

- **1.8° beam (main case):** 56 × 56 elements, 39.9 dBi;
- **0.40° beam (narrow-beam case):** 256 elements in one plane, used in the wind test, Fig. 11 and Section IV-J.

The link inputs are the stated scenario assumptions of the paper. The only measured data are the published 156 GHz rain statistics in `simulator/rain_measurements.py` (Zenodo, doi: 10.5281/zenodo.7816983, CC BY 4.0), used to test the rain attenuation calculation.

## Layout

| Path | Contents |
|---|---|
| `docs/index.html` | Sub-THz Link Designer: interactive browser tool, one self-contained page |
| `notebook/P1_Availability_Simulator.ipynb` | Notebook with all figures and tables of the paper, followed by the complete simulator (engine, validation, appendices). `QUICK = True` gives a short run with fewer samples. |
| `simulator/subthz_composite.py` | Engine: link budget, ITU-R P.676 / P.838 / P.530 / P.837 terms, blockage, sway, rain and wind processes, validation checks (`__main__`) |
| `simulator/figs_v7.py` | Figs. 1–3, 6 and 8–10, Tables 4 and 6, for either beam |
| `simulator/throughput.py` | Fig. 7 and Table 5: gross rate versus distance for one stream, two polarizations and 4 × 4 line-of-sight MIMO |
| `simulator/fig45_v4.py` | Fig. 4 (paired wind-coupling experiment, 64 pairs per beam) and Fig. 5 (diversity) |
| `simulator/beam_checks.py` | Beam gain and width, two-plane pointing, blockage-depth cap and BER penalty for both beams |
| `simulator/rain_measurements.py` | Rain attenuation calculation against measured attenuation in Milan and Athens |
| `simulator/fig11_v7.py` | Fig. 11 (closed-form BER vs bit-level Monte-Carlo) |
| `simulator/verify_misalignment.py`, `simulator/regime.py` | Section IV-I checks: exact captured fraction and aperture regime |
| `results/` | Stored full-run outputs used in the paper: `numbers_v8.json`, `numbers_fig45.json`, `numbers_fig45_beam56.json`, check JSON files, per-figure CSVs, `table_depth_sensitivity.csv`, run log `full_run_v8.log`. `results/narrow_beam/` holds the same outputs for the 0.40° beam |
| `scripts/figs_ojcoms.py` | Redraws the 11 journal figures from `results/` at column width |
| `figures/` | Journal figures (PNG 600 dpi and vector PDF) |
| `tests/` | Regression test: the browser tool must give the same results as the Python simulator and the paper |

## Interactive link designer

**Open the tool:** https://ayelnashar.github.io/subthz-availability/

It designs one fixed link from 90 to 350 GHz for any city or pair of coordinates. All parameters can be changed: climate, distance, antenna heights, obstacles, frequency, bandwidth, power, antennas, streams, blockage, mast motion and backup paths. The page shows a side view of the link, the power budget, availability, the rate held for the target share of the year, the longest distance and the power or antenna size that meets the target.

`docs/index.html` also runs offline in any modern browser. The street map needs the published page. City values come from ITU-R P.837-8, P.1510 and P.2145. The ITU-R map files are not included; `R001.TXT` from ITU-R P.837-8 can be opened in the tool to read the rain rate at exact coordinates.

```bash
node tests/check_browser.js       # browser model against the simulator (200 random links), Tables 4 and 5, and special cases
python3 tests/make_reference.py   # rewrites the reference values with the Python simulator
```

## Running

```bash
pip install -r requirements.txt

# journal figures from the stored results (about one minute)
python3 scripts/figs_ojcoms.py results simulator figures

# full recomputation (long; the Fig. 4 coupling cell dominates)
cd simulator
python3 subthz_composite.py          # validation checks
python3 figs_v7.py ../out                      # 1.8° beam
python3 figs_v7.py ../out/narrow_beam full 256  # 0.40° beam
python3 throughput.py ../out                    # about 3 minutes
python3 fig45_v4.py ../out
python3 fig11_v7.py ../out
python3 beam_checks.py ../out
python3 rain_measurements.py ../out
```

The notebook opens with Figures 1–11 and Tables 1–9 of the paper (Part 1). Part 2 is the complete simulator: it recalculates the results and draws the figures and tables from the new run. Use the "Open in Colab" button above to run it in the browser without installation. With `QUICK = True` the whole notebook takes about 10 minutes on two processor cores; the full run takes more than an hour. The numbers in the paper come from the run recorded in `results/full_run_v8.log`.

Tested with Python 3.13, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11.

## Mapping to the paper

| Paper item | Source |
|---|---|
| Figs. 1–2, Table 4 | `numbers_v8.json` (`fig1`, `fig2`), `fig_p1a_*.csv`, `fig_p1b_*.csv` |
| Fig. 3 | `fig_p1c_*.csv`, `numbers_v8.json` (`fig3_*`) |
| Fig. 4 | `numbers_fig45.json` (`fig4`, 0.40° beam), `numbers_fig45_beam56.json` (1.8° beam), `fig_p1d_coupling*.csv` |
| Fig. 5 | `numbers_fig45.json` (`fig5_*`) |
| Fig. 6 | `fig_p1f_*.csv`, `numbers_v8.json` (`fig6`) |
| Fig. 7 | `fig_throughput_steps.csv` |
| Table 5, Section IV-F | `throughput.json` |
| Fig. 8 | `fig_p1h_dust.csv`, `numbers_v8.json` (`fig8_crossover_visibility_m_300GHz_humid`) |
| Fig. 9 | `fig_p1i_*.csv`, `numbers_v8.json` (`fig9`) |
| Fig. 10 | `fig_p1j_blocksens.csv`, `numbers_v8.json` (`fig10`, `fig10_mc`) |
| Table 6 | `table_depth_sensitivity.csv`, `numbers_v8.json` (`depth_sensitivity`) |
| Fig. 11 | `fig_p1k_ber.csv` |
| Table 8, Section IV-J | `narrow_beam/numbers_v8.json`, `numbers_fig45*.json`, `beam_checks.json` |
| Section III-E gain, beamwidth and two-plane check | `beam_checks.json` |
| Section IV-I checks | `misalignment_verification.json`, `aperture_regime.json` |
| Section VI near-field check | `nearfield_sensitivity.json` |
| Section III-H validation | `full_run_v8.log`, `rain_measurements.json` (vertical polarization; the log holds the earlier comparison with horizontal polarization) |

## License

MIT. See `LICENSE`. The institution logos in `docs/index.html` belong to their owners and are not covered by it. The measured 156 GHz rain statistics in `simulator/rain_measurements.py` are CC BY 4.0 (doi: 10.5281/zenodo.7816983).

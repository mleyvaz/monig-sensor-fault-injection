# Pre-registration — Experiment 48 (NEL-2 v11): known-truth fault injection on two real sensor networks

Written 2026-11-07 and committed **before** any script of `experiments/48_nel2_v11_injection/` is written or run.
The manuscript reports only the analyses fixed here as primary; anything else is labelled exploratory and kept out of
the main text.

**What is already known (not blind).** The author has seen the results of experiments 20–47 on the same two systems,
including an 8-window injection on SensEURCity seed 0 (exp. 47, task 2). The hypotheses below are informed by them.
What is new here: (i) fresh injection windows that do not overlap the exp. 47 windows; (ii) a second system (Intel
Lab) under injection; (iii) all three seeds of SensEURCity; (iv) a majority/common-mode condition; (v) belief-function
rules. None of the new numbers has been computed.

## 1. Question

When one sensor of a redundant array fails, does weighting the sources by the Normal-Inverse-Gamma (NIG) evidence each
one reports (closed-form MoNIG fusion) protect the fused estimate, compared with rules that use no fault labels (the
median; belief-function rules with discounting learned from inter-source agreement)? And how much of the advantage of
an input-validity gate followed by the median survives without the gate?

Fault labels are **known by construction** (source, onset, type and size of the injected fault). No label depends on
the gate's criterion or on any rule's output.

## 2. Systems, models and runs (no retraining of anything except the Intel DER sources)

* **SensEURCity Zagreb, NO2** (14 co-located low-cost units, reference analyser; van Poppel et al. 2023). Directions D1
  (train 2020, test 2021) and D2 (reverse), seeds 0, 1, 2: the saved per-source deep evidential regression (DER) models
  of exp. 47 (`results/models/s8_<D>_seed<s>.pt`). Each window's uninjected per-source outputs must reproduce the exp. 46
  outputs (max abs difference < 1e-6), otherwise the window is dropped and reported.
* **Intel Berkeley Lab, temperature** (5 neighbouring motes predict a target mote; targets 31, 45, 47; origins 0, 1, 2;
  seeds 0, 1, 2 = 27 runs). The five DER sources are retrained with the exp. 20/47 code and seeds (`r16.train`, 5,000
  training rows, 200 epochs); each run must reproduce the exp. 46 test outputs `G` (max abs difference < 1e-6) or it is
  excluded and reported. Gate thresholds `thr` and Brooks–Iyengar half-widths `hw` are those saved by exp. 46.

## 3. Windows

* **SensEURCity:** L = 120 consecutive test minutes (gaps <= 2 min), every unit present and with no provider flag;
  windows must not overlap the 8 exp. 47 windows of that direction (start distance >= L); W = 16 non-overlapping windows
  per direction drawn with `numpy.random.default_rng(4800)` (D1) / `(4900)` (D2) from the eligible starts; the same
  windows serve the three seeds. If fewer than 16 exist, all are used and the number is reported.
* **Intel:** L = 60 consecutive test rows (epoch gap <= 4 between rows), all five sources valid under the operational
  rule; W = 8 non-overlapping windows per (target, origin), `default_rng(4810 + 100 * target_index + 10 * origin)`;
  same windows for the three seeds; fewer if not available (reported).

## 4. Injected faults

On the source's primary raw input (SensEURCity: `NO2_B43F_P1`, feature 0; Intel: temperature, feature 0), before
standardisation; delta = sign x m x sd of that feature on the source's training rows; m in {2, 5, 10}; sign drawn once
per (window, source) with `default_rng(seed_w + 1)`, shared by all fault types.

* **Single-source faults** (every source of every window, one at a time): step (x + delta throughout), spikes (x + delta
  on a random 5 % of rows, positions fixed per (window, source), rng seed_w + 1), linear drift (x + delta * i / L), stuck
  (x frozen at the window's first value; no m). 10 settings.
* **Majority common-mode faults** (boundary condition): per window, f = 3 of 5 (Intel) / 8 of 14 (SensEURCity) sources
  drawn with `default_rng(seed_w + 2)` receive the same-signed fault (sign of the first chosen source): step m = 5 and
  drift m = 5. 2 settings.

## 5. Rules (all computed from the same per-source NIG outputs (G, nu, alpha, beta); none uses a fault label)

| Code | Rule |
|---|---|
| MoNIG | closed-form MoNIG fusion, post hoc (Ma et al. 2021); location = nu-weighted mean |
| mean, median, huber | unweighted mean; median; Huber M-estimate (k = 1.345, MAD scale) |
| gate_median | median of the sources whose standardised inputs stay within the 99.9 % validation max-|z| threshold (all kept if none does) |
| brooks_iyengar | Brooks–Iyengar-style interval fusion with the exp. 46 half-widths |
| DS_dempster | Dempster's rule on Bayesian mass functions, no discounting |
| DS_agree | contextual Shafer discounting with rate learned from inter-source agreement, then Dempster's rule |
| DS_murphy | Murphy (2000): average of the mass functions, combined K - 1 times with Dempster's rule |
| DS_deng | Deng et al. (2004): credibility-weighted average (Jousselme distance), combined K - 1 times with Dempster's rule |

**Belief-function construction (fixed).** Per row, the frame is B = 256 equal bins on
[min_k(G_k - 4 s_k), max_k(G_k + 4 s_k)], with s_k^2 = beta_k (1 + nu_k) / (nu_k (alpha_k - 1)) (NIG predictive
variance; Gaussian moment-matched predictive). Source k's Bayesian mass p_k(b) = Gaussian probability of bin b,
renormalised on the frame, floored at 1e-12 and renormalised (the floor is declared; it acts like a negligible discount).
* DS_dempster: m(b) proportional to prod_k p_k(b).
* DS_agree: d_k(t) = |G_k(t) - median_{j != k} G_j(t)|; scale c_k = 95th percentile of d_k over the run's test rows
  outside all injection windows (no labels); reliability r_k(t) = exp(-0.5 (d_k / c_k)^2), clipped to [0, 1 - 1e-9];
  discounted mass r_k p_k(b) on {b} and 1 - r_k on the frame; Dempster's rule; singleton masses
  m(b) proportional to prod_k (1 - r_k + r_k p_k(b)) - prod_k (1 - r_k) (computed in the log domain).
* DS_murphy: m(b) proportional to (mean_k p_k(b))^K. DS_deng: Jousselme distance between Bayesian masses
  d_ij = sqrt(0.5 sum_b (p_i(b) - p_j(b))^2), similarity 1 - d_ij, support = row sum without the diagonal,
  credibility = normalised support, m(b) proportional to (sum_i crd_i p_i(b))^K.
* **Point estimate** for every belief-function rule: mean of the bin centres under the normalised singleton masses.
  Yager's rule moves the conflict to the frame and leaves the unnormalised singleton masses of Dempster's rule unchanged,
  so with this read-out it gives the same point estimate as DS_dempster; it is not run separately.
* **PCR6 is not run**: with 14 sources on a 256-bin frame the exact PCR6 redistribution is combinatorial, and the
  sequential two-source approximations are order-dependent. The manuscript says so.
* Discretisation check: if any belief-function rule's uninjected RMSE exceeds the median's by more than 20 % in a
  system, that is reported as a limitation of the discretisation; the design is not changed.

**Secondary rules (SensEURCity seed 0 of each direction only, where exp. 47 saved the models):** MoNIG trained with its
published objective (official `moe_nig` and `criterion_nig`) and RELIABLE-BA with its official code (three variants).
Reported in the supplement; no hypothesis.

## 6. Metrics and inference

* Per cell (window x injected source(s) x setting x run): RMSE of each rule over the L rows; **excess RMSE**
  Delta_r = RMSE(injected) - RMSE(same rule, same window, uninjected). Also MedAE excess; gate firing rate on the
  injected source; injected source's per-row log(nu_injected / nu_uninjected), summarised by its median per cell.
* Per system and setting: mean Delta_r over cells. Pairs: MoNIG - median, MoNIG - gate_median, median - gate_median,
  DS_agree - gate_median, DS_dempster - median, DS_murphy - median, DS_deng - median, DS_agree - MoNIG.
* **Interval:** 95 % percentile bootstrap, 2,000 draws, `default_rng(4848)`, clusters = windows (SensEURCity:
  (direction, window), all units and seeds of a window together; Intel: (target, origin, window), all sources and
  seeds together).
* **Survival ratio** S = (Delta_MoNIG - Delta_median) / (Delta_MoNIG - Delta_gate_median): the share of the gate +
  median advantage over MoNIG that the median keeps without the gate; bootstrap interval as above; reported only where
  the denominator's interval excludes 0.

## 7. Hypotheses and success criteria (each reported as supported / not supported; no re-specification)

* **H1 — reported evidence is not a validity signal.** Single-source step with m >= 5: in each system, the share of
  cells whose median log nu ratio is < 0 is below 0.75. *Falsified* (evidence does track validity here, and the thesis
  is weakened) if in a system >= 0.75 of the cells show falling nu and the pooled median log ratio is < -log 2.
* **H2 — evidence weighting does not protect.** Single-source step, m = 10: Delta_MoNIG - Delta_median > 0 with the 95 %
  interval above 0, in each system.
* **H3 — the gate adds little to the consensus.** Single-source step and spikes, m = 10: survival ratio S >= 0.8
  (point estimate), in each system.
* **H4a — Dempster without discounting inherits the problem.** Single-source step, m = 10: Delta_DS_dempster -
  Delta_median > 0 with interval above 0, in each system.
* **H4b — agreement-based discounting replaces the gate.** Single-source step, m = 10: upper 95 % bound of
  Delta_DS_agree - Delta_gate_median < 0.2 x (Delta_MoNIG - Delta_gate_median) (point), in each system.
  No directional prediction for DS_murphy and DS_deng (reported).
* **H5 — boundary: consensus fails when faults are a common-mode majority.** Majority step m = 5: Delta_median -
  Delta_MoNIG >= 0, or its interval contains 0, in each system (the consensus advantage disappears).

Everything else (other settings, MedAE, drift and stuck, secondary rules) is descriptive.

## 8. Code, seeds and outputs

`experiments/48_nel2_v11_injection/`: `intel_retrain.py` (retrain + reproduction check, saves model states),
`inject48.py` (windows, injection, all rules, per-cell errors), `bf.py` (belief-function rules, written and unit-tested
on toy inputs before any real row is fused), `analyze48.py` (the fixed analysis above). Seeds as stated. Any change
after this commit is a numbered amendment in `experiments/48_nel2_v11_injection/README.md`, dated, stating whether any
result had been seen.

---
**Amendment 4 (2026-12-06, post hoc, after the IJIES first-round review):** see
`experiments/48_nel2_v11_injection/README.md`, section "Amendment 4". It adds reviewer-requested analyses (all post
hoc) and one confirmation (exp. 48c) whose rule, windows and criteria were fixed before its data were computed.

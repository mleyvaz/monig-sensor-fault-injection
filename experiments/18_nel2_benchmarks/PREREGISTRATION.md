# Experiment 18 — Typed consensus fusion on MoNIG's regression benchmarks with injected source faults (preregistration)

Written and committed to git on 2026-09-25, BEFORE this experiment is run. CPU only, no API calls.

## Why
Experiment 17 confirmed typed consensus fusion (TCF) on real sensor faults, in one kind of data
(temperature motes) where the sources are exchangeable. Here TCF is tested on two regression
benchmarks used by MoNIG (Ma et al., 2021), where the sources are different groups of features and
therefore differ in genuine quality, which is the setting in which an unweighted median can lose
efficiency. Faults are injected into whole sources at test time.

## Data
- **Superconductivity** (UCI 464; 21,263 materials, 81 features; target: critical temperature).
- **CT slices** (UCI 206; 53,500 CT images, 384 features; target: relative axial location); the split
  is by patient (no patient in more than one split).
Sources: the features are split into K = 5 disjoint groups (superconductivity: random partition with
seed 0; CT: five contiguous blocks, the feature order being bone-structure then air-inclusion
histograms). Split 60/20/20 (train/validation/test; random rows for superconductivity, patients for
CT); training subsample of at most 10,000 rows. Features standardised on the training split.
Each test row is assigned at random (seed-dependent) to one regime with probabilities 1/3 each:
clean; fault-1 (one random source corrupted); fault-2 (two random sources corrupted). A corrupted
source has each of its standardised features shifted by +4 and perturbed by N(0, 1) noise.
DER networks: 2 hidden layers of 64, lambda = 0.01, Adam 5e-3, 100 epochs, batch 512. Five seeds.

## Methods
TCF (`nel/typed_fusion.consensus_fuse`, c calibrated on the clean validation split); MoNIG;
unweighted mean; precision-weighted mean; trimmed mean (drop the smallest and largest source means);
DerSimonian-Laird random effects; TEF.

## Claims (per dataset; a claim holds if it holds in >= 4 of 5 seeds; C-level summary reported for each dataset separately)
- D1 (faults): RMSE(TCF) < RMSE(MoNIG) on fault rows (fault-1 and fault-2 together), with the 95%
  bootstrap interval of the difference below 0.
- D2 (no cost): RMSE(TCF) <= 1.05 x RMSE(MoNIG) on clean rows.
- D3 (attribution): aleatoric ratio fault/clean <= 1.5 for TCF and >= 2 for MoNIG.
- D4 (conflict is reported): TCF flag rate on fault rows > on clean rows (mean over seeds).
Descriptive: RMSE by regime for every method, including the trimmed mean; 90% interval coverage.
A failure of D2 would indicate the efficiency cost of the unweighted median when sources differ in
quality; it is reported as such.

## Contingencies
All results are reported, including those against the claims.

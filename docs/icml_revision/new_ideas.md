# Fractional memory and neural operator: what is built and how to run it

Written Dec 22, 2026. Configs: `python bin/make_icml3_configs.py`. Report: `python bin/icml3_report.py <folders>`.
On a cluster: `bin/run_cluster.sh` (one script, chosen parts). On Kaggle: `notebooks/kaggle_icml.ipynb`, `SESSION = "icml3_..."`.

**Nothing here has run on a GPU yet.** All hours are estimates from CPU timings scaled by the T4 / CPU ratio of models
already timed on Kaggle (12.5 for MLP and GRU, 28 for Mamba).

**Checked on CPU:** every kind of run through `bin/run_cluster.sh check` with tiny settings and stand-in data; training resumes
from its checkpoint; hidden pixels never reach the operator. Estimated memory for the longest sequences is well under 16 GB.
**Learning check** (CPU, 60 simulated training flows, 700 steps, a small Fourier + fractional network, tested on other simulated
flows; not for the paper): the operator alone gave 25.5 / 24.3 / 23.6 dB on three flows, below transported interpolation
(28.4 / 26.7 / 26.4). Refined with transport it gave 32.1 / 30.8 / 30.0. A pixel grid with transport but no operator was not
run on these flows, so this does not show that the operator itself helps.

## Rules fixed before any run
- An addition succeeds if its paired gain over the 10 official flows is at least 0.5 dB on the hidden frames, with the
  t 95% CI above 0.
- Fractional memory is judged only against the same layer with the order fixed at 1 (`frac` - `frac1`). A learned order
  different from 1 is not evidence.
- Prediction: no difference at 21 frames. If there is a gain, it grows with length and with missing pixels, and it is
  largest when an operator trained on 21 frames is run on 81 or 161.

## Fractional memory (`frac.py`; about 141 T4 GPU-hours)
Per-flow Gaussian models at 21, 81 and 161 frames, 10% of the pixels observed, and at 81 frames also 5% and 2%. Transport
weights are tuned on 21 frames. The time features of all networks get one more frequency per doubling of the length.
At 81 and 161 frames a step uses 8 frames and 8 pairs (4 and 4 at 21) with the same 3000 steps, so longer sequences get
fewer visits per frame. This is equal for all models, but absolute PSNR across lengths is not comparable.

## Neural operator (`operators.py`, `ns_operator.py`; about 150 T4 GPU-hours)
- **Data:** 2,000 flows + 90 held out, started from InverseBench's *training* fields. The 10 official test flows are never
  used in training.
- **Input:** a few pixels per frame, and hidden frames. **Output:** pixels, or 2,048 Gaussians per frame.
- **Choices:** in space Fourier or four-direction Mamba scans; in time convolution, Mamba, fractional, order 1.
  The scans are *inspired by* GeoMaNO. It must not be called GeoMaNO: no public code was found, and the published
  benchmark has not been reproduced.
- **Refinement:** the output is fitted to the observed pixels of each test flow, with smoothness or with transport. The weight
  is chosen on the observed pixels of frames 8 and 16, which are hidden from the operator while choosing.
- **Also tested without retraining:** 5% and 2% observed, 81 and 161 frames, Reynolds 100 and 1000, 5% noise.

## The combined table
Transport x memory x operator x representation. Fourteen distinct arms, not sixteen: a pixel grid without an operator
has no memory, so "learned order" and "order 1" are the same run there.

## Not built
An operator for the 3D cells, and the check of the scan model against GeoMaNO's published benchmark.

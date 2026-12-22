# ICML revision runs: status and preliminary results

Last updated: Dec 22, 2026, 11:05 PT. Code: `e2041df`. Kaggle GPU T4 x2, private notebooks.
Numbers are PSNR in dB, copied from the run logs. **Preliminary:** one seed, few flows or volumes, no confidence
intervals. The CSV files will be added here when the sessions are complete.

| Session | Status |
|---|---|
| `icml2_00_check` | done (1.0 h) |
| `icml2_01_tune3d` | done (6.1 h) |
| `icml2_02_flow_tune` | running: 2 of 10 flows done in the first two of nine runs |
| `icml2_04_ref3d` | running: 2 of 10 test volumes done |
| `icml2_02b_transport_wide` | next |
| 03, 05 to 11 | waiting (03 needs 02 and 02b) |

## Flow, first look (`icml2_00_check`)
Test frames, 10% of the pixels observed, flow 0 / flow 1, seed 0. Prior weights not tuned.

| Model | Smoothness | Transport 0.3 |
|---|---|---|
| MLP + Gaussians | 24.15 / 22.90 | 27.38 / 26.69 |
| GRU + Gaussians | 26.72 / 25.19 | 29.83 / 29.44 |
| Mamba + Gaussians | 25.08 / 24.99 | not run |
| FR-Mamba style + Gaussians | not run | 31.53 / 31.41 |
| Pixel grid | not run | 31.55 / 31.38 |
| Interpolation | 27.90 / 27.73 | 29.33 / 29.10 (moved along the flow) |

The transport prior helps both Gaussian models that were run with both priors. The pixel grid ties with the best Gaussian
model, so nothing here shows an advantage of the Gaussian representation for flow.

## Flow, transport weight (`icml2_02_flow_tune`, running)
Test PSNR, with validation PSNR in brackets (the weight is chosen on validation).

| | 0.03 | 0.1 | 0.3 | 1 |
|---|---|---|---|---|
| GRU, flow 0 | 27.15 (27.15) | 28.54 (28.61) | 29.83 (29.90) | 30.85 (30.76) |
| GRU, flow 1 | 25.98 (25.85) | 27.53 (27.42) | 29.43 (29.30) | 31.02 (30.89) |
| MLP, flow 0 | 25.06 (25.10) | 26.24 (26.20) | 27.38 (27.18) | 28.31 (28.05) |
| MLP, flow 1 | 23.54 (22.89) | 24.96 (24.33) | 26.69 (26.14) | 28.13 (27.76) |

Still rising at the largest weight, hence `icml2_02b_transport_wide` (weights 3 and 10).

## 3D cells, equal priors on both representations
True 3D Born, BBBC024, 60 receivers; 5,500 Gaussians against a 524k-voxel grid.

Tuning volumes (`icml2_01_tune3d`), best Gaussians with TV against best grid with TV. Not a test result: these volumes
were used to pick the weights.

| | Volume 0 | Volume 1 |
|---|---|---|
| 34 dB | 28.39 vs 27.80 | 30.14 vs 29.57 |
| 20 dB | 23.54 vs 22.62 | 25.25 vs 24.37 |

Test volumes so far (`icml2_04_ref3d`, running; 2 of 10), all arms at their tuned weights:

| | 34 dB, vol. 2 | 34 dB, vol. 3 | 20 dB, vol. 2 | 20 dB, vol. 3 |
|---|---|---|---|---|
| Grid, no prior | 20.33 | 24.01 | 17.17 | 18.43 |
| Grid, L1 | 26.49 | 28.84 | 18.36 | 19.33 |
| Grid, TV | 28.67 | 30.18 | 23.34 | 24.76 |
| Grid, L1 + TV | 28.77 | 30.36 | 23.40 | 24.82 |
| Gaussians, no prior | 25.73 | 27.96 | 17.41 | 19.07 |
| Gaussians, L1 | 27.31 | 29.16 | 18.94 | 20.47 |
| Gaussians, TV | 29.39 | 30.94 | 24.46 | 25.65 |
| Gaussians, L1 + TV | 29.32 | 30.96 | 24.39 | 25.58 |

If this holds on all ten volumes it changes the Thesis I reading ("the TV grid is more accurate"), which compared a grid
with TV against Gaussians without it.

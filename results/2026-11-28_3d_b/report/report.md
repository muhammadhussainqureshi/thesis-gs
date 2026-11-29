# 3D controls: true 3D Born, BBBC024, 60 receivers

Test volumes 2-11 (volumes 0-1 only for tuning the TV weight). Noise: complex Gaussian on the measured field, sigma = 2% (SNR 34 dB) or 10% (SNR 20 dB) of rms(y).

## SNR 20 dB: TV weight on tuning volumes 0-1 (PSNR dB; sparsity-only grid 18.45)

|   tv |   PSNR |
|-----:|-------:|
| 0.01 |  19.25 |
| 0.03 |  20.17 |
| 0.1  |  21.56 |
| 0.3  |  23    |
| 1    |  23.48 |
| 3    |  21.39 |

Chosen: 1.0

## SNR 20 dB: test volumes

| method                         |   volumes |   seeds |   PSNR |   PSNR SD (volumes) |   SSIM |
|:-------------------------------|----------:|--------:|-------:|--------------------:|-------:|
| Gaussians (B+G), no network    |        10 |       1 | 19.323 |               0.873 |  0.649 |
| + PointMamba                   |        10 |       1 | 18.916 |               0.869 |  0.67  |
| Voxel grid + sparsity          |        10 |       1 | 18.497 |               0.738 |  0.621 |
| Voxel grid + sparsity + TV (1) |        10 |       1 | 23.689 |               1.054 |  0.887 |


Paired differences (per volume, seed-averaged):

| comparison                                 |   mean dB | 95% CI         | first better   |
|:-------------------------------------------|----------:|:---------------|:---------------|
| PointMamba - no network                    |     -0.41 | [-0.46, -0.36] | 0/10           |
| Gaussians - Voxel grid + sparsity          |      0.83 | [+0.72, +0.93] | 10/10          |
| Gaussians - Voxel grid + sparsity + TV (1) |     -4.37 | [-4.53, -4.20] | 0/10           |


## SNR 34 dB: test volumes

| method                |   volumes |   seeds |   PSNR |   PSNR SD (volumes) |   SSIM |
|:----------------------|----------:|--------:|-------:|--------------------:|-------:|
| + Mamba, random order |        10 |       1 | 26.509 |               1.832 |  0.897 |


## Extra optimisation steps (2D, 10 cells, no network): 3000 vs 6000 iterations

|   receivers |   3000 it |   6000 it |   difference | 95% CI         |
|------------:|----------:|----------:|-------------:|:---------------|
|         360 |     34.43 |     32.48 |        -1.94 | [-2.08, -1.81] |
|         180 |     34.03 |     31.96 |        -2.08 | [-2.24, -1.92] |
|          60 |     30.48 |     28.09 |        -2.38 | [-2.70, -2.06] |


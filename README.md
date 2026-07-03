# DLGNet-RUL: Dual-scale lifecycle-conditioned graph network for remaining useful life prediction

Official PyTorch implementation of **DLGNet-RUL**, submitted to *Advanced Engineering Informatics*.

DLGNet-RUL addresses two persistent limitations of graph-based RUL prediction:
(1) adjacency construction conditioned on instantaneous sensor observations alone,
which cannot distinguish engines at different lifecycle stages, and
(2) oversmoothing induced by neighborhood aggregation, which attenuates the
localized transient variations that carry early fault signatures. The framework
decouples prognostic representation learning into two coordinated pathways —
a steady-state graph representation pathway (SGRP) that embeds normalized
operational cycle counts into adjacency construction, and a transient
reconstruction representation pathway (TRRP) that isolates and reconstructs
sensor-level transient deviations — fused through an adaptive gating mechanism.

## Architecture

![DLGNet-RUL architecture](figures/Fig1.png)

*The SGRP (A–C: lifecycle context encoding, lifecycle-conditioned graph
construction, graph convolution) and the TRRP (D–E: transient feature encoding,
anti-oversmoothing transient reconstruction), combined through (F) adaptive
representation fusion and RUL prediction.*

## Main results

All results are reported as mean ± std over six independent runs under a
unified experimental protocol in which all fourteen comparative methods were
independently reproduced. Best results in **bold**.

### C-MAPSS — RMSE

| Method | FD01 | FD02 | FD03 | FD04 | Average |
|---|---|---|---|---|---|
| AGCNN | 12.58 ± 1.08 | 15.65 ± 1.06 | 11.80 ± 0.67 | 18.16 ± 0.05 | 14.55 ± 0.71 |
| Dual-Mixer | 13.14 ± 0.91 | 13.72 ± 1.54 | 12.37 ± 1.57 | 14.83 ± 2.36 | 13.52 ± 1.60 |
| GRU-CM | 14.96 ± 0.96 | 16.66 ± 0.14 | 15.44 ± 0.60 | 16.63 ± 0.14 | 15.92 ± 0.46 |
| HAGCN | 13.48 ± 0.98 | 14.78 ± 1.71 | 13.14 ± 0.79 | 15.28 ± 0.47 | 14.17 ± 0.99 |
| ST-Conv | 15.11 ± 0.97 | 17.15 ± 0.70 | 13.20 ± 0.31 | 16.36 ± 0.56 | 15.45 ± 0.64 |
| STGNN | 13.20 ± 0.88 | 13.60 ± 0.06 | 12.26 ± 0.32 | 14.46 ± 0.09 | 13.38 ± 0.34 |
| ASTGCNN | 13.67 ± 1.00 | 14.90 ± 0.34 | 12.71 ± 0.22 | 15.51 ± 0.44 | 14.20 ± 0.50 |
| DVGTformer | 13.24 ± 0.79 | 12.39 ± 0.44 | 13.07 ± 0.59 | 14.69 ± 0.53 | 13.35 ± 0.49 |
| FC-STGNN | 12.33 ± 0.89 | 13.24 ± 0.72 | 11.52 ± 0.53 | 14.99 ± 0.46 | 13.02 ± 0.65 |
| STAGNN | 12.98 ± 0.93 | 17.65 ± 1.06 | 14.02 ± 0.33 | 18.15 ± 0.09 | 15.70 ± 0.60 |
| STFA | 13.31 ± 0.98 | 13.34 ± 0.12 | 12.52 ± 0.17 | 14.80 ± 0.42 | 13.50 ± 0.42 |
| CDSG | 12.11 ± 0.30 | 13.34 ± 0.68 | 12.00 ± 0.63 | 14.52 ± 1.05 | 12.99 ± 0.66 |
| HierCorrPool | 12.63 ± 0.84 | 13.00 ± 0.24 | 11.67 ± 0.23 | 13.87 ± 0.06 | 12.79 ± 0.34 |
| LOGO | 12.82 ± 0.91 | 13.23 ± 0.51 | 13.89 ± 0.52 | 14.45 ± 0.76 | 13.60 ± 0.67 |
| **DLGNet-RUL** | **11.23 ± 0.34** | **11.92 ± 0.35** | **9.77 ± 0.20** | **12.37 ± 0.37** | **11.32 ± 0.31** |

### C-MAPSS — Score

| Method | FD01 | FD02 | FD03 | FD04 | Average |
|---|---|---|---|---|---|
| AGCNN | 267.98 ± 27.34 | 1187.43 ± 69.49 | 287.98 ± 38.02 | 1835.84 ± 150.14 | 894.80 ± 71.25 |
| Dual-Mixer | 261.78 ± 26.35 | 779.77 ± 68.72 | 295.52 ± 30.09 | 1082.36 ± 105.60 | 604.86 ± 57.69 |
| GRU-CM | 378.94 ± 27.95 | 1410.21 ± 14.32 | 543.33 ± 27.26 | 1281.38 ± 10.17 | 903.46 ± 19.92 |
| HAGCN | 426.27 ± 37.61 | 1090.06 ± 146.70 | 362.33 ± 118.82 | 1508.72 ± 75.93 | 846.85 ± 94.77 |
| ST-Conv | 394.59 ± 28.40 | 1478.16 ± 131.96 | 299.12 ± 32.65 | 1204.29 ± 151.64 | 844.04 ± 86.16 |
| STGNN | 295.85 ± 7.67 | 796.27 ± 8.37 | 278.57 ± 31.65 | 958.01 ± 26.54 | 582.18 ± 18.56 |
| ASTGCNN | 321.80 ± 21.42 | 840.79 ± 68.89 | 308.06 ± 22.20 | 1106.29 ± 90.20 | 644.24 ± 50.68 |
| DVGTformer | 332.11 ± 9.70 | 655.28 ± 16.19 | 339.68 ± 12.81 | 1038.92 ± 54.09 | 591.50 ± 23.20 |
| FC-STGNN | 256.72 ± 18.59 | 930.88 ± 167.65 | 281.31 ± 25.09 | 1166.55 ± 76.72 | 658.87 ± 72.01 |
| STAGNN | 297.14 ± 7.73 | 1632.02 ± 66.39 | 388.38 ± 36.19 | 1605.31 ± 35.12 | 980.71 ± 36.35 |
| STFA | 322.18 ± 13.95 | 781.32 ± 13.90 | 306.05 ± 9.17 | 1109.00 ± 80.40 | 629.64 ± 29.35 |
| CDSG | 256.81 ± 21.58 | 978.53 ± 72.43 | 304.44 ± 72.87 | 1086.72 ± 86.40 | 656.63 ± 63.32 |
| HierCorrPool | 300.25 ± 17.31 | 790.37 ± 26.65 | 228.45 ± 17.94 | 951.84 ± 62.34 | 567.73 ± 31.06 |
| LOGO | 314.34 ± 25.74 | 847.51 ± 106.80 | 488.57 ± 74.06 | 997.19 ± 170.36 | 661.90 ± 94.24 |
| **DLGNet-RUL** | **216.42 ± 11.98** | **595.15 ± 14.36** | **176.53 ± 8.67** | **698.42 ± 17.62** | **421.63 ± 13.16** |

### N-CMAPSS — RMSE

| Method | DS01 | DS02 | DS03 | DS04 | DS05 | DS06 | DS07 | Average |
|---|---|---|---|---|---|---|---|---|
| AGCNN | 7.13 ± 0.32 | 7.06 ± 0.26 | 8.05 ± 0.07 | 11.24 ± 0.30 | 8.34 ± 0.14 | 8.40 ± 0.06 | 11.81 ± 0.35 | 8.86 ± 0.21 |
| Dual-Mixer | 6.83 ± 0.08 | 6.12 ± 0.07 | 7.78 ± 0.30 | 8.89 ± 0.24 | 8.26 ± 0.02 | 7.94 ± 0.20 | 12.45 ± 0.10 | 8.32 ± 0.15 |
| GRU-CM | 20.88 ± 3.56 | 17.55 ± 1.91 | 18.72 ± 1.23 | 23.83 ± 0.87 | 21.82 ± 1.21 | 22.75 ± 0.12 | 24.94 ± 0.24 | 21.50 ± 1.31 |
| HAGCN | 7.78 ± 0.44 | 7.59 ± 0.32 | 8.20 ± 0.14 | 11.69 ± 2.54 | 8.92 ± 0.03 | 7.91 ± 0.24 | 12.55 ± 0.58 | 9.23 ± 0.61 |
| ST-Conv | 7.78 ± 1.54 | 6.32 ± 0.09 | 7.47 ± 0.33 | 10.22 ± 2.30 | 7.92 ± 0.59 | 7.75 ± 0.51 | 10.52 ± 2.42 | 8.28 ± 1.11 |
| STGNN | 13.56 ± 2.69 | 11.74 ± 1.05 | 12.42 ± 2.72 | 22.36 ± 2.01 | 14.18 ± 0.77 | 13.87 ± 0.05 | 13.88 ± 0.38 | 14.57 ± 1.38 |
| ASTGCNN | 6.88 ± 0.42 | 6.44 ± 0.12 | 7.60 ± 0.02 | 10.65 ± 0.34 | 8.11 ± 0.12 | 7.84 ± 0.02 | 12.19 ± 0.01 | 8.53 ± 0.15 |
| DVGTformer | 7.10 ± 0.39 | 6.77 ± 0.14 | 7.56 ± 0.13 | 9.69 ± 0.06 | 8.35 ± 0.07 | 7.97 ± 0.13 | 12.41 ± 0.46 | 8.55 ± 0.20 |
| FC-STGNN | 9.28 ± 1.08 | 7.93 ± 0.40 | 8.74 ± 0.42 | 16.60 ± 0.77 | 10.78 ± 0.27 | 9.33 ± 0.14 | 12.03 ± 0.11 | 10.67 ± 0.46 |
| STAGNN | 21.98 ± 2.23 | 19.81 ± 0.11 | 20.86 ± 0.02 | 23.33 ± 1.72 | 23.16 ± 0.11 | 22.65 ± 0.07 | 24.71 ± 0.08 | 22.36 ± 0.62 |
| STFA | — | — | — | — | — | — | — | — |
| CDSG | 8.43 ± 1.05 | 7.52 ± 0.64 | 8.75 ± 0.18 | 17.30 ± 0.24 | 7.81 ± 1.31 | 8.64 ± 0.33 | 12.16 ± 0.20 | 10.09 ± 0.57 |
| HierCorrPool | 6.99 ± 0.26 | 7.16 ± 0.60 | 7.91 ± 0.15 | 10.76 ± 0.06 | 8.63 ± 0.16 | 8.14 ± 0.02 | 12.47 ± 0.46 | 8.87 ± 0.22 |
| LOGO | 26.69 ± 0.58 | 23.95 ± 0.64 | 21.87 ± 1.65 | 26.95 ± 1.53 | 24.58 ± 0.66 | 26.34 ± 0.96 | 26.87 ± 1.10 | 25.32 ± 1.02 |
| **DLGNet-RUL** | **5.62 ± 0.61** | **5.92 ± 0.25** | **6.69 ± 0.21** | **6.82 ± 0.06** | **6.63 ± 0.02** | **6.37 ± 0.94** | **10.40 ± 0.99** | **6.92 ± 0.44** |

### N-CMAPSS — Score_NC

| Method | DS01 | DS02 | DS03 | DS04 | DS05 | DS06 | DS07 | Average |
|---|---|---|---|---|---|---|---|---|
| AGCNN | 0.90 ± 0.04 | 0.94 ± 0.07 | 0.92 ± 0.02 | 1.95 ± 0.14 | 0.92 ± 0.01 | 0.92 ± 0.01 | 1.49 ± 0.08 | 1.15 ± 0.05 |
| Dual-Mixer | 0.81 ± 0.01 | 0.72 ± 0.01 | 0.80 ± 0.01 | 1.18 ± 0.08 | 0.82 ± 0.00 | 0.75 ± 0.03 | 1.58 ± 0.02 | 0.95 ± 0.02 |
| GRU-CM | 8.82 ± 3.02 | 5.48 ± 0.83 | 5.50 ± 0.69 | 10.66 ± 0.99 | 7.64 ± 0.98 | 8.86 ± 0.07 | 9.68 ± 0.11 | 8.09 ± 1.91 |
| HAGCN | 1.06 ± 0.14 | 1.00 ± 0.08 | 0.97 ± 0.01 | 2.57 ± 1.40 | 0.95 ± 0.02 | 0.80 ± 0.00 | 1.73 ± 0.14 | 1.30 ± 0.25 |
| ST-Conv | 1.19 ± 0.46 | 0.76 ± 0.02 | 0.83 ± 0.01 | 4.61 ± 2.75 | 0.85 ± 0.02 | 0.81 ± 0.03 | 1.29 ± 0.31 | 1.47 ± 0.52 |
| STGNN | 3.21 ± 1.96 | 2.00 ± 0.24 | 2.35 ± 1.41 | 11.05 ± 0.16 | 2.55 ± 0.30 | 2.47 ± 0.03 | 2.17 ± 0.09 | 3.68 ± 0.60 |
| ASTGCNN | 0.82 ± 0.06 | 0.78 ± 0.03 | 0.80 ± 0.01 | 1.75 ± 0.13 | 0.81 ± 0.02 | 0.85 ± 0.03 | 1.53 ± 0.01 | 1.05 ± 0.04 |
| DVGTformer | 0.87 ± 0.07 | 0.83 ± 0.03 | 0.82 ± 0.02 | 1.47 ± 0.17 | 0.94 ± 0.01 | 0.79 ± 0.02 | 1.59 ± 0.06 | 1.04 ± 0.05 |
| FC-STGNN | 1.35 ± 0.25 | 1.08 ± 0.12 | 1.04 ± 0.12 | 4.15 ± 0.50 | 1.49 ± 0.10 | 1.06 ± 0.03 | 1.51 ± 0.05 | 1.67 ± 0.16 |
| STAGNN | 9.46 ± 2.32 | 7.22 ± 0.13 | 6.83 ± 0.03 | 10.61 ± 0.37 | 9.25 ± 0.35 | 8.50 ± 0.14 | 9.37 ± 0.10 | 8.75 ± 0.49 |
| STFA | — | — | — | — | — | — | — | — |
| CDSG | 1.16 ± 0.21 | 0.98 ± 0.13 | 1.02 ± 0.04 | 4.58 ± 0.17 | 0.81 ± 0.26 | 0.95 ± 0.07 | 1.57 ± 0.05 | 1.58 ± 0.13 |
| HierCorrPool | 0.85 ± 0.03 | 0.93 ± 0.14 | 0.89 ± 0.06 | 1.51 ± 0.04 | 0.96 ± 0.13 | 0.82 ± 0.01 | 1.51 ± 0.05 | 1.07 ± 0.07 |
| LOGO | 22.20 ± 3.38 | 16.57 ± 2.09 | 9.35 ± 1.73 | 22.79 ± 5.08 | 18.86 ± 6.78 | 19.83 ± 3.51 | 18.27 ± 1.30 | 18.27 ± 3.41 |
| **DLGNet-RUL** | **0.61 ± 0.11** | **0.69 ± 0.03** | **0.73 ± 0.05** | **0.76 ± 0.01** | **0.60 ± 0.01** | **0.56 ± 0.12** | **1.16 ± 0.20** | **0.73 ± 0.08** |

STFA requires a structural prior adjacency that is not defined for N-CMAPSS.
Score_NC is a per-sample mean and is not comparable in scale to the C-MAPSS Score.

### Complexity and efficiency (C-MAPSS)

| Model | FLOPs | # Params. | Inference time (ms) |
|---|---|---|---|
| AGCNN | 341,720 | 16,472 | 9.27 ± 0.80 |
| Dual-Mixer | 707,520 | 23,659 | 7.69 ± 0.96 |
| HAGCN | 1,192,355 | 364,186 | 352.21 ± 19.46 |
| ST-Conv | 579,684 | 25,377 | 7.95 ± 0.74 |
| STGNN | 209,720 | 36,881 | **5.74 ± 1.41** |
| ASTGCNN | 362,104 | 21,961 | 6.57 ± 0.91 |
| DVGTformer | 25,842,752 | 850,622 | 30.78 ± 1.90 |
| FC-STGNN | 5,409,224 | 356,557 | 25.62 ± 1.84 |
| GRU-CM | 16,486,100 | 19,513 | 18.06 ± 2.85 |
| STAGNN | 657,536 | 30,985 | 12.98 ± 1.31 |
| CDSG | 3,782,812 | 74,781 | 9.21 ± 1.08 |
| HierCorrPool | 7,926,250 | 1,863,743 | 6.39 ± 0.69 |
| LOGO | 325,972 | 301,493 | 49.29 ± 4.00 |
| STFA | 771,814 | 41,612 | 22.79 ± 0.73 |
| **DLGNet-RUL** | **183,002** | **8,897** | 7.17 ± 0.65 |

## Requirements

- Python 3.8+
- PyTorch 1.8.2 (CUDA 10.2)
- numpy, pandas, scikit-learn

```bash
pip install -r requirements.txt
```

## Datasets

Official download:  
https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/

## N-CMAPSS Dataset

Official download:  
https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/

If the official links are inaccessible, a backup dataset mirror is available:

https://drive.google.com/drive/folders/1HtnDBGhMoAe53hl3t1XeCO9Z8IKd3-Q-


Place the raw files under `data/CMAPSS/` and `data/NCMAPSS/` respectively.

## Usage

```bash
# Training & Evaluation (example: FD03)
python main.py --dataset FD003 --mode train

# Evaluation
python main.py --dataset FD003 --mode test
```



## License

[MIT / Apache-2.0 — confirm with co-authors]
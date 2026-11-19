**Cross-modal agreement (fused vs. LiDAR-only)**

| Attack | ε | Frames | Agreement | LiDAR objects retained | Fused dets | LiDAR dets | Camera health |
|---|---|---|---|---|---|---|---|
| clean | 0 | 300 | 0.90 | 0.94 | 16.9 | 15.7 | 0.92 |
| fgsm | 1 | 300 | 0.78 | 0.70 | 11.7 | 15.7 | 0.93 |
| pgd | 1 | 300 | 0.50 | 0.37 | 6.0 | 15.7 | - |
| fgsm | 2 | 300 | 0.75 | 0.66 | 11.1 | 15.7 | 0.93 |
| pgd | 2 | 300 | 0.34 | 0.24 | 3.7 | 15.7 | 0.93 |
| fgsm | 4 | 300 | 0.77 | 0.68 | 11.2 | 15.7 | 0.93 |
| pgd | 4 | 300 | 0.27 | 0.19 | 3.0 | 15.7 | - |
| fgsm | 8 | 300 | 0.82 | 0.75 | 12.2 | 15.7 | 0.93 |
| pgd | 8 | 300 | 0.28 | 0.19 | 3.1 | 15.7 | 0.93 |

**Detecting attacked frames (AUROC: 1.0 perfect, 0.5 chance)**

| Attack | ε | Signal | AUROC |
|---|---|---|---|
| fgsm | 1 | cross-modal agreement | 0.76 |
| fgsm | 1 | camera health | 0.49 |
| fgsm | 2 | cross-modal agreement | 0.82 |
| fgsm | 2 | camera health | 0.48 |
| fgsm | 4 | cross-modal agreement | 0.80 |
| fgsm | 4 | camera health | 0.48 |
| fgsm | 8 | cross-modal agreement | 0.69 |
| fgsm | 8 | camera health | 0.46 |
| pgd | 1 | cross-modal agreement | 0.93 |
| pgd | 2 | cross-modal agreement | 0.96 |
| pgd | 2 | camera health | 0.49 |
| pgd | 4 | cross-modal agreement | 0.97 |
| pgd | 8 | cross-modal agreement | 0.97 |
| pgd | 8 | camera health | 0.48 |

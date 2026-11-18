| Model | Attack | ε | mAP | NDS | mAP vs. LiDAR-only |
|---|---|---|---|---|---|
| fused | fgsm | 0 | 0.680 | 0.709 | 105% |
| fused | fgsm | 1 | 0.571 | 0.652 | 88% |
| fused | fgsm | 2 | 0.543 | 0.638 | 84% |
| fused | fgsm | 4 | 0.551 | 0.644 | 85% |
| fused | fgsm | 8 | 0.579 | 0.658 | 90% |
| fused | pgd | 0 | 0.680 | 0.709 | 105% |
| fused | pgd | 1 | 0.504 | 0.617 | 78% |
| fused | pgd | 2 | 0.390 | 0.558 | 61% |
| fused | pgd | 4 | 0.316 | 0.511 | 49% |
| fused | pgd | 8 | 0.278 | 0.492 | 43% |
| camera | pgd | 0 | 0.003 | 0.044 | 1% |
| camera | pgd | 1 | 0.003 | 0.045 | 0% |
| camera | pgd | 2 | 0.003 | 0.044 | 0% |
| camera | pgd | 4 | 0.002 | 0.043 | 0% |
| camera | pgd | 8 | 0.002 | 0.042 | 0% |
| lidar | none | - | 0.645 | 0.697 | 100% |

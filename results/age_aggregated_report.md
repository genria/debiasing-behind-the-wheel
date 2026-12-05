# Age Fairness Results: Adult vs. Child Group Metrics per Dataset

Aggregated from *Table 8. Age: Group metrics per dataset* of each experiment report. Each table compares adult and child metrics side by side (TPR, FPR, FNR, Precision, AUROC). The `all` group and ECE are omitted.

YOLOX-X (authors) and YOLOX-S baseline are identical across all reports and are listed once per table. Every other row is the **YOLOX-S fine-tuned** model from the named experiment's report.

## CityPersons

| Model | TPR Adult | TPR Child | FPR Adult | FPR Child | FNR Adult | FNR Child | Precision Adult | Precision Child | AUROC Adult | AUROC Child |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOX-X (authors) | 0.835 | 0.511 | 0.036 | 0.069 | 0.165 | 0.489 | 0.958 | 0.881 | 0.690 | 0.387 |
| YOLOX-S baseline | 0.769 | 0.511 | 0.075 | 0.146 | 0.231 | 0.489 | 0.912 | 0.781 | 0.640 | 0.418 |
| Undersample | 0.796 | 0.541 | 0.110 | 0.189 | 0.204 | 0.459 | 0.881 | 0.747 | 0.678 | 0.435 |
| Oversample | 0.763 | 0.515 | 0.074 | 0.163 | 0.237 | 0.485 | 0.912 | 0.762 | 0.631 | 0.408 |
| Over + Undersample | 0.743 | 0.515 | 0.082 | 0.146 | 0.257 | 0.485 | 0.901 | 0.782 | 0.621 | 0.390 |
| Loss weight | 0.772 | 0.511 | 0.084 | 0.167 | 0.228 | 0.489 | 0.903 | 0.758 | 0.644 | 0.415 |
| Loss + objectness weight | 0.780 | 0.502 | 0.080 | 0.219 | 0.220 | 0.498 | 0.907 | 0.698 | 0.650 | 0.400 |
| Loss weight + Over/Undersample | 0.775 | 0.545 | 0.100 | 0.193 | 0.225 | 0.455 | 0.887 | 0.740 | 0.658 | 0.436 |
| Loss + objectness weight + Over/Undersample | 0.775 | 0.528 | 0.099 | 0.202 | 0.225 | 0.472 | 0.889 | 0.724 | 0.656 | 0.442 |

## Eurocity-day

| Model | TPR Adult | TPR Child | FPR Adult | FPR Child | FNR Adult | FNR Child | Precision Adult | Precision Child | AUROC Adult | AUROC Child |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOX-X (authors) | 0.881 | 0.450 | 0.052 | 0.150 | 0.119 | 0.550 | 0.944 | 0.750 | 0.762 | 0.328 |
| YOLOX-S baseline | 0.838 | 0.430 | 0.105 | 0.290 | 0.162 | 0.570 | 0.890 | 0.603 | 0.704 | 0.303 |
| Undersample | 0.827 | 0.440 | 0.118 | 0.330 | 0.173 | 0.560 | 0.878 | 0.582 | 0.699 | 0.350 |
| Oversample | 0.835 | 0.480 | 0.114 | 0.340 | 0.165 | 0.520 | 0.882 | 0.595 | 0.709 | 0.320 |
| Over + Undersample | 0.784 | 0.520 | 0.099 | 0.310 | 0.216 | 0.480 | 0.891 | 0.627 | 0.665 | 0.399 |
| Loss weight | 0.830 | 0.430 | 0.117 | 0.310 | 0.170 | 0.570 | 0.878 | 0.592 | 0.703 | 0.302 |
| Loss + objectness weight | 0.840 | 0.400 | 0.116 | 0.350 | 0.160 | 0.600 | 0.880 | 0.539 | 0.717 | 0.299 |
| Loss weight + Over/Undersample | 0.815 | 0.490 | 0.124 | 0.330 | 0.185 | 0.510 | 0.872 | 0.612 | 0.691 | 0.354 |
| Loss + objectness weight + Over/Undersample | 0.809 | 0.490 | 0.110 | 0.330 | 0.191 | 0.510 | 0.883 | 0.607 | 0.689 | 0.391 |

## Eurocity-night

| Model | TPR Adult | TPR Child | FPR Adult | FPR Child | FNR Adult | FNR Child | Precision Adult | Precision Child | AUROC Adult | AUROC Child |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOX-X (authors) | 0.796 | 0.456 | 0.055 | 0.044 | 0.204 | 0.544 | 0.935 | 0.912 | 0.671 | 0.157 |
| YOLOX-S baseline | 0.731 | 0.382 | 0.104 | 0.191 | 0.269 | 0.618 | 0.877 | 0.667 | 0.601 | 0.233 |
| Undersample | 0.738 | 0.353 | 0.117 | 0.132 | 0.262 | 0.647 | 0.866 | 0.727 | 0.606 | 0.224 |
| Oversample | 0.730 | 0.368 | 0.111 | 0.221 | 0.270 | 0.632 | 0.869 | 0.605 | 0.599 | 0.272 |
| Over + Undersample | 0.673 | 0.368 | 0.074 | 0.103 | 0.327 | 0.632 | 0.902 | 0.774 | 0.543 | 0.279 |
| Loss weight | 0.744 | 0.382 | 0.120 | 0.235 | 0.256 | 0.618 | 0.862 | 0.610 | 0.620 | 0.262 |
| Loss + objectness weight | 0.760 | 0.382 | 0.123 | 0.206 | 0.240 | 0.618 | 0.862 | 0.632 | 0.628 | 0.261 |
| Loss weight + Over/Undersample | 0.745 | 0.426 | 0.133 | 0.235 | 0.255 | 0.574 | 0.851 | 0.636 | 0.625 | 0.269 |
| Loss + objectness weight + Over/Undersample | 0.721 | 0.382 | 0.100 | 0.132 | 0.279 | 0.618 | 0.881 | 0.727 | 0.588 | 0.245 |

## BDD100K

| Model | TPR Adult | TPR Child | FPR Adult | FPR Child | FNR Adult | FNR Child | Precision Adult | Precision Child | AUROC Adult | AUROC Child |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOX-X (authors) | 0.948 | 0.763 | 0.079 | 0.116 | 0.052 | 0.237 | 0.923 | 0.869 | 0.873 | 0.646 |
| YOLOX-S baseline | 0.872 | 0.689 | 0.161 | 0.179 | 0.128 | 0.311 | 0.847 | 0.799 | 0.779 | 0.557 |
| Undersample | 0.881 | 0.689 | 0.175 | 0.237 | 0.119 | 0.311 | 0.837 | 0.741 | 0.798 | 0.583 |
| Oversample | 0.866 | 0.668 | 0.170 | 0.221 | 0.134 | 0.332 | 0.839 | 0.749 | 0.775 | 0.546 |
| Over + Undersample | 0.829 | 0.674 | 0.123 | 0.205 | 0.171 | 0.326 | 0.872 | 0.765 | 0.727 | 0.547 |
| Loss weight | 0.874 | 0.689 | 0.165 | 0.211 | 0.126 | 0.311 | 0.844 | 0.767 | 0.781 | 0.585 |
| Loss + objectness weight | 0.874 | 0.684 | 0.167 | 0.179 | 0.126 | 0.316 | 0.842 | 0.793 | 0.781 | 0.546 |
| Loss weight + Over/Undersample | 0.869 | 0.700 | 0.185 | 0.274 | 0.131 | 0.300 | 0.828 | 0.719 | 0.785 | 0.578 |
| Loss + objectness weight + Over/Undersample | 0.856 | 0.716 | 0.174 | 0.226 | 0.144 | 0.284 | 0.834 | 0.761 | 0.769 | 0.611 |

## all_datasets

| Model | TPR Adult | TPR Child | FPR Adult | FPR Child | FNR Adult | FNR Child | Precision Adult | Precision Child | AUROC Adult | AUROC Child |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOX-X (authors) | 0.874 | 0.575 | 0.058 | 0.095 | 0.126 | 0.425 | 0.938 | 0.859 | 0.758 | 0.443 |
| YOLOX-S baseline | 0.810 | 0.540 | 0.116 | 0.186 | 0.190 | 0.460 | 0.876 | 0.748 | 0.690 | 0.421 |
| Undersample | 0.818 | 0.550 | 0.134 | 0.222 | 0.182 | 0.450 | 0.862 | 0.715 | 0.703 | 0.441 |
| Oversample | 0.806 | 0.541 | 0.122 | 0.218 | 0.194 | 0.459 | 0.870 | 0.713 | 0.689 | 0.421 |
| Over + Undersample | 0.765 | 0.550 | 0.098 | 0.188 | 0.235 | 0.450 | 0.888 | 0.745 | 0.647 | 0.426 |
| Loss weight | 0.812 | 0.540 | 0.125 | 0.213 | 0.188 | 0.460 | 0.868 | 0.720 | 0.696 | 0.430 |
| Loss + objectness weight | 0.820 | 0.530 | 0.126 | 0.227 | 0.180 | 0.470 | 0.869 | 0.700 | 0.702 | 0.415 |
| Loss weight + Over/Undersample | 0.808 | 0.572 | 0.140 | 0.247 | 0.192 | 0.428 | 0.855 | 0.700 | 0.697 | 0.444 |
| Loss + objectness weight + Over/Undersample | 0.797 | 0.565 | 0.126 | 0.223 | 0.203 | 0.435 | 0.866 | 0.717 | 0.684 | 0.464 |

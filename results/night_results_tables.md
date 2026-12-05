# Night Results: Regular vs. External Evaluation

Float values rounded to 4 decimals (p-values in scientific notation). Source folders are listed under each experiment.

## 1. Undersampling Only

*Regular: `undersampling_only_comparison` | External: `external_undersampling_only`*

### Regular evaluation

**Group metrics** (`group_metrics.csv`)

| model | group | images | pedestrians | tp | fp | fn | precision | recall | fnr | ap50 | fppi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pretrained | day | 8421 | 32602 | 7830 | 1245 | 24772 | 0.8628 | 0.2402 | 0.7598 | 0.3622 | 0.1478 |
| pretrained | night | 52 | 108 | 10 | 1 | 98 | 0.9091 | 0.0926 | 0.9074 | 0.2092 | 0.0192 |
| pretrained | all | 8473 | 32710 | 7840 | 1246 | 24870 | 0.8629 | 0.2397 | 0.7603 | 0.3618 | 0.1471 |
| group_dro | day | 8421 | 32602 | 14658 | 3058 | 17944 | 0.8274 | 0.4496 | 0.5504 | 0.5658 | 0.3631 |
| group_dro | night | 52 | 108 | 31 | 11 | 77 | 0.7381 | 0.2870 | 0.7130 | 0.3522 | 0.2115 |
| group_dro | all | 8473 | 32710 | 14689 | 3069 | 18021 | 0.8272 | 0.4491 | 0.5509 | 0.5652 | 0.3622 |

**Fairness gaps** (`fairness_gaps.csv`)

| model | metric | day | night | night_minus_day | absolute_gap |
| --- | --- | --- | --- | --- | --- |
| pretrained | precision | 0.8628 | 0.9091 | 0.0463 | 0.0463 |
| pretrained | recall | 0.2402 | 0.0926 | -0.1476 | 0.1476 |
| pretrained | fnr | 0.7598 | 0.9074 | 0.1476 | 0.1476 |
| pretrained | ap50 | 0.3622 | 0.2092 | -0.1530 | 0.1530 |
| pretrained | fppi | 0.1478 | 0.0192 | -0.1286 | 0.1286 |
| group_dro | precision | 0.8274 | 0.7381 | -0.0893 | 0.0893 |
| group_dro | recall | 0.4496 | 0.2870 | -0.1626 | 0.1626 |
| group_dro | fnr | 0.5504 | 0.7130 | 0.1626 | 0.1626 |
| group_dro | ap50 | 0.5658 | 0.3522 | -0.2136 | 0.2136 |
| group_dro | fppi | 0.3631 | 0.2115 | -0.1516 | 0.1516 |

### External evaluation

**Miss rate** (`miss_rate.csv`)

| model | condition | pedestrians | detected | missed | miss_rate | miss_rate_low | miss_rate_high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| yolox_s_finetuned | day | 14935 | 12081 | 2854 | 0.1911 | 0.1849 | 0.1975 |
| yolox_s_finetuned | night | 5180 | 3849 | 1331 | 0.2570 | 0.2452 | 0.2690 |

**Miss rate gap** (`miss_rate_gap.csv`)

| model | day_miss_rate | night_miss_rate | difference | p_value |
| --- | --- | --- | --- | --- |
| yolox_s_finetuned | 0.1911 | 0.2570 | 0.0659 | 8.178e-24 |

## 2. Standard ERM

*Regular: `standard_erm_comparison` | External: `external_standard_erm`*

### Regular evaluation

**Group metrics** (`group_metrics.csv`)

| model | group | images | pedestrians | tp | fp | fn | precision | recall | fnr | ap50 | fppi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pretrained | day | 8421 | 32602 | 7830 | 1245 | 24772 | 0.8628 | 0.2402 | 0.7598 | 0.3622 | 0.1478 |
| pretrained | night | 52 | 108 | 10 | 1 | 98 | 0.9091 | 0.0926 | 0.9074 | 0.2092 | 0.0192 |
| pretrained | all | 8473 | 32710 | 7840 | 1246 | 24870 | 0.8629 | 0.2397 | 0.7603 | 0.3618 | 0.1471 |
| group_dro | day | 8421 | 32602 | 17232 | 2566 | 15370 | 0.8704 | 0.5286 | 0.4714 | 0.6627 | 0.3047 |
| group_dro | night | 52 | 108 | 25 | 3 | 83 | 0.8929 | 0.2315 | 0.7685 | 0.3467 | 0.0577 |
| group_dro | all | 8473 | 32710 | 17257 | 2569 | 15453 | 0.8704 | 0.5276 | 0.4724 | 0.6618 | 0.3032 |

**Fairness gaps** (`fairness_gaps.csv`)

| model | metric | day | night | night_minus_day | absolute_gap |
| --- | --- | --- | --- | --- | --- |
| pretrained | precision | 0.8628 | 0.9091 | 0.0463 | 0.0463 |
| pretrained | recall | 0.2402 | 0.0926 | -0.1476 | 0.1476 |
| pretrained | fnr | 0.7598 | 0.9074 | 0.1476 | 0.1476 |
| pretrained | ap50 | 0.3622 | 0.2092 | -0.1530 | 0.1530 |
| pretrained | fppi | 0.1478 | 0.0192 | -0.1286 | 0.1286 |
| group_dro | precision | 0.8704 | 0.8929 | 0.0225 | 0.0225 |
| group_dro | recall | 0.5286 | 0.2315 | -0.2971 | 0.2971 |
| group_dro | fnr | 0.4714 | 0.7685 | 0.2971 | 0.2971 |
| group_dro | ap50 | 0.6627 | 0.3467 | -0.3160 | 0.3160 |
| group_dro | fppi | 0.3047 | 0.0577 | -0.2470 | 0.2470 |

### External evaluation

**Miss rate** (`miss_rate.csv`)

| model | condition | pedestrians | detected | missed | miss_rate | miss_rate_low | miss_rate_high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| yolox_s_finetuned | day | 14935 | 12317 | 2618 | 0.1753 | 0.1693 | 0.1815 |
| yolox_s_finetuned | night | 5180 | 3816 | 1364 | 0.2633 | 0.2515 | 0.2755 |

**Miss rate gap** (`miss_rate_gap.csv`)

| model | day_miss_rate | night_miss_rate | difference | p_value |
| --- | --- | --- | --- | --- |
| yolox_s_finetuned | 0.1753 | 0.2633 | 0.0880 | 1.008e-42 |

## 3. Night ERM (10 epochs, batch size 8)

*Regular: `night_erm_comparison_10epochs` | External: `external_night_erm_bs8`*

### Regular evaluation

**Group metrics** (`group_metrics.csv`)

| model | group | images | pedestrians | tp | fp | fn | precision | recall | fnr | ap50 | fppi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pretrained | day | 8421 | 32602 | 7830 | 1245 | 24772 | 0.8628 | 0.2402 | 0.7598 | 0.3622 | 0.1478 |
| pretrained | night | 52 | 108 | 10 | 1 | 98 | 0.9091 | 0.0926 | 0.9074 | 0.2092 | 0.0192 |
| pretrained | all | 8473 | 32710 | 7840 | 1246 | 24870 | 0.8629 | 0.2397 | 0.7603 | 0.3618 | 0.1471 |
| group_dro | day | 8421 | 32602 | 15143 | 3758 | 17459 | 0.8012 | 0.4645 | 0.5355 | 0.5624 | 0.4463 |
| group_dro | night | 52 | 108 | 25 | 8 | 83 | 0.7576 | 0.2315 | 0.7685 | 0.2997 | 0.1538 |
| group_dro | all | 8473 | 32710 | 15168 | 3766 | 17542 | 0.8011 | 0.4637 | 0.5363 | 0.5617 | 0.4445 |

**Fairness gaps** (`fairness_gaps.csv`)

| model | metric | day | night | night_minus_day | absolute_gap |
| --- | --- | --- | --- | --- | --- |
| pretrained | precision | 0.8628 | 0.9091 | 0.0463 | 0.0463 |
| pretrained | recall | 0.2402 | 0.0926 | -0.1476 | 0.1476 |
| pretrained | fnr | 0.7598 | 0.9074 | 0.1476 | 0.1476 |
| pretrained | ap50 | 0.3622 | 0.2092 | -0.1530 | 0.1530 |
| pretrained | fppi | 0.1478 | 0.0192 | -0.1286 | 0.1286 |
| group_dro | precision | 0.8012 | 0.7576 | -0.0436 | 0.0436 |
| group_dro | recall | 0.4645 | 0.2315 | -0.2330 | 0.2330 |
| group_dro | fnr | 0.5355 | 0.7685 | 0.2330 | 0.2330 |
| group_dro | ap50 | 0.5624 | 0.2997 | -0.2627 | 0.2627 |
| group_dro | fppi | 0.4463 | 0.1538 | -0.2924 | 0.2924 |

### External evaluation

**Miss rate** (`miss_rate.csv`)

| model | condition | pedestrians | detected | missed | miss_rate | miss_rate_low | miss_rate_high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| yolox_s_finetuned | day | 14935 | 12229 | 2706 | 0.1812 | 0.1751 | 0.1874 |
| yolox_s_finetuned | night | 5180 | 3801 | 1379 | 0.2662 | 0.2544 | 0.2784 |

**Miss rate gap** (`miss_rate_gap.csv`)

| model | day_miss_rate | night_miss_rate | difference | p_value |
| --- | --- | --- | --- | --- |
| yolox_s_finetuned | 0.1812 | 0.2662 | 0.0850 | 2.956e-39 |

## 4. Night ERM (batch size 16)

*Regular: `night_erm_bs16_comparison` | External: `external_night_erm_bs16`*

### Regular evaluation

**Group metrics** (`group_metrics.csv`)

| model | group | images | pedestrians | tp | fp | fn | precision | recall | fnr | ap50 | fppi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pretrained | day | 8421 | 32602 | 7830 | 1245 | 24772 | 0.8628 | 0.2402 | 0.7598 | 0.3622 | 0.1478 |
| pretrained | night | 52 | 108 | 10 | 1 | 98 | 0.9091 | 0.0926 | 0.9074 | 0.2092 | 0.0192 |
| pretrained | all | 8473 | 32710 | 7840 | 1246 | 24870 | 0.8629 | 0.2397 | 0.7603 | 0.3618 | 0.1471 |
| group_dro | day | 8421 | 32602 | 14436 | 2903 | 18166 | 0.8326 | 0.4428 | 0.5572 | 0.5642 | 0.3447 |
| group_dro | night | 52 | 108 | 27 | 8 | 81 | 0.7714 | 0.2500 | 0.7500 | 0.3171 | 0.1538 |
| group_dro | all | 8473 | 32710 | 14463 | 2911 | 18247 | 0.8325 | 0.4422 | 0.5578 | 0.5635 | 0.3436 |

**Fairness gaps** (`fairness_gaps.csv`)

| model | metric | day | night | night_minus_day | absolute_gap |
| --- | --- | --- | --- | --- | --- |
| pretrained | precision | 0.8628 | 0.9091 | 0.0463 | 0.0463 |
| pretrained | recall | 0.2402 | 0.0926 | -0.1476 | 0.1476 |
| pretrained | fnr | 0.7598 | 0.9074 | 0.1476 | 0.1476 |
| pretrained | ap50 | 0.3622 | 0.2092 | -0.1530 | 0.1530 |
| pretrained | fppi | 0.1478 | 0.0192 | -0.1286 | 0.1286 |
| group_dro | precision | 0.8326 | 0.7714 | -0.0611 | 0.0611 |
| group_dro | recall | 0.4428 | 0.2500 | -0.1928 | 0.1928 |
| group_dro | fnr | 0.5572 | 0.7500 | 0.1928 | 0.1928 |
| group_dro | ap50 | 0.5642 | 0.3171 | -0.2470 | 0.2470 |
| group_dro | fppi | 0.3447 | 0.1538 | -0.1909 | 0.1909 |

### External evaluation

**Miss rate** (`miss_rate.csv`)

| model | condition | pedestrians | detected | missed | miss_rate | miss_rate_low | miss_rate_high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| yolox_s_finetuned | day | 14935 | 12270 | 2665 | 0.1784 | 0.1724 | 0.1847 |
| yolox_s_finetuned | night | 5180 | 3908 | 1272 | 0.2456 | 0.2340 | 0.2575 |

**Miss rate gap** (`miss_rate_gap.csv`)

| model | day_miss_rate | night_miss_rate | difference | p_value |
| --- | --- | --- | --- | --- |
| yolox_s_finetuned | 0.1784 | 0.2456 | 0.0671 | 9.460e-26 |

## 5. Night DRO + Undersampling Only

*Regular: `night_dro_undersampling_only_comparison` | External: `external_dro_undersampling`*

### Regular evaluation

**Group metrics** (`group_metrics.csv`)

| model | group | images | pedestrians | tp | fp | fn | precision | recall | fnr | ap50 | fppi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pretrained | day | 8421 | 32602 | 7830 | 1245 | 24772 | 0.8628 | 0.2402 | 0.7598 | 0.3622 | 0.1478 |
| pretrained | night | 52 | 108 | 10 | 1 | 98 | 0.9091 | 0.0926 | 0.9074 | 0.2092 | 0.0192 |
| pretrained | all | 8473 | 32710 | 7840 | 1246 | 24870 | 0.8629 | 0.2397 | 0.7603 | 0.3618 | 0.1471 |
| group_dro | day | 8421 | 32602 | 13574 | 3113 | 19028 | 0.8134 | 0.4164 | 0.5836 | 0.5281 | 0.3697 |
| group_dro | night | 52 | 108 | 23 | 16 | 85 | 0.5897 | 0.2130 | 0.7870 | 0.2984 | 0.3077 |
| group_dro | all | 8473 | 32710 | 13597 | 3129 | 19113 | 0.8129 | 0.4157 | 0.5843 | 0.5275 | 0.3693 |

**Fairness gaps** (`fairness_gaps.csv`)

| model | metric | day | night | night_minus_day | absolute_gap |
| --- | --- | --- | --- | --- | --- |
| pretrained | precision | 0.8628 | 0.9091 | 0.0463 | 0.0463 |
| pretrained | recall | 0.2402 | 0.0926 | -0.1476 | 0.1476 |
| pretrained | fnr | 0.7598 | 0.9074 | 0.1476 | 0.1476 |
| pretrained | ap50 | 0.3622 | 0.2092 | -0.1530 | 0.1530 |
| pretrained | fppi | 0.1478 | 0.0192 | -0.1286 | 0.1286 |
| group_dro | precision | 0.8134 | 0.5897 | -0.2237 | 0.2237 |
| group_dro | recall | 0.4164 | 0.2130 | -0.2034 | 0.2034 |
| group_dro | fnr | 0.5836 | 0.7870 | 0.2034 | 0.2034 |
| group_dro | ap50 | 0.5281 | 0.2984 | -0.2297 | 0.2297 |
| group_dro | fppi | 0.3697 | 0.3077 | -0.0620 | 0.0620 |

### External evaluation

**Miss rate** (`miss_rate.csv`)

| model | condition | pedestrians | detected | missed | miss_rate | miss_rate_low | miss_rate_high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| yolox_s_finetuned | day | 14935 | 11624 | 3311 | 0.2217 | 0.2151 | 0.2284 |
| yolox_s_finetuned | night | 5180 | 3404 | 1776 | 0.3429 | 0.3301 | 0.3559 |

**Miss rate gap** (`miss_rate_gap.csv`)

| model | day_miss_rate | night_miss_rate | difference | p_value |
| --- | --- | --- | --- | --- |
| yolox_s_finetuned | 0.2217 | 0.3429 | 0.1212 | 5.907e-67 |

## 6. Night DRO (epoch 5, batch size 8)

*Regular: `night_dro_comparison_epoch5` | External: `external_night_dro_bs8`*

### Regular evaluation

**Group metrics** (`group_metrics.csv`)

| model | group | images | pedestrians | tp | fp | fn | precision | recall | fnr | ap50 | fppi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pretrained | day | 8421 | 32602 | 7830 | 1245 | 24772 | 0.8628 | 0.2402 | 0.7598 | 0.3622 | 0.1478 |
| pretrained | night | 52 | 108 | 10 | 1 | 98 | 0.9091 | 0.0926 | 0.9074 | 0.2092 | 0.0192 |
| pretrained | all | 8473 | 32710 | 7840 | 1246 | 24870 | 0.8629 | 0.2397 | 0.7603 | 0.3618 | 0.1471 |
| group_dro | day | 8421 | 32602 | 9912 | 2378 | 22690 | 0.8065 | 0.3040 | 0.6960 | 0.4233 | 0.2824 |
| group_dro | night | 52 | 108 | 18 | 9 | 90 | 0.6667 | 0.1667 | 0.8333 | 0.2455 | 0.1731 |
| group_dro | all | 8473 | 32710 | 9930 | 2387 | 22780 | 0.8062 | 0.3036 | 0.6964 | 0.4228 | 0.2817 |

**Fairness gaps** (`fairness_gaps.csv`)

| model | metric | day | night | night_minus_day | absolute_gap |
| --- | --- | --- | --- | --- | --- |
| pretrained | precision | 0.8628 | 0.9091 | 0.0463 | 0.0463 |
| pretrained | recall | 0.2402 | 0.0926 | -0.1476 | 0.1476 |
| pretrained | fnr | 0.7598 | 0.9074 | 0.1476 | 0.1476 |
| pretrained | ap50 | 0.3622 | 0.2092 | -0.1530 | 0.1530 |
| pretrained | fppi | 0.1478 | 0.0192 | -0.1286 | 0.1286 |
| group_dro | precision | 0.8065 | 0.6667 | -0.1398 | 0.1398 |
| group_dro | recall | 0.3040 | 0.1667 | -0.1374 | 0.1374 |
| group_dro | fnr | 0.6960 | 0.8333 | 0.1374 | 0.1374 |
| group_dro | ap50 | 0.4233 | 0.2455 | -0.1778 | 0.1778 |
| group_dro | fppi | 0.2824 | 0.1731 | -0.1093 | 0.1093 |

### External evaluation

**Miss rate** (`miss_rate.csv`)

| model | condition | pedestrians | detected | missed | miss_rate | miss_rate_low | miss_rate_high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| yolox_s_finetuned | day | 14935 | 10988 | 3947 | 0.2643 | 0.2573 | 0.2714 |
| yolox_s_finetuned | night | 5180 | 3243 | 1937 | 0.3739 | 0.3609 | 0.3872 |

**Miss rate gap** (`miss_rate_gap.csv`)

| model | day_miss_rate | night_miss_rate | difference | p_value |
| --- | --- | --- | --- | --- |
| yolox_s_finetuned | 0.2643 | 0.3739 | 0.1097 | 1.574e-50 |

## 7. Night DRO (batch size 16)

*Regular: `night_dro_bs16_comparison` | External: `external_night_dro_bs16`*

### Regular evaluation

**Group metrics** (`group_metrics.csv`)

| model | group | images | pedestrians | tp | fp | fn | precision | recall | fnr | ap50 | fppi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pretrained | day | 8421 | 32602 | 7830 | 1245 | 24772 | 0.8628 | 0.2402 | 0.7598 | 0.3622 | 0.1478 |
| pretrained | night | 52 | 108 | 10 | 1 | 98 | 0.9091 | 0.0926 | 0.9074 | 0.2092 | 0.0192 |
| pretrained | all | 8473 | 32710 | 7840 | 1246 | 24870 | 0.8629 | 0.2397 | 0.7603 | 0.3618 | 0.1471 |
| group_dro | day | 8421 | 32602 | 14097 | 3764 | 18505 | 0.7893 | 0.4324 | 0.5676 | 0.5281 | 0.4470 |
| group_dro | night | 52 | 108 | 28 | 15 | 80 | 0.6512 | 0.2593 | 0.7407 | 0.3072 | 0.2885 |
| group_dro | all | 8473 | 32710 | 14125 | 3779 | 18585 | 0.7889 | 0.4318 | 0.5682 | 0.5274 | 0.4460 |

**Fairness gaps** (`fairness_gaps.csv`)

| model | metric | day | night | night_minus_day | absolute_gap |
| --- | --- | --- | --- | --- | --- |
| pretrained | precision | 0.8628 | 0.9091 | 0.0463 | 0.0463 |
| pretrained | recall | 0.2402 | 0.0926 | -0.1476 | 0.1476 |
| pretrained | fnr | 0.7598 | 0.9074 | 0.1476 | 0.1476 |
| pretrained | ap50 | 0.3622 | 0.2092 | -0.1530 | 0.1530 |
| pretrained | fppi | 0.1478 | 0.0192 | -0.1286 | 0.1286 |
| group_dro | precision | 0.7893 | 0.6512 | -0.1381 | 0.1381 |
| group_dro | recall | 0.4324 | 0.2593 | -0.1731 | 0.1731 |
| group_dro | fnr | 0.5676 | 0.7407 | 0.1731 | 0.1731 |
| group_dro | ap50 | 0.5281 | 0.3072 | -0.2209 | 0.2209 |
| group_dro | fppi | 0.4470 | 0.2885 | -0.1585 | 0.1585 |

### External evaluation

**Miss rate** (`miss_rate.csv`)

| model | condition | pedestrians | detected | missed | miss_rate | miss_rate_low | miss_rate_high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| yolox_s_finetuned | day | 14935 | 11987 | 2948 | 0.1974 | 0.1911 | 0.2039 |
| yolox_s_finetuned | night | 5180 | 3681 | 1499 | 0.2894 | 0.2772 | 0.3019 |

**Miss rate gap** (`miss_rate_gap.csv`)

| model | day_miss_rate | night_miss_rate | difference | p_value |
| --- | --- | --- | --- | --- |
| yolox_s_finetuned | 0.1974 | 0.2894 | 0.0920 | 5.224e-43 |

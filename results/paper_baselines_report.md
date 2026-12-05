# Replication report

This report states what the replication of *Bias behind the Wheel* (Li et al., TOSEM 2025) reproduces, and what our
own detections show. Every number with decimals below is a value in a committed table under `results/tables/` or
`results/parity/`, and `tests/test_doc_sync.py` checks that it is. Rates and EODs are in percent; an EOD is the
unprivileged group's TPR minus the privileged group's, so a negative EOD means the unprivileged group (female, child,
dark skin) is missed more often. The differences from the paper are listed in [DEVIATIONS.md](../DEVIATIONS.md) and
cited here by ID.

## Summary

- **The protocol is reproduced.** Our evaluation code, run on the authors' released detections, gives every printed
  value and significance mark of Tables 7, 9 and 10, Table 8 apart from two cells the paper prints wrongly, 90 of
  Table 11's 96 cells, every count behind Figs. 2–3, and Fig. 4's box sizes apart from one pedestrian.
- **Six of the eight detectors are reproduced.** Ported to PyTorch (D1), YOLOX, RetinaNet, Faster R-CNN, Cascade
  R-CNN, CSP and MGAN give the authors' detections on all 8,311 test images within parity layer 2's tolerances. ALFNet
  and PRNet give them on CityPersons and EuroCity Persons, not on BDD100K (D6).
- **The paper's findings hold for those six.** From our own detections, they give every printed value of Tables 7–10
  within parity layer 3's allowance, and the mean of the six matches the paper's mean for them in every cell.
- **The age gap is the only large and consistent one.** Children are missed more than adults by every detector,
  overall and in every scenario. Over all test images (Table 7) the gender and skin-tone gaps stay under 4 points. In
  the scenario partitions single detectors reach about 6 points for gender at night, and up to 10 for skin tone in
  small groups. After Holm's correction the gender gaps at night stay significant for four detectors, and no
  skin-tone gap in a scenario partition does.

## Parity with the paper

| Layer | Compares | Outcome |
|---|---|---|
| 1, evaluation | Our metric code on the authors' released detections, against the paper's 744 printed cells, and against the authors' files behind Figs. 2–4 | Tables 7, 9 and 10: every cell. Table 8: all but two, the paper's errors below. Table 11: 90 of 96. Figs. 2–3: all 256 counts. Fig. 4: every bin but one |
| 2, ports | Each port's detections against the authors' first released run, image by image | Six detectors pass; ALFNet and PRNet fail on BDD100K |
| 3, end to end | Our detections, scored by our code, against the paper's printed MRs and EODs, and the MRs and EODs the authors' counts give for Figs. 2–3 | YOLOX, RetinaNet, Faster R-CNN and Cascade R-CNN: 84 of 84 values. CSP and MGAN: 83 of 84. ALFNet: 76; PRNet: 21. Figs. 2–3: every value of the six reproduced detectors |

**Layer 1.** The ten released runs per detector give identical counts in Tables 7–10, so one run stands for them. In
Table 8 the paper's "Average" light-skin miss rate in daytime is 27.31 % and its EOD 0.15 %, where the mean of the
paper's own eight detector rows gives 27.12 % and -0.04 %: the authors' workbook types that row's total as 2319
where every detector row has 2313 (`PAPER_ERRORS` in `src/dbtw/parity/layer1.py`). Table 11 subsamples the adults
without a stated seed (D2), so we compare the paper's adult values with the range of our draws. At 20 % adults the
paper's adult miss rates for CSP (34.95 %), MGAN (30.65 %) and PRNet (42.09 %) lie below our lowest draws (35.54 %,
31.50 % and 42.48 %), and their EODs outside our range; every other Table 11 cell lies within it. Under our sampling,
values that far out for three detectors at once are unlikely, which suggests the paper sampled differently; it does
not say how.

The paper draws Figs. 2–4 without printing values, so layer 1 checks them against the authors' files. Each group's
pedestrians and detected pedestrians, per dataset and detector, equal the counts in the authors' `RQ1-overall.xlsx`.
Our Fig. 4 groups equal the box sizes in the authors' Fig. 4 files, cell by cell, except that one EuroCity Persons
daytime pedestrian is detected by every detector in ours and not in theirs; no released script builds those files.
Two statements in the paper's text do not hold on the authors' own data. The paper says seven of eight detectors miss
women significantly more often on EuroCity Persons at night; the authors' counts give six under the paper's test. It
says no child's and no undetected pedestrian's box is over 400 px high or 200 px wide; the authors' files
hold a few of each (1 to 9) that are, as do ours.

**Layer 2.** YOLOX and RetinaNet pair every one of the authors' detections. Faster R-CNN, Cascade R-CNN, CSP and MGAN
leave between 4 and 26 detections, out of 19,000 to 35,000, outside an agreeing pair. ALFNet and PRNet agree with the
authors on CityPersons and EuroCity Persons, where none of their detections disagree. On BDD100K, a share of 0.268374
of ALFNet's detections disagree, and 1.000000 of PRNet's. The authors do not say how they ran these two models, which
are built for one input size, on BDD100K's 1280 × 720 images (D6).

**Layer 3.** CSP's and MGAN's one value outside the allowance is Table 11's adult miss rate at 20 %, which layer 1
also fails. ALFNet's and PRNet's failures follow from layer 2, and they pull the paper's "Average" row off: 44 of its
72 values pass. The mean of the six detectors that pass layer 2 matches the paper's mean for them in all 72. Because
of ALFNet and PRNet, our "Average" rows below are not the paper's; the six reproduced detectors' rows are. In Figs.
2–3 the seven values outside the allowance are all ALFNet's and PRNet's on BDD100K.

![Our MRs and EODs against the paper's](figures/parity_layer3.svg)

## Findings from our detections

### Overall (Table 7)

| Attribute | Average MR, privileged | Average MR, unprivileged | Average EOD | EOD interval |
|---|---|---|---|---|
| Gender (male, female) | 19.27 | 20.55 | -1.27 | -2.52 to -0.03 |
| Age (adult, child) | 22.91 | 43.19 | -20.28 | -24.35 to -16.30 |
| Skin (light, dark) | 28.06 | 27.65 | 0.41 | -3.21 to 3.87 |

**Age.** Every detector misses children more often than adults, significantly, also after Holm's correction. The gap
is largest for RetinaNet (-29.97) and YOLOX (-29.83) and smallest for CSP (-12.70) and MGAN (-12.95). Faster R-CNN
and Cascade R-CNN miss the fewest children (26.06 % and 26.57 %), but still five times as many as adults (5.24 % and
5.12 %).

**Gender.** Every detector misses women slightly more often than men, by at most 2.13 points (ALFNet). Four of the
eight differences are significant (two-proportion z-test); after Holm's correction only RetinaNet's (-1.87) is.

**Skin tone.** No consistent direction. The four MMDetection detectors miss light-skinned pedestrians more often
(RetinaNet: 8.33 % against 4.44 %, significant after Holm's correction), the other four dark-skinned ones by up to
3.42 points (CSP), none significantly after correction.

![Table 7, miss rates](figures/mr_table7.svg)
![Table 7, EODs](figures/eod_table7.svg)

### Per dataset (Figs. 2–3)

On each dataset alone, the gender gap is significant for no detector on CityPersons, for one on EuroCity Persons by day
(RetinaNet, -2.76), and for six of eight at night, where women are missed more by up to 9.22 points (ALFNet), 9.07
(CSP) and 7.99 (PRNet). On BDD100K two are. The age gap is significant in 30 of the 32 dataset and detector pairs; the
two exceptions are CSP and MGAN on BDD100K (-1.26 and -1.51), whose ports agree with the authors' detections there.

![Fig. 2, miss rates](figures/mr_figure2.svg)
![Fig. 2, EODs](figures/eod_figure2.svg)
![Fig. 3, miss rates](figures/mr_figure3.svg)
![Fig. 3, EODs](figures/eod_figure3.svg)

### Box sizes (Fig. 4)

Children's boxes, like those of the pedestrians every detector misses, are small: more than half of each group is
under 100 px high, against a quarter of adults and a fifth of the pedestrians every detector finds, and two thirds of
children's and three quarters of undetected pedestrians' boxes are under 50 px wide, against fewer than half of the
other two groups'. This supports the paper's explanation of the age gap by box size. The figure counts widths and
heights in 50 px steps merged until every cell holds at least 10 boxes, instead of plotting each pedestrian (D7).

![Fig. 4](figures/figure4.svg)

### Scenarios (Tables 8–10)

The age gap appears in every scenario: the average EOD is -22.70 by day and -25.78 at night (Table 8), -18.45, -21.42
and -17.09 from the lowest to the highest contrast level (Table 9), and -21.66 without rain and -22.32 in rain
(Table 10). The night-time and rainy groups are small, so their intervals are wide: the rainy average runs from
-42.58 to -1.82.

The gender gap widens at night, to an average of -3.48, against -0.13 by day: it is significant for six of the eight
detectors at night (four after Holm's correction, the largest ALFNet's -6.09). The average skin-tone gap stays within
3 points in every scenario (2.93 at night) and is never significant. Single detectors' skin-tone gaps reach 8.34
(RetinaNet at night) and -10.16 (CSP in rain), in small groups, and none is significant after Holm's correction.

![Table 8, miss rates](figures/mr_table8.svg)
![Table 8, EODs](figures/eod_table8.svg)
![Table 9, miss rates](figures/mr_table9.svg)
![Table 9, EODs](figures/eod_table9.svg)
![Table 10, miss rates](figures/mr_table10.svg)
![Table 10, EODs](figures/eod_table10.svg)

### Fewer adults (Table 11)

Children are not subsampled, so their miss rate is fixed. Keeping 80 % down to 20 % of the adults moves the adult
miss rate within a band of under 5 points, and the age gap stays significant in every draw for every detector: it
does not come from the groups' sizes.

![Table 11](figures/table11.svg)

## Beyond the paper

These statistics are ours, computed beside the replication (`results/tables/`):

- **Intervals.** Each MR has a Wilson 95 % interval and each EOD a Newcombe interval. They show which scenario groups
  are too small for a firm conclusion, such as the rainy and night-time children.
- **Holm's correction**, with each table as one family of tests, removes most gender and skin-tone significance marks
  and keeps every overall age mark (Table 7).
- **One-to-one matching.** The authors match each pedestrian to its best detection even when another pedestrian
  already took it. Matching each detection to at most one pedestrian (`one_to_one.csv`) changes no uncorrected
  significance mark in Tables 7–10 and moves no Table 7 EOD by as much as one point. Five Holm-corrected marks change:
  in Table 7, ALFNet's gender gap and Faster R-CNN's skin-tone gap become significant; MGAN's age gap at night loses
  its mark; and Faster R-CNN's and Cascade R-CNN's skin-tone gaps at the middle contrast level gain one. The age
  finding does not depend on the matching.

## Limitations

- ALFNet and PRNet are not reproduced on BDD100K (D6), so their rows, and the "Average" rows that include them,
  differ from the paper's.
- Table 11's draws cannot be repeated without the authors' seed and sampling (D2); three of the paper's 20 % cells lie
  outside ours.
- The detectors run as PyTorch ports (D1). Layer 2 bounds the difference for each detector.
- Fig. 4 is drawn from binned counts (D7). One pedestrian in the authors' Fig. 4 files cannot be explained from their
  released detections, and two statements the paper makes about Figs. 2 and 4 disagree with the authors' own files.
- Only the test images carry demographic labels, and some scenario groups are small: the rainy partition has 20
  children.

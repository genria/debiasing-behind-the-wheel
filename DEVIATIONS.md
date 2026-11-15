# Deviations from the paper

Every way this replication differs from the paper (Li et al., TOSEM 2025) and the authors' code, however small. Each
entry says what differs, why, and what bounds its effect. The IDs follow the project's design numbering; an entry
appears here when the code that implements it does, so the list need not start at D1. Code that implements an entry
carries a `# Deviation Dn` comment; `tests/test_doc_sync.py` checks that the IDs here and in the code agree.

| ID | Deviation | Reason | Effect bounded by |
|---|---|---|---|
| D2 | Table 11 subsamples the adults 1,000 times per proportion from one recorded seed (`SEED` in `src/dbtw/evaluation/sensitivity.py`), and compares the paper's adult MRs and EODs with the range of those draws. Pedestrians are pooled over the four datasets, each adult counts by the share of the ten released runs that detected it, and a draw keeps `round(proportion × adults)` adults. Each detector gets its own draws, from one generator consumed in the order of `DETECTORS`. A shaded (significant) cell must be significant in every draw, an unshaded one in none | The paper states no seed and no sampling details, so its draws cannot be repeated | The child MRs, which subsampling does not change, are compared exactly; the adult MRs and EODs only as lying within our range (parity layer 1) |
| D3 | The two-proportion z-test is computed from its formula (pooled proportion, normal approximation, two-sided) instead of by calling statsmodels' `proportions_ztest`, as the authors' `evaluation.py` does | Avoids a statistics library for one formula; the formula is the one statsmodels implements | Parity layer 1: every significance mark in Tables 7–10 is reproduced |
| D4 | The weather partition (Table 10) is scored against the authors' RQ1 detections of the same images, found by image name in the four dataset folders | The authors' `labels.zip` has ground truth for the weather partition but no detection folder | Parity layer 1: every value and significance mark of Table 10 is reproduced |

# Tasks

Every task is predicted from one frozen feature vector per subject, with the same probes for every model. A task runs on a dataset only when that dataset's label file has the column.

| Task | Type | Reported | Datasets |
|---|---|---|---|
| **Sex** | classification | balanced accuracy, AUC | all |
| **Age** | regression | MAE in years, R² | all |
| **BMI** | regression | MAE, R² | HBN, NKI, PNC, BHRC, CCNP, UCLA |
| **p factor** | regression | MAE, R² | HBN, NKI, PNC, BHRC, CCNP |
| **p factor ≠ 0** | classification | balanced accuracy, AUC | PNC |
| **Internalizing** | regression | MAE, R² | HBN, NKI, PNC, BHRC, CCNP |
| **Externalizing** | regression | MAE, R² | HBN, NKI, PNC, BHRC, CCNP |
| **Handedness** | classification, left vs right | balanced accuracy, AUC | PNC, HBN, NKI, PAN, ADHD200, ABIDE |
| **Cognition** | regression | MAE, R² | ADHD200, UCLA, MIND, ABIDE |
| **Symptoms** | regression | MAE, R² | UCLA, MIND, ABIDE |
| **ADHD** | classification, matched pairs | balanced accuracy, AUC | ADHD200 |
| **Autism** | classification, matched pairs | balanced accuracy, AUC | ABIDE |
| **Diagnosis** | classification, matched pairs | balanced accuracy, AUC | UCLA |
| **MCI** | classification, matched pairs | balanced accuracy, AUC | MIND |

ADHD200, PAN, UCLA, MIND and ABIDE are [next](datasets/index.md#next): their labels are ready, and the foundation models are scored on them after January 5, 2027.

## Label definitions

`sex`
:   1 for female, 0 for male.

`p_factor`, `internalizing`, `externalizing`
:   The Reproducible Brain Charts harmonized scores, `*_mcelroy_harmonized_all_samples`. In NKI they exist for 139 subjects only, because the CBCL they come from covers children.

`p_factor_nonzero`
:   1 when the harmonized p factor is above its floor, meaning at least one endorsed symptom, and 0 at the floor.

`handedness`
:   1 for left, 0 for right. Not used in BHRC and CCNP, where 35 and 7 subjects are left handed. ADHD200 has 25, so its scores are shown but not ranked.

`cognition`
:   One overall score on the scale of an IQ. ADHD200 and ABIDE: full scale IQ, measured with different tests per site. UCLA: the Vocabulary and Matrix Reasoning tests of the WAIS, added up and scaled to mean 100 and standard deviation 15, not corrected for age. MIND: total cognition of the NIH Toolbox, corrected for age. The tests differ, so errors can't be compared between datasets.

`symptoms`
:   Psychiatric symptoms from a questionnaire. UCLA: the mean of the 58 items of the Hopkins Symptom Checklist, 0 to 3. MIND: the PHQ-9 depression score, 0 to 27. ABIDE: the raw total of the Social Responsiveness Scale, where a higher score means more autistic traits, for 280 people from five sites.

`adhd`
:   1 for any type of ADHD, 0 for typically developing. Filled for matched pairs only, numbered in the column `pair`.

`autism`
:   1 for autism spectrum disorder, 0 for a control. Matched pairs only: same site, same type of scan, same sex and at most two years apart.

`diagnosis`
:   1 for schizophrenia, bipolar disorder or ADHD, 0 for a healthy control. Matched pairs only: same scanner, same sex and at most three years apart. The 63 patients have bipolar disorder (25), ADHD (22) or schizophrenia (16).

`mci`
:   1 for mild cognitive impairment, 0 for cognitively normal. Matched pairs only: same sex and at most two years apart.

The full source and license of every label file is in [`labels/README.md`](https://github.com/epics-lab/BrainFMBench/blob/main/labels/README.md).

## Chance level

Every heatmap cell is compared with chance: 0.5 for balanced accuracy and AUC, 0 for R², and the MAE of a model that always predicts the training mean for MAE. A row counts toward the ranking only when some model clears chance by a clear margin and both groups of a classification task are large enough, see [Protocol](protocol.md#ranking). Every other task is still scored and shown.

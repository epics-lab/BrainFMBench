# Labels

`NKI.csv`, `HBN.csv`, `PNC.csv`, `BHRC.csv` and `CCNP.csv` are derived from the participant tables of
[Reproducible Brain Charts (RBC)](https://reprobrainchart.github.io/), which shares these
studies without a data use agreement under **CC BY-NC-SA 4.0**. These label files are
therefore distributed under CC BY-NC-SA 4.0, not under the repository's MIT license
(which covers the code).

| File | Study | Columns |
| --- | --- | --- |
| `NKI.csv` | NKI Rockland Sample | sex, age, bmi, p_factor, internalizing, externalizing, handedness |
| `HBN.csv` | Healthy Brain Network | sex, age, bmi, p_factor, internalizing, externalizing, handedness |
| `PNC.csv` | Philadelphia Neurodevelopmental Cohort | sex, age, bmi, p_factor_nonzero, p_factor, internalizing, externalizing, handedness |
| `BHRC.csv` | Brazil High Risk Cohort | sex, age, bmi, p_factor, internalizing, externalizing |
| `CCNP.csv` | Chinese Color Nest Project | sex, age, bmi, p_factor, internalizing, externalizing |
| `ADHD200.csv` | ADHD-200 Sample | sex, age, handedness, cognition, adhd, pair |
| `PAN.csv` | Precision Aging Network | sex, age, handedness |
| `UCLA.csv` | UCLA Consortium for Neuropsychiatric Phenomics | sex, age, bmi, cognition, symptoms, diagnosis, pair |
| `MIND.csv` | Michigan Neural Distinctiveness Study | sex, age, cognition, symptoms, mci, pair |

`sex` is 1 for female and 0 for male. `p_factor_nonzero` is 1 when RBC's harmonized p factor
(`p_factor_mcelroy_harmonized_all_samples`) is above its floor value (no endorsed symptoms) and
0 at the floor. `p_factor` is the harmonized p factor itself, and `internalizing` and `externalizing`
are the matching harmonized scores (`internalizing_mcelroy_harmonized_all_samples`,
`externalizing_mcelroy_harmonized_all_samples`). In NKI these scores exist for 139 of 958 subjects,
because the CBCL they are derived from covers children only. `handedness` is 1 for left and 0 for
right; other values are left empty. BHRC and CCNP have no handedness column, because only 35 and 7 of their subjects are left
handed (PNC 201, HBN 112, NKI 88). PNC includes the 1439 subjects whose T1w passes RBC QC, BHRC 542 and CCNP 178. BHRC is longitudinal: the first session that passes QC is used, and its labels come from that same session. For HBN and NKI, the scores and handedness come from the session whose age matches the age label.

## Datasets outside RBC

These four have labels only for now. Models are scored on them as soon as the scans are preprocessed.

- **ADHD200** comes from the open bucket of the [International Neuroimaging Data-sharing Initiative](https://fcon_1000.projects.nitrc.org/indi/adhd200/)
  (`s3://fcp-indi/data/Projects/ADHD200`), which shares the ADHD-200 Sample for non commercial research. It holds the first session of
  the 885 people whose T1w was not marked questionable by the site and who have FreeSurfer results. 25 people from NeuroIMAGE are left out, because the table
  says their data needs permission to use. `adhd` is 1 for any type of ADHD and 0 for typically developing.
  It is filled for 223 matched pairs only, numbered in `pair`: same site, same type of scan, same sex and at most two years apart.
  The type of scan is read from the file sizes, because some sites used more than one. Scoring keeps a pair on one side of every split.
  `cognition` is the full scale IQ (`Full4 IQ`), measured with different tests per site. `handedness` is the sign of the
  handedness score at NYU and the word in the table everywhere else.
- **PAN** comes from [OpenNeuro ds007522](https://doi.org/10.18112/openneuro.ds007522.v3.0.2), version 3.0.2, CC0. First visit only.
  Six people whose scans appear under two names are left out. Papers have to include the network's writing block, see the dataset's README.
- **UCLA** comes from [OpenNeuro ds000030](https://doi.org/10.18112/openneuro.ds000030.v1.0.0), version 1.0.0, CC0. The 48 scans with a
  known ghost artifact are left out. `bmi` is from the health questionnaire. `cognition` adds up the raw scores of WAIS Vocabulary
  and Matrix Reasoning, each standardized, scaled to mean 100 and standard deviation 15. `symptoms` is the mean of the 58 items of
  the Hopkins Symptom Checklist. `diagnosis` is 1 for schizophrenia, bipolar disorder or ADHD and 0 for a control, for 63 matched
  pairs numbered in `pair`: same scanner, same sex and at most three years apart. The FreeSurfer features are from [Gorgolewski et al. 2017](https://doi.org/10.12688/f1000research.11964.2).
- **MIND** comes from [OpenNeuro ds007857](https://doi.org/10.18112/openneuro.ds007857.v1.0.4), version 1.0.4, CC0. Only people of 65 and
  older who were scanned after the scanner upgrade. `cognition` is the NIH Toolbox total score corrected for age (`NIH_Cog_CSS`),
  `symptoms` the PHQ-9 total. `mci` is 1 for mild cognitive impairment and 0 for cognitively normal, for 50 matched pairs
  numbered in `pair`: same sex and at most two years apart.

## References

If you use these labels, please cite RBC and the original studies:

- Shafiei, G. et al. Reproducible Brain Charts: An open data resource for mapping brain
  development and its associations with mental health. *Neuron* 113(22), 3758–3779 (2025).
  https://doi.org/10.1016/j.neuron.2025.08.026
- Nooner, K. B. et al. The NKI-Rockland Sample. *Front. Neurosci.* 6, 152 (2012).
  https://doi.org/10.3389/fnins.2012.00152
- Salum, G. A. et al. High risk cohort study for psychiatric disorders in childhood: rationale, design, methods and preliminary results. *Int. J. Methods Psychiatr. Res.* 24, 58–73 (2015).
  https://doi.org/10.1002/mpr.1459
- Liu, S. et al. Chinese Color Nest Project: an accelerated longitudinal brain-mind cohort. *Dev. Cogn. Neurosci.* 52, 101020 (2021).
  https://doi.org/10.1016/j.dcn.2021.101020
- Alexander, L. M. et al. An open resource for transdiagnostic research in pediatric mental
  health and learning disorders. *Sci. Data* 4, 170181 (2017). https://doi.org/10.1038/sdata.2017.181
- Satterthwaite, T. D. et al. Neuroimaging of the Philadelphia Neurodevelopmental Cohort.
  *NeuroImage* 86, 544–553 (2014). https://doi.org/10.1016/j.neuroimage.2013.07.064
- ADHD-200 Consortium. The ADHD-200 Consortium: a model to advance the translational potential of neuroimaging in clinical
  neuroscience. *Front. Syst. Neurosci.* 6, 62 (2012). https://doi.org/10.3389/fnsys.2012.00062
- Barnes, C. A. et al. Precision Aging Network: Closing the Gap Between Cognitive Healthspan and Human Lifespan. OpenNeuro,
  ds007522, version 3.0.2. https://doi.org/10.18112/openneuro.ds007522.v3.0.2
- Poldrack, R. A. et al. A phenome-wide examination of neural and cognitive function. *Sci. Data* 3, 160110 (2016).
  https://doi.org/10.1038/sdata.2016.110
- Gagnon, H. et al. Michigan Neural Distinctiveness (MiND) study protocol: investigating the scope, causes, and consequences of
  age-related neural dedifferentiation. *BMC Neurol.* 19, 61 (2019). https://doi.org/10.1186/s12883-019-1294-6

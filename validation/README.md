# Computational validation

This directory preserves the completed GitHub Actions outputs for run 50311211681, commit 34605be6fcb95d1368d0e99457656c1afcda7807.
https://github.com/zikas007/BRFSS_MSE_Mental_Health/actions/runs/50311211681

The three original ZIP archives in archives/ match the SHA-256 digests reported by GitHub. Extracted CSVs and logs are provided in python/, r_2019/ and r_2023/ for inspection.

- Python: 158 contrasts, identical model keys and sample sizes to the frozen reference; maximum absolute coefficient deviation 2.5763e-13; maximum absolute standard error deviation 6.3005e-15.
- R survey: 66 comparisons per year (22 regression contrasts under three singleton policies), 132 total; identical sample sizes throughout. Maximum absolute coefficient deviations 3.5916e-14 (2019), 3.2585e-14 (2023). Matched relative standard error deviations under remove and domain-average policies no greater than 7.5147e-15 and 6.3347e-15, respectively. All validation gates passed.
- Under unmatched averaging conventions the 2023 standard error discrepancy was up to 2.3364%, attributable to full geographic and domain scaling. This is documented in the original audit. The primary estimates remain unchanged.
- Validation covers the specified regression models only, not all propensity-weighted variance estimators, splines, subgroup models or the new cap sensitivity.

The frequency-cap sensitivity is additionally reproducible by running scripts/check_frequency_caps.py from the repository root; outputs are in cap_sensitivity/. This uses the existing harmonized data and frozen reference. All 112 contrast results have been calculated in Python; no Holm-adjusted significance decision changes across the four limits. No primary outputs are overwritten.

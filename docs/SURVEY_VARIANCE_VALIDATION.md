# Independent survey-variance audit (GitHub run 50304778529)

The original Python point estimates and full-geographical-design variance convention are unchanged. The `remove` policy is numerically equivalent to the zero-singleton variance calculation. The Python main analysis scales that variance by H/(H-L), where H is the number of original geographical strata and L is the number of original singleton strata. R survey 4.5 with survey.adjust.domain.lonely=FALSE scales the zero-singleton variance by H_D/(H_D-L_D), where H_D denotes strata represented in the domain and L_D counts represented strata that were singletons in the original design. These counts were computed independently from the packaged NPZ files. The resulting domain-average standard errors agree with all 44 R average contrasts to numerical precision. All 44 remove comparisons and all 132 coefficient comparisons also agree. The adjust policy is a distinct sensitivity calculation, not an equivalent Python variance estimator. Using the same full-design degrees of freedom and Holm families, none of the 132 significance decisions changed relative to the original Python full-design average results. The 1% numerical tolerance was not relaxed. These checks cover the four regression specifications in the R script only; they do not independently validate the IPW and overlap-weighting variance formulas or the exploratory spline and subgroup models.

## Files
- scripts/verify_survey.R: updated validation script, retains original comparison and adds like-for-like domain-average checks. This revised R script has been checked statically but not executed here. The saved R outputs have already been audited independently in Python.
- scripts/audit_r_validation.py: reproducible audit of the original R artifacts (2019 and 2023), referencing the repository's harmonized NPZ datasets and association CSV.
- audit_results: full audit of the existing outputs, stratum counts and summary.

## Reproduce without running R again
From the repository directory, with the existing R artifacts saved locally and Python dependencies installed:

```sh
python scripts/audit_r_validation.py --repo . --r2019 brfss-r-validation-2019.zip --r2023 brfss-r-validation-2023.zip --out audit_results
```

## GitHub workflow
Replace scripts/verify_survey.R and add the audit script/document if desired. The existing workflow is unchanged and will run on a push to main. This will confirm the updated R validation gate. Original logs and artifacts should be retained as evidence of the discrepancy and its resolution.

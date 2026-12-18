# Muscle-strengthening exercise frequency and mental health — BRFSS

Reproducibility package for a retrospective analysis of the 2019 and 2023 BRFSS waves. No causal interpretation. See `docs/ANALYSIS_PLAN.md` and `docs/LITERATURE.md`.

## Run on GitHub (recommended)
1. Create an empty private GitHub repository named `BRFSS_MSE_Mental_Health` (no initial README). Extract this archive and push the **contents** of its root, including hidden `.github/` directory. Do not upload the ZIP as the sole file.
2. On GitHub: Actions -> Reproduce BRFSS results and validate survey inference -> Run workflow -> main. A push to main also runs it.
3. Download artifact `brfss-validation-results` at the bottom of the completed run. The workflow runs Python, verifies the package data checksums and frozen reference results, runs R `survey` and compares coefficients, n, and SEs against Python. `r_validation.csv` contains per-contrast and policy results. A failing check is a scientific gate: inspect logs and differences; do not declare validation successful just because output files exist.
4. Share the artifact and, if failed, the Actions log for interpretation.

Local: from repository root, `python -m pip install -r requirements.txt`, `python scripts/analyze.py`, `python scripts/export_for_r.py`, install R package `survey`, then `Rscript scripts/verify_survey.R`. R uses actual data and independent `svyglm` fits; comparisons include three singleton policies. R has not been executed in the preparation environment. The workflow is provided but has not been run on GitHub. Workflow only reads repository; no credentials needed for computation.

## Data provenance
`data/harmonized_2019.npz` and `data/harmonized_2023.npz` contain 811,008 eligible common-geography records from the supplied public-use survey archives (851,591 raw). Original ZIP SHA-256 and columns in `provenance/source_round5/extract.log`. Verify packaged hashes: `sha256sum -c data/SHA256SUMS`. 2023 source is September 2024 350-column release, not the February 2025 345-column download. Public release availability and comparability must be documented before publishing. Repository is intended for private validation until authors verify dissemination conditions and ethics. Raw data are not duplicated. To rebuild with original archives: `python provenance/source_round5/extract.py /absolute/path/LLCP2019XPT.zip /absolute/path/LLCP2023XPT.zip`; `python provenance/source_round5/export.py`; then copy both generated `harmonized_*.npz` to `data/`. The archived Python extraction relies on pinned pandas internals. Historical Round 6 analysis scripts, figures and results are under `provenance/` for transparency; to reproduce them set BRFSS_INPUT to absolute data directory and run `python provenance/run.py` followed by `python provenance/additional.py`.

`results/` contains newly executed analyses, not simulated results. See `docs/REVIEW.md` for remaining submission gates. No clustering or machine learning is part of the manuscript. No external peer review has taken place. No license for original authors' code is assigned without their approval; CDC source terms remain applicable.

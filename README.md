# Rasch–EFA student-item analysis

> **DEMONSTRATION / SYNTHETIC ONLY.** All committed data, figures, tables, clusters, loadings, fit statistics, and numerical results are generated from artificial responses. They are not findings about real students or an actual assessment.

## Motivation

This reproducible scaffold explores item difficulty and fit, residual item structure, latent dimensionality, and strongest factor–item associations while keeping confidential assessment data off GitHub. It demonstrates analysis mechanics and terminology without fabricating real-study conclusions.

## Repository layout

| Path | Purpose |
|---|---|
| `data/synthetic/` | Reproducibly generated binary matrix with artificial IDs |
| `scripts/` | Generator, Rasch/cluster/EFA workflow, and skill-map template |
| `outputs/synthetic/` | Labeled CSV/JSON demonstration tables |
| `figures/synthetic/` | Labeled parallel-analysis plot and loading heatmaps |
| `docs/` | Methodological limitations and secure real-data transition |
| `run_all.sh` | One-command pipeline |

## Reproduce

Python 3.11+ is recommended. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
./run_all.sh
```

The fixed seed in `scripts/config.py` makes generation and analysis repeatable. Re-running replaces only synthetic artifacts. The input has 500 wholly artificial rows and 24 binary item columns; `synthetic_student_id` is merely a generated row key and contains no PII.

## Workflow and outputs

The pipeline generates data; calculates item proportions and corrected item–rest correlations; demonstrates a one-parameter Rasch fit with infit/outfit; clusters residuals; conducts binary-marginal parallel analysis; fits full and cluster-specific varimax EFAs; exports loading tables and heatmaps; ranks absolute loadings; and produces a blank reviewer-led skill-mapping template. See [`docs/methodology.md`](docs/methodology.md) for assumptions and limitations.

`item_discrimination_summary.csv` makes a crucial distinction: Rasch discrimination is constrained to 1, the item–rest correlation is a classical descriptive indicator, and an EFA loading is **not** an IRT discrimination parameter. A freely estimated discrimination would require a separately justified 2PL analysis.

## Moving to real data

Do not add real responses or protected item text to this repository. Follow [`docs/real_data_transition.md`](docs/real_data_transition.md): use approved secure storage, validate missingness and coding, separate real outputs, use production-grade psychometric estimation and uncertainty checks, and review content with subject-matter experts. Synthetic factor counts, clusters, values, and apparent patterns must never be reported as real findings.

## Responsible interpretation

Rasch fit flags, parallel analysis, residual clusters, and EFA are diagnostic evidence—not mechanical truth. Results depend on assumptions, estimator, rotation, correlation matrix, sample, missing-data handling, and substantive theory. The synthetic outputs exist solely to verify that the workflow runs end to end.

# Real-data transition and skill mapping

## Data governance

Real response data and question text must remain outside Git. Store them only in an approved secure environment, replace direct identifiers with study-specific pseudonyms, minimize fields, document access, and follow the applicable consent, ethics, retention, and disclosure rules. The repository ignores `data/real/`, `outputs/real/`, and `figures/real/`.

## Controlled transition

1. Freeze and archive the synthetic demonstration environment.
2. Validate a secure real-data input against a data dictionary (binary coding, missingness, unique pseudonymous row key, expected item set); never silently coerce missing responses to incorrect.
3. Configure separate real input/output paths; do not overwrite or mislabel synthetic artifacts.
4. Refit using validated psychometric software and preregistered decisions. Examine missingness, dimensionality, local dependence, targeting, uncertainty, fit, DIF, and sensitivity to correlation/estimation method.
5. Treat factor retention and cluster count as converging evidence rather than automated truth. Compare solutions and substantive plausibility.
6. Populate the generated skill-mapping template only inside the secure environment. Authorized subject-matter reviewers inspect actual item content, independently propose skills and rationales, reconcile differences, and retain an audit trail.
7. Apply disclosure review before releasing aggregate real results. Never commit row-level real responses or protected question content.

The template is deliberately blank: synthetic item labels provide no evidence about real mathematical skills.


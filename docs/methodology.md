# Methodology — DEMONSTRATION / SYNTHETIC ONLY

## Scope

Every result currently tracked in this repository comes from simulated binary responses. It is a workflow demonstration, not evidence about actual students, questions, instruction, or mathematical skills.

## Analysis sequence

1. The generator uses seed `20250811`, 500 artificial rows, 24 items, four correlated latent variables, and Bernoulli draws. Synthetic IDs are not linked to people.
2. Descriptives report response count, proportion correct, standard deviation, and corrected item–rest (point-biserial) correlation.
3. A transparent joint maximum-likelihood Rasch demonstration alternates updates of person ability and item difficulty. Extreme scores receive a finite-score correction. Infit and outfit mean squares are diagnostic summaries, not automatic deletion rules. A production analysis should use a validated Rasch package, assess convergence, uncertainty, targeting, local dependence, and differential item functioning.
4. Items are clustered by average-linkage hierarchical clustering of `1 − correlation` among Rasch residuals. Clusters are exploratory and do not prove substantive dimensions.
5. Horn parallel analysis compares observed eigenvalues with the 95th percentile from 200 independently generated binary matrices preserving item marginal probabilities. It uses phi (Pearson-on-binary) correlations. For real ordinal/binary assessment work, sensitivity analysis with tetrachoric correlations and an estimator designed for categorical data is recommended.
6. EFA uses standardized binary responses, maximum-likelihood factor analysis, and orthogonal varimax rotation. Cluster EFAs repeat the procedure within residual clusters. Factor signs and order are arbitrary; loading magnitude, stability, cross-loadings, and theory require review.
7. The three largest absolute loadings per factor are exported. A loading describes association with a latent factor; it is **not** an IRT discrimination parameter.

## Discrimination terminology

The Rasch model constrains every item discrimination (slope) to 1. The exported corrected item–rest correlation is clearly named and may be used as a classical descriptive indicator. EFA loadings must not be relabeled “discrimination.” Estimating freely varying IRT slopes would require a 2PL model, adequate sample size, model checking, standard errors, and a defensible dimensional structure.

## Interpretation safeguards

Do not transfer synthetic cutoffs, clusters, factor counts, loadings, or fit values to the real study. Factor labels should be assigned only after qualified reviewers inspect secure item content and consider the intended curriculum. Multiple reviewers should document rationale and disagreements.


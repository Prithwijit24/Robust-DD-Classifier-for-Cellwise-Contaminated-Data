# Robust DD-Classifier for Cellwise Contaminated Data

A study of **robust classification using DD-plots (Depth-vs-Depth plots)** under *cellwise* data contamination, implemented in R with Python (`scikit-learn`) invoked via `reticulate`. The project compares classical and robust location/scatter estimators as the basis for depth-based classification, across multiple data-generating distributions and one-class, two-class, and multi-class settings.

## Background

Real-world data often contains **cellwise contamination** — individual entries (cells) corrupted rather than whole rows/observations — which classical estimators (sample mean, sample covariance) handle poorly, even when only a small fraction of cells are affected. This project builds classifiers on **DD-plots**: each observation is mapped to a pair (or vector) of *statistical depth* values with respect to each class, and classification is performed in this depth space rather than the original feature space.

The core question explored here: **how much does the choice of location/scatter estimator affect classification accuracy under cellwise contamination?** Three estimators are compared against the standard (non-robust) approach:

- **Original** — classical sample mean and covariance
- **cellMCD** — cellwise Minimum Covariance Determinant (`cellWise` package)
- **2SGS** — Two-Step Generalized S-estimator (`GSE` package)
- **DI** — Detection-Imputation estimator (`GSE` package)

## Methodology

1. **Distance/depth computation** — for each observation, compute Mahalanobis distance and Mahalanobis depth `1 / (1 + sqrt(distance))` with respect to each class, using each of the four estimators above.
2. **DD-plot construction** — plot each observation's depth/distance pair with respect to both classes, producing a 2D representation regardless of original dimensionality.
3. **Classification in DD-space** — fit classifiers on the depth/distance coordinates:
   - LDA, QDA (closed-form and robust variants using estimated `mu`/`Sigma`)
   - KNN, Random Forest, SVM (linear, RBF, polynomial kernels) — via `scikit-learn`, hyperparameters tuned with grid search + k-fold CV
4. **Polynomial DD-boundaries** — several scripts fit polynomial separating curves directly in DD-space as an alternative classification rule to the ML models above.
5. **Simulation study** — the pipeline is repeated over `r` Monte Carlo replications; mean misclassification rate and standard deviation are reported per method/estimator combination, exported as a LaTeX table (`xtable`).

## Repository Contents

| File | Description |
|---|---|
| `Project_code.R` | Core pipeline: data preparation, distance/depth computation across all four estimators, classifier training (LDA/QDA/KNN/RF/SVM via `reticulate` + `scikit-learn`), and the Monte Carlo simulation driver (`Summary()`) |
| `generatet.R` | Generates synthetic data from a (contaminated) multivariate t-distribution for the simulation study |
| `multiclass_source.R` | Shared helper functions for the multi-class extension of the classifier |
| `Normal_One_Class.R` / `Normal_TwoClass.R` | Simulation scenarios under multivariate Normal data — one-class and two-class settings |
| `t_One_Class.R` / `t_Two_Class.R` | Simulation scenarios under multivariate t-distributed (heavy-tailed) data |
| `Project_Cauchy.R` | Simulation scenario under Cauchy-distributed data |
| `Project_L.R` / `Project_Rectified.R` | Alternative depth/link-function variants of the classifier |
| `Project_t.R` | t-distribution–specific classification pipeline |
| `DD_Poly_N1_MultiClass.R` | Polynomial DD-plot boundary classifier, multi-class, Normal data |
| `DD_polynomial_N2.R` | Polynomial DD-boundary classifier under Normal data (alternate configuration) |
| `DD_polynomial_SN.R` | Polynomial DD-boundary classifier under Skew-Normal data |
| `DD_polynomial_t2.R` / `DD_polynomial_t51.R` | Polynomial DD-boundary classifiers under t-distributed data (varying degrees of freedom) |
| `Robust_DD_Classifier_Under_Cellwise_Contamination.pdf` | Full project write-up: theoretical background, methodology, and simulation results |

## Requirements

**R packages:**
```r
install.packages(c(
  "cellWise", "ggplot2", "robustbase", "lattice",
  "GSE", "mvtnorm", "parallel", "foreach", "doParallel",
  "tictoc", "beepr", "RPushbullet", "xtable", "reticulate"
))
```

**Python environment** (accessed from R via `reticulate`):
```bash
pip install numpy pandas scipy matplotlib scikit-learn hummingbird-ml
```

The scripts pin a specific Python interpreter path (`use_python("/usr/bin/python3.10", required = TRUE)`) — update this to match your local Python installation before running.

## Usage

Clone the repository and run a scenario script in R or RStudio:

```bash
git clone https://github.com/Prithwijit24/Robust-DD-Classifier-for-Cellwise-Contaminated-Data.git
cd Robust-DD-Classifier-for-Cellwise-Contaminated-Data
```

```r
# Two-class simulation under Normal data
source("Normal_TwoClass.R")

# Two-class simulation under heavy-tailed (t) data
source("t_Two_Class.R")

# Polynomial DD-boundary classifier, multi-class, Normal data
source("DD_Poly_N1_MultiClass.R")
```

Each scenario script sources `Project_code.R` (and `generatet.R` / `multiclass_source.R` where relevant), sets up the data-generating parameters, and calls the simulation driver to produce mean misclassification rates and standard deviations across estimators and classifiers.

For the full theoretical treatment and simulation results, see [`Robust_DD_Classifier_Under_Cellwise_Contamination.pdf`](Robust_DD_Classifier_Under_Cellwise_Contamination.pdf).

## Key Takeaways

- Under cellwise contamination, classifiers built on **robust depth estimates (cellMCD, 2SGS, DI)** consistently outperform the classical (Original) estimator, with the gap widening as contamination increases.
- DD-plot–based classification remains effective **regardless of original data dimensionality**, since classification always happens in a reduced 2D depth space.
- Performance is compared consistently across **Normal, t (heavy-tailed), Cauchy, and Skew-Normal** data-generating distributions to assess robustness beyond the Gaussian case.

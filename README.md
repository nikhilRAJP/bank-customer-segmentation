# Bank Customer Segmentation Using Machine Learning

## Project Overview

This project uses a public bank customer dataset to investigate whether unsupervised machine learning can identify meaningful customer segments for exploratory marketing and retention analysis.

The project applies data preprocessing, feature engineering, standardization, and K-Means clustering to group customers with similar account characteristics. The resulting segments are profiled using customer attributes, geographical composition, and observed historical churn.

This is an exploratory analysis. The clusters do not predict future churn or prove that a particular marketing campaign will improve retention. Instead, they generate hypotheses for retention campaigns, customer engagement, cross-selling, and further experimentation.

## Business Objective

The objectives of this project are to:

- Identify groups of customers with similar account characteristics.
- Understand how balance, tenure, product ownership, credit-card ownership, and activity differ across segments.
- Compare observed historical churn rates across the resulting clusters.
- Generate hypotheses for retention and customer-engagement campaigns.
- Demonstrate an end-to-end unsupervised machine-learning workflow.

## Dataset Information

- **Dataset name:** Bank Customer Churn Dataset
- **Source:** [Microsoft Fabric - Bank Customer Churn tutorial](https://learn.microsoft.com/en-us/fabric/data-science/customer-churn)
- **Local file:** `Bank_Churn.csv`
- **License:** A dataset-specific license is not stated on the referenced source page. The data is used here for educational analysis. Verify the original distribution terms before redistributing the CSV.
- **Shape:** 10,000 rows and 13 columns
- **Unit of observation:** One row represents one bank customer.
- **Target-like field:** `Exited` records whether a customer historically left the bank. It is excluded from clustering and used only for post-clustering analysis.

> **Data attribution note:** This repository uses a commonly available educational bank-churn dataset. It does not contain data collected from a personal client engagement.

### Data Dictionary

| Column | Type | Description | Modeling role |
|---|---|---|---|
| `CustomerId` | Integer | Unique customer identifier | Excluded from clustering |
| `Surname` | Text | Customer surname | Excluded from clustering |
| `CreditScore` | Integer | Customer credit score | Evaluated, then excluded from the final pruned model |
| `Geography` | Category | Customer country: France, Germany, or Spain | Used for profiling; excluded from the final clustering model |
| `Gender` | Category | Gender recorded in the source dataset | Evaluated, then excluded from the final pruned model |
| `Age` | Integer | Customer age in years | Clustering feature |
| `Tenure` | Integer | Number of years the customer has been with the bank | Clustering feature |
| `Balance` | Float | Customer account balance | Clustering feature |
| `NumOfProducts` | Integer | Number of bank products used by the customer | Clustering feature |
| `HasCrCard` | Binary | Whether the customer has a credit card | Clustering feature |
| `IsActiveMember` | Binary | Whether the customer is recorded as an active member | Clustering feature |
| `EstimatedSalary` | Float | Estimated customer salary | Evaluated, then excluded from the final pruned model |
| `Exited` | Binary | Whether the customer historically left the bank | Excluded from clustering; used for post-clustering analysis |

## Project Workflow

1. Load and inspect the dataset.
2. Review data types, missing values, duplicates, and summary statistics.
3. Exclude identifiers and the historical churn field from clustering.
4. Encode categorical variables.
5. Engineer a `ProductsPerYear` feature for exploratory comparison.
6. Standardize the model features using `StandardScaler`.
7. Train K-Means models across a range of cluster counts.
8. Evaluate candidate models using inertia, silhouette score, Davies-Bouldin index, and Calinski-Harabasz index.
9. Compare the original feature set, the `ProductsPerYear` variant, a pruned behavioral/account feature set, and K-Prototypes for mixed data.
10. Select and profile the feature-pruned four-cluster K-Means model.
11. Compare cluster churn rates with 95% Wilson confidence intervals.
12. Test the cluster/churn association using Chi-square and bias-corrected Cramér's V.
13. Build a separate held-out Random Forest churn-prediction baseline.
14. Generate testable business hypotheses for each customer segment.

## Model Selection

The final segmentation uses **feature-pruned K-Means with `k=4`**.

In the initial feature-engineered comparison, `k=2` achieved a better silhouette score than `k=4`:

| Number of clusters | Approximate silhouette score |
|---:|---:|
| 2 | 0.151 |
| 4 | 0.112 |

The four-cluster solution was retained for exploratory business interpretation because it produced more detailed and interpretable customer profiles. Subsequent feature pruning increased the final `k=4` silhouette score to **0.1853**.

The relatively low silhouette score indicates considerable overlap between customers in different clusters. Therefore, the four segments should be interpreted as exploratory personas rather than naturally separated or definitive customer groups.

Additional diagnostics include a two-dimensional PCA projection, a cluster-size comparison, and bootstrap stability analysis. Across 25 bootstrap fits, the four-cluster solution achieved a mean adjusted Rand index of approximately **0.852**, indicating reasonably reproducible assignments despite weak geometric separation. The first two PCA components explain approximately **31.2%** of the standardized feature variance, so the PCA chart is used only as a partial visual diagnostic.

## Feature and Algorithm Comparison

Three feature and algorithm strategies are compared:

| Strategy | Four-cluster silhouette | Interpretation |
|---|---:|---|
| Original geography-excluded features | 0.1039 | Weak separation |
| Original features plus `ProductsPerYear` | 0.1117 | Small improvement, with duplicated tenure/product information |
| Pruned account and behavioral features | 0.1853 | Better separation, although clusters still overlap |

`ProductsPerYear` is strongly negatively correlated with tenure and reuses product-count information. It is therefore treated as an optional exploratory feature rather than an automatically superior input.

K-Prototypes is also included as a mixed-data alternative. It applies numeric distance to standardized continuous features and matching dissimilarity to categorical features. This is more theoretically appropriate than treating one-hot encoded categories as ordinary Euclidean coordinates. K-Prototypes cost and K-Means inertia or silhouette are not directly comparable, so the mixed-data solution is evaluated through stability, cluster balance, profile interpretability, and business usefulness.

## Final Customer Segments

| Cluster | Customers | Profile | Observed historical churn |
|---:|---:|---|---:|
| 0 | 2,475 | Active credit-card customers | 15.52% |
| 1 | 2,431 | Inactive credit-card customers | 32.13% |
| 2 | 2,195 | Low-balance customers with more products | 13.39% |
| 3 | 2,899 | Customers without a credit card | 19.94% |

The overall historical churn rate in the dataset is **20.37%**.

Cluster 1 contains customers with the highest observed historical churn, while Cluster 2 contains customers with the lowest observed historical churn. These differences describe historical outcomes only; they do not represent predicted churn probabilities.

## Statistical Churn Validation

| Cluster | Historical churn | 95% Wilson confidence interval | Difference from baseline |
|---:|---:|---:|---:|
| 0 | 15.52% | 14.14%-16.99% | -4.85 percentage points |
| 1 | 32.13% | 30.30%-34.01% | +11.76 percentage points |
| 2 | 13.39% | 12.03%-14.88% | -6.98 percentage points |
| 3 | 19.94% | 18.52%-21.43% | -0.43 percentage points |

The Chi-square test rejects independence between final cluster membership and historical churn: **χ²(3) = 309.30, p = 9.66 × 10⁻⁶⁷**. Bias-corrected **Cramér's V = 0.175**, which indicates a small-to-moderate association rather than strong predictive power. The large sample makes even limited relationships statistically significant, so effect size and confidence intervals are more informative than the p-value alone.

## Separate Supervised Churn Baseline

The notebook also trains a Random Forest specifically to predict `Exited`, using a stratified 80/20 train/test split. This is a distinct supervised task and is not evidence that the unsupervised clusters are predictive.

| Held-out metric | Score |
|---|---:|
| ROC-AUC | 0.8561 |
| Precision | 0.6933 |
| Recall | 0.5332 |
| F1 | 0.6028 |

This is an untuned single-split benchmark, not a production model. It still requires cross-validation, temporal validation, calibration, threshold selection, and fairness review.

## Campaign Hypotheses & Experimentation Design

| Cluster | Segment name & profile | Proposed action/campaign | Rationale | Primary success metric | Experiment design |
|---:|---|---|---|---|---|
| 0 | **Engaged Cardholders / Below-Baseline Churn** — Active credit-card customers; 15.52% observed historical churn. | Offer a personalized loyalty benefit or one relevant complementary product based on existing holdings. | This segment is already active, so a focused value-expansion campaign is more appropriate than broad retention outreach. | **90-day incremental product-conversion rate** | Randomly assign eligible Cluster 0 customers to the personalized offer or business-as-usual control. Compare intention-to-treat conversion after 90 days and monitor opt-outs and complaints as guardrails. |
| 1 | **Inactive Cardholders / Highest Observed Historical Churn** — Inactive credit-card customers; 32.13% observed historical churn. | Run a re-engagement and retention campaign combining personalized activity reminders, a channel-relevant service message, and a time-limited usage incentive. | Inactivity is the clearest distinguishing trait, and the segment has the highest observed historical churn; the campaign should test whether renewed engagement precedes improved retention. | **90-day retention rate** | Randomly split eligible customers into treatment and business-as-usual control groups, stratified by balance and product count. Measure 90-day retention as the primary outcome and card reactivation as a secondary diagnostic metric. |
| 2 | **Multi-Product, Low-Balance Customers / Lowest Observed Historical Churn** — More products, substantially lower balances; 13.39% observed historical churn. | Test a service-and-loyalty campaign that highlights existing product benefits rather than aggressive cross-selling. | These customers already hold more products and have the lowest observed historical churn, so the objective is to strengthen useful engagement without creating contact fatigue. | **90-day active-product usage rate** | Randomly assign customers to benefit education or no additional communication. Compare active usage after 90 days while treating opt-outs, complaints, and product closures as guardrails. |
| 3 | **Non-Card Customers / Near-Baseline Churn** — No credit card; 19.94% observed historical churn. | Present eligible customers with a targeted entry-level credit-card offer and simple digital onboarding. | The missing credit-card relationship creates a specific, measurable product-adoption opportunity; eligibility and suitability checks must precede marketing. | **60-day card activation rate** | Among pre-qualified customers, randomize the offer versus no offer and compare activation within 60 days. Track approval rate, sustained usage, delinquency, complaints, and opt-outs as guardrails. |

These are testable hypotheses, not proven treatments. Before launch, define eligibility rules, perform a power calculation, pre-register one primary metric and experiment duration, keep assignment stable, and evaluate intention-to-treat results. Historical churn differences establish association only; randomized control groups are required to estimate campaign impact.

## Tools and Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- kmodes
- Matplotlib
- Seaborn
- Jupyter Notebook

## Repository Files

```text
bank-customer-segmentation-ml/
|-- Bank_Customer_Segmentation.ipynb
|-- Bank_Churn.csv
|-- check_encoding.py
|-- requirements.txt
|-- README.md
```

## How to Run the Project

1. Clone the repository and open a terminal in the project directory.
2. Create the dedicated Conda environment:

```bash
conda create --name bank-customer-segmentation python=3.12 pip -y
```

3. Activate the environment:

```bash
conda activate bank-customer-segmentation
```

4. Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

5. Optionally register the environment as a named Jupyter kernel:

```bash
python -m ipykernel install --user --name bank-customer-segmentation --display-name "Python (bank-customer-segmentation)"
```

6. Start Jupyter Notebook:

```bash
jupyter notebook
```

7. Open `Bank_Customer_Segmentation.ipynb`.
8. Select the `Python (bank-customer-segmentation)` kernel.
9. Restart the kernel and run all cells from top to bottom.

### Optional encoding check

Check the CSV and notebook for suspicious encoding markers:

```bash
python check_encoding.py
```

Repair recoverable mojibake after automatically creating backup files:

```bash
python check_encoding.py --fix
```

The Unicode replacement character `U+FFFD` cannot be repaired reliably because the original character has already been lost. The script reports those locations for manual correction.

## Limitations

- K-Means assumes Euclidean distance and approximately spherical clusters.
- The dataset contains continuous, binary, and categorical variables, which may not be represented equally well by K-Means.
- The final silhouette score indicates weak cluster separation.
- `ProductsPerYear` is derived from tenure and product count and may overemphasize information already represented by those variables.
- Historical churn differences do not establish predictive power or causation.
- The proposed campaigns have not been experimentally tested.
- The dataset does not contain transaction histories, campaign responses, customer profitability, or detailed behavioral activity.
- Gender categories are limited to the values present in the source dataset.
- Cluster numbers are arbitrary identifiers and do not represent rankings.

## Future Improvements

- Compare K-Prototypes with Gower-distance clustering.
- Compare the PCA diagnostic with a non-linear projection such as UMAP.
- Investigate stability under alternative feature sets and preprocessing choices.
- Strengthen the supervised benchmark with cross-validation, calibration, threshold tuning, temporal validation, and fairness analysis.
- Validate campaign hypotheses through controlled experiments.

## Conclusion

This project demonstrates how unsupervised machine learning can be used to create exploratory customer profiles from banking data.

The analysis identified four interpretable customer segments, but the low silhouette score indicates that the groups overlap substantially. The statistically significant churn association has a small-to-moderate effect size, so the segments should be treated as a starting point for analysis and campaign experimentation rather than a churn-prediction system.

The separate Random Forest baseline demonstrates the distinct supervised prediction task while preserving a clear boundary between descriptive segmentation, historical association, and future churn prediction.

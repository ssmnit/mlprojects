# 06. Random Forest — Telecom & OTT Subscription Churn

> **How Bagging, Feature Subsampling, and Out-of-Bag (OOB) validation beat a single Decision Tree.**  
> Part of **CodeCraft Academy (`@learncodecraft`)** — [Live Notes & Reels Website](https://ssmnit.github.io/codecraft-academy/) | [Back to Classification Index](../README.md)

---

## 1. Real-World Problem & Intuition

Retaining an existing telecom or OTT subscriber is 5x cheaper than acquiring a new one. A single Decision Tree trained on customer tenure, monthly bill, support tickets, and watch hours suffers from **high variance** (unstable predictions). **Random Forest** trains 150 diverse trees on random bootstrap samples and random feature subsets, then averages their votes for a much more accurate and stable model.

---

## 2. Dataset Overview (`data.csv`)

This folder includes a clean, self-contained dataset (`data.csv`) with **800 rows** so you can run the code immediately with zero download errors.

### Feature Schema
| Column | Type / Range | Description |
|---|---|---|
| `tenure_months` | Int (1 - 59) | Months since customer subscribed |
| `monthly_bill_inr` | Int (199 - 1499) | Monthly plan cost in INR |
| `support_tickets` | Int (0 - 7) | Customer complaints raised in last 3 months |
| `weekly_watch_hrs` | Float (0.5 - 28.0) | Average weekly engagement hours |
| `auto_pay` | Binary (`0` / `1`) | `1` = Auto-renewal enabled |
| `plan_changes` | Int (0 - 3) | Number of plan downgrades/switches |
| `churned` *(Target)* | Binary (`0` / `1`) | `1` = Cancelled subscription, `0` = Retained |

### Sample Rows (First 5 Records)
| tenure_months | monthly_bill_inr | support_tickets | weekly_watch_hrs | auto_pay | plan_changes | churned |
| --- | --- | --- | --- | --- | --- | --- |
| 35.0 | 1212.0 | 4.0 | 5.2 | 1.0 | 1.0 | 1.0 |
| 57.0 | 474.0 | 0.0 | 26.5 | 1.0 | 2.0 | 0.0 |
| 49.0 | 935.0 | 0.0 | 15.6 | 1.0 | 3.0 | 0.0 |
| 46.0 | 1390.0 | 3.0 | 10.6 | 0.0 | 0.0 | 0.0 |
| 47.0 | 1043.0 | 5.0 | 6.0 | 0.0 | 1.0 | 1.0 |

---

## 3. Core Math & Equations

1. **Bootstrap Sampling (Bagging):** Each tree $t \in \{1, \dots, B\}$ trains on $N$ rows sampled *with replacement*. The probability a specific row is left out (**Out-of-Bag / OOB**) is:

$$
P(\text{OOB}) = \left(1 - \frac{1}{N}\right)^N \approx \frac{1}{e} \approx 36.8\%
$$

2. **Random Feature Subsampling:** At every split, each tree only checks $m \approx \sqrt{p}$ random features (for classification), which **decorrelates** the trees.

3. **Ensemble Majority Vote & Variance Reduction:** If $B$ trees have variance $\sigma^2$ and pairwise correlation $\rho$, the ensemble variance drops to:

$$
\text{Var}\left(\bar{f}\right) = \rho \sigma^2 + \frac{1 - \rho}{B} \sigma^2
$$

---

## 4. Code Walkthrough (`train.py` & `notebook.ipynb`)

- **Step 1 — Single Tree Baseline:** Trains one unpruned `DecisionTreeClassifier` to establish the high-variance baseline.
- **Step 2 — Bagging & OOB Sweep:** Trains `RandomForestClassifier(..., oob_score=True)` across `n_estimators = [5, 15, 30, 60, 100, 150, 200]` to show how accuracy stabilizes as more trees vote together.
- **Step 3 — Feature Importance:** Ranks the top churn drivers (`support_tickets`, `tenure_months`, `weekly_watch_hrs`, etc.) using Mean Decrease in Impurity.
- **Step 4 — Visuals:** Saves `plots/random_forest_bagging.png` comparing Single Tree vs. Random Forest Test & OOB accuracy.

---

## 5. Verified Results & Visual Plots

| Metric | Value |
|---|---|
| Dataset Size | **800 subscribers** |
| Single Decision Tree Test Accuracy | **60.00%** |
| Random Forest (`150` trees) Test Accuracy | **75.00%** (**+15.0%** gain!) |
| Out-of-Bag (OOB) Free Validation Score | **72.66%** |
| Random Forest F1 / ROC-AUC | **0.672** / **0.823** |

![Random Forest Bagging vs Single Tree](plots/random_forest_bagging.png)

---

## 6. Top 3 ML Interview Trap Questions

<details>
<summary><strong>Q1. What is the difference between Bagging and Random Forest?</strong></summary>

Standard Bagging samples **rows** (bootstrap) but considers *all* features at every split — so one dominant feature makes every tree look similar. Random Forest also samples a **random subset of features** (`max_features='sqrt'`) at each split to decorrelate trees.
</details>

<details>
<summary><strong>Q2. What is Out-of-Bag (OOB) score?</strong></summary>

Each bootstrap sample leaves out ~36.8% of training rows. Predicting each row using only the trees that never saw it gives a free, built-in cross-validation estimate without needing a separate validation split.
</details>

<details>
<summary><strong>Q3. Does increasing `n_estimators` (more trees) cause Random Forest to overfit?</strong></summary>

**No.** Adding more trees only reduces variance until the error plateaus — it never increases overfitting (though it increases training time and memory).
</details>

---

## 7. How to Run Locally or in Google Colab

```bash
# 1. Install dependencies (from repo root)
pip install -r ../../requirements.txt

# 2. Run the training & visualization script
python train.py
```

Or open [`notebook.ipynb`](notebook.ipynb) directly in **Jupyter Notebook / VS Code / Google Colab** to experiment cell by cell.

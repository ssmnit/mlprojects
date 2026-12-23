# 07. Boosting (AdaBoost & Gradient Boosting) — Credit Default Risk

> **How sequential error-correction reduces bias, and comparing AdaBoost, Gradient Boosting, and HistGradientBoosting.**  
> Part of **CodeCraft Academy (`@learncodecraft`)** — [Live Notes & Reels Website](https://ssmnit.github.io/codecraft-academy/) | [Back to Classification Index](../README.md)

---

## 1. Real-World Problem & Intuition

Banks evaluate credit default risk using complex interactions — for example, high credit utilization combined with recent late payments is far riskier than either factor alone. Unlike Random Forest (parallel trees reducing variance), **Boosting** builds shallow trees **sequentially**, where every new tree focuses specifically on fixing the mistakes made by all previous trees (reducing bias).

---

## 2. Dataset Overview (`data.csv`)

This folder includes a clean, self-contained dataset (`data.csv`) with **900 rows** so you can run the code immediately with zero download errors.

### Feature Schema
| Column | Type / Range | Description |
|---|---|---|
| `age` | Int (21 - 61) | Applicant's age in years |
| `annual_income_lakh` | Float (2.5 - 32.0) | Annual income in Lakhs INR |
| `credit_utilization` | Float (0.05 - 0.98) | Fraction of credit limit currently used |
| `late_payments_12m` | Int (0 - 5) | Number of missed/late EMI payments in past 12 months |
| `existing_loans` | Int (0 - 4) | Number of active loans |
| `savings_ratio` | Float (0.02 - 0.45) | Fraction of income saved monthly |
| `defaulted` *(Target)* | Binary (`0` / `1`) | `1` = Defaulted on credit, `0` = Repaid on time |

### Sample Rows (First 5 Records)
| age | annual_income_lakh | credit_utilization | late_payments_12m | existing_loans | savings_ratio | defaulted |
| --- | --- | --- | --- | --- | --- | --- |
| 35.0 | 7.06 | 0.66 | 2.0 | 1.0 | 0.23 | 0.0 |
| 30.0 | 22.47 | 0.16 | 3.0 | 4.0 | 0.37 | 0.0 |
| 48.0 | 6.16 | 0.93 | 3.0 | 4.0 | 0.34 | 1.0 |
| 22.0 | 16.64 | 0.66 | 5.0 | 4.0 | 0.35 | 1.0 |
| 53.0 | 13.91 | 0.86 | 2.0 | 4.0 | 0.2 | 0.0 |

---

## 3. Core Math & Equations

1. **Additive Sequential Model:** Boosting builds a strong classifier $F_M(\mathbf{x})$ as a weighted sum of $M$ weak learners $h_m(\mathbf{x})$:

$$
F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta \, h_m(\mathbf{x})
$$

*(where $\eta$ is the **learning rate** / shrinkage parameter controlling each tree's step size).*

2. **Gradient Boosting Pseudo-Residuals:** At stage $m$, the new shallow tree $h_m$ is trained to predict the negative gradient of the loss function $\mathcal{L}$:

$$
r_{im} = -\left[ \frac{\partial \mathcal{L}(y_i, F(\mathbf{x}_i))}{\partial F(\mathbf{x}_i)} \right]_{F = F_{m-1}}
$$

3. **AdaBoost Sample Re-Weighting:** Misclassified rows receive exponentially higher weight $\alpha_m = \frac{1}{2}\ln\left(\frac{1 - \epsilon_m}{\epsilon_m}\right)$ so the next stump focuses harder on them.

---

## 4. Code Walkthrough (`train.py` & `notebook.ipynb`)

- **Step 1 — Three Boosting Families:** Trains `AdaBoostClassifier`, `GradientBoostingClassifier`, and `HistGradientBoostingClassifier` (scikit-learn's fast LightGBM/XGBoost-style histogram booster) on the same split.
- **Step 2 — Staged Learning Curve (`staged_predict_proba`):** Tracks Train and Test ROC-AUC after every single tree from stage `1` to `150` to visualize sequential learning and detect when boosting starts to overfit.
- **Step 3 — Visuals:** Saves `plots/boosting_comparison.png` showing the staged AUC curve and side-by-side ROC-AUC bar chart.

---

## 5. Verified Results & Visual Plots

| Model | Test Accuracy | Test ROC-AUC |
|---|---|---|
| **AdaBoost** (`100` stumps) | **79.44%** | **0.844** |
| **Gradient Boosting** (`150` trees, `lr=0.05`) | **74.44%** (F1 = **0.582**) | **0.812** |
| **HistGradientBoosting** (Fast Histogram) | **77.22%** | **0.814** |

![Boosting Staged Curve and Model Comparison](plots/boosting_comparison.png)

---

## 6. Top 3 ML Interview Trap Questions

<details>
<summary><strong>Q1. Bagging (Random Forest) vs. Boosting (Gradient Boosting / XGBoost) — what is the core difference?</strong></summary>

**Bagging** trains deep trees **in parallel** on bootstrap samples to **reduce variance**. **Boosting** trains shallow trees **sequentially**, each correcting prior errors, primarily to **reduce bias**.
</details>

<details>
<summary><strong>Q2. Unlike Random Forest, can Boosting overfit if you keep adding too many trees?</strong></summary>

**Yes!** Because each new tree fits the remaining residual errors, too many boosting stages eventually fit training noise. Control it with a smaller `learning_rate`, shallow `max_depth` (3–5), and **Early Stopping**.
</details>

<details>
<summary><strong>Q3. How is AdaBoost different from Gradient Boosting?</strong></summary>

AdaBoost increases the **weights of misclassified rows** for the next stump. Gradient Boosting keeps row weights equal and trains each new tree to predict the **negative gradient (pseudo-residuals)** of any differentiable loss function.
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

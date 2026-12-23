# 01. Logistic Regression — Campus Placement Shortlisting

> **Predicting whether a student gets shortlisted using probabilities, log-odds, and custom decision thresholds.**  
> Part of **CodeCraft Academy (`@learncodecraft`)** — [Live Notes & Reels Website](https://ssmnit.github.io/codecraft-academy/) | [Back to Classification Index](../README.md)

---

## 1. Real-World Problem & Intuition

Every placement season, recruiters review hundreds of student profiles based on CGPA, DSA score, internships, projects, and communication skills. Instead of guessing Yes or No directly with a straight line (which Linear Regression cannot bound between 0 and 1), **Logistic Regression** calculates a clean **probability between 0 and 1** (for example, `0.82` = 82% chance of getting placed) and converts it into a final decision.

---

## 2. Dataset Overview (`data.csv`)

This folder includes a clean, self-contained dataset (`data.csv`) with **600 rows** so you can run the code immediately with zero download errors.

### Feature Schema
| Column | Type / Range | Description |
|---|---|---|
| `cgpa` | Float (5.2 - 9.8) | Student's cumulative grade point average |
| `dsa_score` | Float (10 - 100) | Coding / Data Structures & Algorithms test score |
| `internships` | Int (0 - 3) | Number of completed internships |
| `projects` | Int (1 - 5) | Number of portfolio projects built |
| `communication_score` | Float (4.0 - 10.0) | Mock interview communication rating |
| `placed` *(Target)* | Binary (`0` / `1`) | `1` = Placed, `0` = Not Placed |

### Sample Rows (First 5 Records)
| cgpa | dsa_score | internships | projects | communication_score | placed |
| --- | --- | --- | --- | --- | --- |
| 8.76 | 84.5 | 0.0 | 1.0 | 5.4 | 1.0 |
| 7.22 | 57.5 | 1.0 | 4.0 | 9.0 | 1.0 |
| 9.15 | 68.5 | 3.0 | 2.0 | 7.3 | 1.0 |
| 8.41 | 18.6 | 1.0 | 5.0 | 8.6 | 0.0 |
| 5.63 | 41.2 | 0.0 | 4.0 | 6.8 | 0.0 |

---

## 3. Core Math & Equations

1. **Linear Score ($z$):** First, the model computes a weighted sum of all input features:

$$
z = w_1 x_1 + w_2 x_2 + \dots + w_n x_n + b = \mathbf{w}^T \mathbf{x} + b
$$

2. **Sigmoid Function:** Next, it squeezes $z$ (which can be any number from $-\infty$ to $+\infty$) into a valid probability between $0$ and $1$:

$$
\hat{p} = \sigma(z) = \frac{1}{1 + e^{-z}}
$$

3. **Log-Odds (Logit):** Rearranging the sigmoid shows why the model is linear in log-odds:

$$
\ln\left(\frac{\hat{p}}{1 - \hat{p}}\right) = \mathbf{w}^T \mathbf{x} + b
$$

4. **Binary Cross-Entropy (Log Loss):** During training, the model minimizes Log Loss (never MSE, because MSE is non-convex with sigmoid):

$$
\mathcal{L} = -\frac{1}{m} \sum_{i=1}^{m} \left[ y_i \ln(\hat{p}_i) + (1 - y_i) \ln(1 - \hat{p}_i) \right]
$$

5. **Decision Rule with Custom Threshold ($\tau$):**

$$
\hat{y} = \begin{cases} 1 & \text{if } \hat{p} \ge \tau \\ 0 & \text{if } \hat{p} < \tau \end{cases}
$$

---

## 4. Code Walkthrough (`train.py` & `notebook.ipynb`)

- **Step 1 — Stratified Split (`train_test_split(..., stratify=y)`):** Splits the 600 student records into 80% training and 20% testing while keeping the exact same placement ratio in both sets.
- **Step 2 — Scaling + Model Pipeline (`Pipeline`):** Wraps `StandardScaler()` and `LogisticRegression(C=1.0)` together so scaling statistics are learned *only* from training data (preventing data leakage) and all feature weights $w_i$ become directly comparable.
- **Step 3 — Probability Prediction (`predict_proba`):** Extracts the probability of class `1` ($\hat{p}$) rather than only hard labels.
- **Step 4 — Threshold Tuning Loop:** Sweeps thresholds from `0.20` to `0.80` to show how lowering $	au$ increases Recall while raising $	au$ increases Precision.
- **Step 5 — Visualizations:** Saves `plots/sigmoid_and_threshold.png` (S-curve + Precision/Recall/F1 trade-off) and `plots/feature_weights.png` (which skills boost placement odds most).

---

## 5. Verified Results & Visual Plots

| Metric | Value |
|---|---|
| Dataset Size | **600 students** (84.5% placed) |
| Test Accuracy (Threshold = 0.50) | **85.00%** |
| Precision / Recall / F1 | **0.867** / **0.970** / **0.916** |
| ROC-AUC / Log Loss | **0.830** / **0.341** |
| Best F1 Threshold | **$\tau = 0.34$** (F1 = **0.926**) |

![Sigmoid Curve and Threshold Tuning](plots/sigmoid_and_threshold.png)

![Feature Weights Impact](plots/feature_weights.png)

---

## 6. Top 3 ML Interview Trap Questions

<details>
<summary><strong>Q1. Why can't we use Mean Squared Error (MSE) as the loss function for Logistic Regression?</strong></summary>

Because passing a linear score through the non-linear Sigmoid function makes the MSE loss surface **non-convex** with many local minima. Gradient Descent can get stuck. Binary Cross-Entropy (Log Loss) is **convex**, guaranteeing a single global minimum.
</details>

<details>
<summary><strong>Q2. Why is Logistic Regression called 'Regression' if it solves Classification?</strong></summary>

Because under the hood it fits a linear regression equation to predict the continuous **log-odds** $\ln(\hat{p}/(1-\hat{p}))$, and then applies the Sigmoid function + threshold to output a class label.
</details>

<details>
<summary><strong>Q3. What does the hyperparameter `C` do in scikit-learn's `LogisticRegression`?</strong></summary>

`C` is the **inverse of regularization strength** ($C = 1/\lambda$). Smaller `C` means stronger L2 penalty (smaller weights, less overfitting); larger `C` means weaker regularization.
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

# 04. Decision Tree (CART) — FinKart Loan Approval Engine

> **Gini Impurity vs. Entropy from scratch, proving tree overfitting, and fixing it with pruning.**  
> Part of **CodeCraft Academy (`@learncodecraft`)** — [Live Notes & Reels Website](https://ssmnit.github.io/codecraft-academy/) | [Back to Classification Index](../README.md)

---

## 1. Real-World Problem & Intuition

Directly connected to the **CodeCraft Academy Decision Tree Interview Reel (`@learncodecraft`)**! FinKart needs an explainable loan approval engine that checks a borrower's CIBIL score, EMI-to-income ratio, monthly income, and employment history. A **Decision Tree** splits borrowers into purer groups step by step — but if left unpruned, it memorizes 100% of training data and fails on new applicants.

---

## 2. Dataset Overview (`data.csv`)

This folder includes a clean, self-contained dataset (`data.csv`) with **700 rows** so you can run the code immediately with zero download errors.

### Feature Schema
| Column | Type / Range | Description |
|---|---|---|
| `monthly_income_k` | Float (20 - 160) | Monthly salary in thousands of INR |
| `cibil_score` | Int (520 - 860) | Credit bureau score |
| `emi_ratio` | Float (0.05 - 0.72) | Existing EMI divided by monthly income |
| `employment_years` | Float (0.5 - 15.0) | Total years of work experience |
| `loan_amount_lakh` | Float (1.0 - 25.0) | Requested loan amount in Lakhs INR |
| `loan_approved` *(Target)* | Binary (`0` / `1`) | `1` = Approved, `0` = Rejected |

### Sample Rows (First 5 Records)
| monthly_income_k | cibil_score | emi_ratio | employment_years | loan_amount_lakh | loan_approved |
| --- | --- | --- | --- | --- | --- |
| 74.8 | 651.0 | 0.49 | 5.9 | 22.1 | 0.0 |
| 27.3 | 672.0 | 0.11 | 7.5 | 21.3 | 0.0 |
| 75.3 | 669.0 | 0.58 | 11.0 | 19.3 | 0.0 |
| 39.4 | 573.0 | 0.3 | 10.8 | 10.8 | 0.0 |
| 122.3 | 598.0 | 0.21 | 3.4 | 4.4 | 0.0 |

---

## 3. Core Math & Equations

1. **Gini Impurity (CART default — fast, no log computation):**

$$
\text{Gini}(D) = 1 - \sum_{i=1}^{C} p_i^2
$$

*(For a 50/50 binary split, $\text{Gini} = 1 - (0.5^2 + 0.5^2) = 0.50$. For a pure node, $\text{Gini} = 0$.)*

2. **Shannon Entropy (ID3 / C4.5):**

$$
H(D) = -\sum_{i=1}^{C} p_i \log_2(p_i)
$$

3. **Information Gain (how much impurity drops after splitting on feature $A$):**

$$
IG(D, A) = I(D) - \sum_{v \in \text{splits}} \frac{|D_v|}{|D|} I(D_v)
$$

4. **Cost-Complexity Pruning (`ccp_alpha`):** Penalizes extra leaf nodes $|T|$ to prevent overfitting:

$$
R_{\alpha}(T) = R(T) + \alpha |T|
$$

---

## 4. Code Walkthrough (`train.py` & `notebook.ipynb`)

- **Step 1 — From-Scratch Impurity Functions:** Implements `gini_impurity()` and `entropy()` directly in NumPy so learners can verify the exact math on the root node.
- **Step 2 — Overfitting Experiment:** Trains Decision Trees for `max_depth = 1..14` plus an unlimited unpruned tree, recording both Train and Test accuracy.
- **Step 3 — Pre-Pruning Fix:** Applies the optimal `max_depth` and `min_samples_leaf=5` to stop memorizing noise.
- **Step 4 — Visuals:** Saves `plots/depth_and_importance.png` (overfitting proof + Gini feature importance) and `plots/finkart_tree_visual.png` (top 3 decision levels).

---

## 5. Verified Results & Visual Plots

| Metric | Value |
|---|---|
| Dataset Size | **700 loan applications** |
| Root Node Gini / Entropy | **0.4660** / **0.9504** |
| Unpruned Tree (Train vs. Test) | **100.00%** train vs. **87.14%** test *(Overfitting!)* |
| Pruned Tree (`max_depth=4`) | **93.57%** train vs. **92.86%** test (F1 = **0.906**) |

![Tree Depth Overfitting and Feature Importance](plots/depth_and_importance.png)

![FinKart Loan Decision Tree](plots/finkart_tree_visual.png)

---

## 6. Top 3 ML Interview Trap Questions

<details>
<summary><strong>Q1. Do Decision Trees require Feature Scaling (StandardScaler / MinMaxScaler)?</strong></summary>

**No.** Trees split using threshold comparisons (like `cibil_score <= 699.5`), which only depend on feature ordering, never Euclidean distances or gradient magnitudes.
</details>

<details>
<summary><strong>Q2. Gini Impurity vs. Entropy — which one should you pick?</strong></summary>

Both produce almost identical trees ~98% of the time. **Gini** is slightly faster because it avoids computing $\log_2$, which is why scikit-learn uses `criterion='gini'` by default.
</details>

<details>
<summary><strong>Q3. Why do unpruned Decision Trees have low bias but high variance?</strong></summary>

An unpruned tree keeps splitting until every leaf is pure, fitting training data perfectly (low bias). However, even a tiny change in training rows can change the top split and restructure the entire tree (high variance).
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

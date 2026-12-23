# 08. Classification Metrics, Imbalanced Fraud & All-7-Models Benchmark

> **Breaking the Accuracy Paradox with Precision, Recall, F1, ROC-AUC, PR-AUC, and benchmarking every classifier.**  
> Part of **CodeCraft Academy (`@learncodecraft`)** — [Live Notes & Reels Website](https://ssmnit.github.io/codecraft-academy/) | [Back to Classification Index](../README.md)

---

## 1. Real-World Problem & Intuition

In real banking fraud detection, over 90% of transactions are completely legitimate and less than 10% are fraud. A lazy **Dummy Classifier** that predicts *'No Fraud'* for every transaction scores **90.9% Accuracy** — yet catches **0% of actual frauds**! This capstone lab exposes the **Accuracy Paradox**, teaches Precision vs. Recall vs. PR-AUC, and benchmarks **all 7 Classification families** side by side on the exact same imbalanced dataset.

---

## 2. Dataset Overview (`data.csv`)

This folder includes a clean, self-contained dataset (`data.csv`) with **1500 rows** so you can run the code immediately with zero download errors.

### Feature Schema
| Column | Type / Range | Description |
|---|---|---|
| `txn_amount_inr` | Int (50 - 150,000) | Transaction amount in INR |
| `hour_of_day` | Int (0 - 23) | Hour when transaction occurred (late night = riskier) |
| `device_trust_score` | Float (0.10 - 1.00) | Device reputation score |
| `distance_from_home_km` | Float (0 - 600) | Distance from customer's usual city/home |
| `txns_last_1hr` | Int (1 - 9) | Transaction velocity in the last 60 minutes |
| `is_fraud` *(Target)* | Binary (`0` / `1`) | `1` = Fraud (~9.2%), `0` = Legit (~90.8%) |

### Sample Rows (First 5 Records)
| txn_amount_inr | hour_of_day | device_trust_score | distance_from_home_km | txns_last_1hr | is_fraud |
| --- | --- | --- | --- | --- | --- |
| 49876.0 | 13.0 | 0.74 | 4.8 | 8.0 | 0.0 |
| 2114.0 | 14.0 | 0.19 | 35.3 | 1.0 | 0.0 |
| 18300.0 | 10.0 | 0.99 | 8.2 | 4.0 | 0.0 |
| 541.0 | 10.0 | 0.26 | 25.7 | 4.0 | 0.0 |
| 4217.0 | 19.0 | 0.43 | 23.4 | 2.0 | 0.0 |

---

## 3. Core Math & Equations

1. **Accuracy (Misleading on Imbalanced Data):**

$$
\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}
$$

2. **Precision (When we flag fraud, how often are we right?):**

$$
\text{Precision} = \frac{TP}{TP + FP}
$$

3. **Recall / Sensitivity (Out of all real frauds, how many did we catch?):**

$$
\text{Recall} = \frac{TP}{TP + FN}
$$

4. **F1-Score (Harmonic Mean — punishes extreme Precision/Recall imbalance):**

$$
F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}
$$

5. **Balanced Class Weights (`class_weight='balanced'`):** Automatically scales the minority class penalty by:

$$
w_c = \frac{N}{K \cdot N_c}
$$

---

## 4. Code Walkthrough (`train.py` & `notebook.ipynb`)

- **Step 1 — Accuracy Paradox Proof:** Fits `DummyClassifier(strategy='most_frequent')` to demonstrate high accuracy with `0.00` Recall.
- **Step 2 — Class Imbalance Handling:** Applies `class_weight='balanced'` on Logistic Regression, Decision Tree, SVM, and Random Forest so missing a fraud costs much more than a false alarm.
- **Step 3 — 7-Model Benchmark Loop:** Evaluates all 7 classification algorithms on the exact same stratified test split across 6 metrics (`Accuracy`, `Precision`, `Recall`, `F1`, `ROC-AUC`, `PR-AUC`).
- **Step 4 — ROC vs. PR Curves:** Plots `plots/roc_vs_pr_curves.png` showing why **PR-AUC** reveals true minority-class performance better than ROC-AUC on skewed data.

---

## 5. Verified Results & Visual Plots

**Accuracy Paradox Proof:** `DummyClassifier` gets **90.93% Accuracy** on 1500 transactions (9.2% fraud), but **0.0% Recall** (catches 0 frauds!).

### All-7-Models Benchmark Table

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| **Logistic Reg (Balanced)** | 78.9% | 0.258 | 0.706 | 0.378 | 0.864 | 0.533 |
| **KNN (K=7)** | 92.8% | 0.733 | 0.324 | 0.449 | 0.824 | 0.431 |
| **Gaussian Naive Bayes** | 91.2% | 0.524 | 0.324 | 0.400 | 0.853 | 0.360 |
| **Decision Tree (Balanced)** | 72.5% | 0.205 | 0.706 | 0.318 | 0.734 | 0.261 |
| **SVM RBF (Balanced)** | 82.1% | 0.291 | 0.676 | 0.407 | 0.839 | 0.436 |
| **Random Forest (Balanced)** | 85.6% | 0.328 | 0.559 | 0.413 | 0.830 | 0.503 |
| **Gradient Boosting** | 92.0% | 0.600 | 0.353 | 0.444 | 0.839 | 0.510 |

![ROC vs Precision-Recall Curves](plots/roc_vs_pr_curves.png)

---

## 6. Top 3 ML Interview Trap Questions

<details>
<summary><strong>Q1. When should you optimize for Recall vs. Precision?</strong></summary>

Optimize **Recall** when missing a positive case is catastrophic (cancer screening, banking fraud). Optimize **Precision** when false alarms hurt user trust (spam filters blocking important job emails, kid-safe YouTube recommendations).
</details>

<details>
<summary><strong>Q2. Why is PR-AUC preferred over ROC-AUC on heavily imbalanced datasets?</strong></summary>

ROC-AUC uses False Positive Rate $\text{FP}/(\text{FP}+\text{TN})$. When True Negatives ($TN$) are huge (95%+), even hundreds of false alarms barely move FPR — making ROC-AUC look overly optimistic. **PR-AUC** ignores $TN$ and focuses directly on the rare positive class.
</details>

<details>
<summary><strong>Q3. Why is F1-Score the harmonic mean instead of a simple average of Precision and Recall?</strong></summary>

If Precision = `1.0` and Recall = `0.02`, a simple average gives a misleading `0.51`, whereas the harmonic mean (F1) drops sharply to `0.039`, forcing both metrics to be strong.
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

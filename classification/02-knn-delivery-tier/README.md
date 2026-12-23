# 02. K-Nearest Neighbors (KNN) — Food Delivery Speed Classifier

> **Understanding distance-based classification, choosing optimal K, and proving why Feature Scaling is mandatory.**  
> Part of **CodeCraft Academy (`@learncodecraft`)** — [Live Notes & Reels Website](https://ssmnit.github.io/codecraft-academy/) | [Back to Classification Index](../README.md)

---

## 1. Real-World Problem & Intuition

Imagine a food delivery app (like Zomato or Swiggy) trying to predict whether an incoming order will be a **Fast Delivery** (`1`) or **Delayed Delivery** (`0`) based on distance, kitchen prep time, peak hour, rider rating, and order value in INR. **KNN** finds the $K$ most similar past orders and takes a majority vote. However, because `order_value_inr` ranges from `120` to `2800` while `distance_km` is only `1` to `14`, forgetting Feature Scaling causes `order_value_inr` to completely dominate Euclidean distance and ruin accuracy!

---

## 2. Dataset Overview (`data.csv`)

This folder includes a clean, self-contained dataset (`data.csv`) with **600 rows** so you can run the code immediately with zero download errors.

### Feature Schema
| Column | Type / Range | Description |
|---|---|---|
| `distance_km` | Float (0.8 - 14.0) | Distance from restaurant to customer in km |
| `order_value_inr` | Int (120 - 2800) | Total bill amount in Indian Rupees (large scale!) |
| `kitchen_prep_min` | Float (6.0 - 35.0) | Estimated kitchen preparation time in minutes |
| `peak_hour` | Binary (`0` / `1`) | `1` = Lunch/Dinner rush hour, `0` = Normal |
| `rider_rating` | Float (3.4 - 5.0) | Assigned delivery partner rating |
| `fast_delivery` *(Target)* | Binary (`0` / `1`) | `1` = Fast Delivery, `0` = Delayed |

### Sample Rows (First 5 Records)
| distance_km | order_value_inr | kitchen_prep_min | peak_hour | rider_rating | fast_delivery |
| --- | --- | --- | --- | --- | --- |
| 13.54 | 208.0 | 14.7 | 0.0 | 4.82 | 1.0 |
| 8.7 | 2083.0 | 25.8 | 0.0 | 4.49 | 0.0 |
| 6.29 | 2192.0 | 27.5 | 1.0 | 4.83 | 1.0 |
| 8.58 | 300.0 | 15.6 | 1.0 | 3.65 | 1.0 |
| 1.62 | 581.0 | 30.0 | 0.0 | 4.92 | 1.0 |

---

## 3. Core Math & Equations

1. **Euclidean Distance ($L_2$ norm — default in KNN):**

$$
d_{\text{Euclidean}}(\mathbf{x}, \mathbf{q}) = \sqrt{\sum_{j=1}^{n} (x_j - q_j)^2}
$$

2. **Manhattan Distance ($L_1$ norm — useful in grid/high-dimensional spaces):**

$$
d_{\text{Manhattan}}(\mathbf{x}, \mathbf{q}) = \sum_{j=1}^{n} |x_j - q_j|
$$

3. **Standardization (Z-Score Scaling — mandatory before KNN):**

$$
x_{\text{scaled}} = \frac{x - \mu}{\sigma}
$$

4. **Majority Vote Classification Rule:** Given the set $\mathcal{N}_K(\mathbf{q})$ of the $K$ closest training points to query $\mathbf{q}$:

$$
\hat{y} = \arg\max_{c} \sum_{i \in \mathcal{N}_K(\mathbf{q})} \mathbb{I}(y_i = c)
$$

---

## 4. Code Walkthrough (`train.py` & `notebook.ipynb`)

- **Step 1 — Unscaled Baseline (The Trap):** Trains `KNeighborsClassifier(n_neighbors=7)` directly on raw features to show how `order_value_inr` hijacks the distance calculation.
- **Step 2 — StandardScaler Fix:** Fits `StandardScaler()` *only* on `X_train`, then transforms both `X_train` and `X_test` so every feature has mean `0` and standard deviation `1`.
- **Step 3 — Optimal $K$ Search:** Tests odd values of $K$ from `1` to `29` for both **Euclidean** and **Manhattan** distances to avoid ties and find the sweet spot between high variance (small $K$) and high bias (very large $K$).
- **Step 4 — Visual Proof:** Generates `plots/knn_scaling_and_k_curve.png` comparing raw vs. scaled accuracy side by side alongside the $K$-tuning curve.

---

## 5. Verified Results & Visual Plots

| Experiment | Result |
|---|---|
| Dataset Size | **600 delivery orders** |
| KNN **Without** Feature Scaling | **56.67%** accuracy |
| KNN **With** `StandardScaler` (Best $K = 23$) | **89.17%** accuracy (F1 = **0.902**) |
| Accuracy Boost from Scaling Alone | **+32.5%** |

![KNN Scaling Impact and K Curve](plots/knn_scaling_and_k_curve.png)

---

## 6. Top 3 ML Interview Trap Questions

<details>
<summary><strong>Q1. Why is KNN called a 'Lazy Learner'?</strong></summary>

Because KNN does almost zero computation during `fit()` — it simply stores the training dataset. All the heavy distance computation happens at prediction time (`predict()`), which makes inference slow ($O(N \cdot d)$) on large datasets.
</details>

<details>
<summary><strong>Q2. What happens if $K = 1$ vs. $K = N$ (total training samples)?</strong></summary>

At $K = 1$, the model memorizes every noisy point (**zero bias, extreme variance / overfitting**). At $K = N$, every query gets the majority class of the entire dataset (**extreme bias / underfitting**).
</details>

<details>
<summary><strong>Q3. Why should we prefer odd values of $K$ in binary classification?</strong></summary>

Odd values (3, 5, 7, ...) prevent exact 50-50 voting ties between the two classes.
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

# 05. Support Vector Machines (SVM) & The Kernel Trick

> **Separating non-linear anomaly rings using Maximum Margin Hyperplanes and the RBF Kernel.**  
> Part of **CodeCraft Academy (`@learncodecraft`)** — [Live Notes & Reels Website](https://ssmnit.github.io/codecraft-academy/) | [Back to Classification Index](../README.md)

---

## 1. Real-World Problem & Intuition

Normal banking transactions usually stay inside a safe behavioral zone (normal speed and location), while fraudulent transactions occur in an outer anomaly ring around them. No straight line can separate an inner circle from an outer ring! **SVM with the RBF Kernel Trick** implicitly lifts the data into a higher dimension where a clean boundary separates them effortlessly.

---

## 2. Dataset Overview (`data.csv`)

This folder includes a clean, self-contained dataset (`data.csv`) with **600 rows** so you can run the code immediately with zero download errors.

### Feature Schema
| Column | Type / Range | Description |
|---|---|---|
| `velocity_zscore` | Float (-3.5 to +3.5) | Standardized transaction speed deviation |
| `geo_deviation_zscore` | Float (-3.5 to +3.5) | Standardized geographic location deviation |
| `is_anomaly` *(Target)* | Binary (`0` / `1`) | `0` = Safe inner zone, `1` = Outer anomaly ring |

### Sample Rows (First 5 Records)
| velocity_zscore | geo_deviation_zscore | is_anomaly |
| --- | --- | --- |
| 0.349 | -0.446 | 0.0 |
| -1.474 | 1.75 | 1.0 |
| -1.635 | 1.776 | 1.0 |
| -0.336 | -0.641 | 0.0 |
| -0.762 | 0.37 | 0.0 |

---

## 3. Core Math & Equations

1. **Hard-Margin / Soft-Margin SVM Objective:** Maximize margin $\frac{2}{\|\mathbf{w}\|}$ (equivalently minimize $\frac{1}{2}\|\mathbf{w}\|^2$) while penalizing margin violations $\xi_i$ with hyperparameter $C$:

$$
\min_{\mathbf{w}, b, \xi} \; \frac{1}{2}\|\mathbf{w}\|^2 + C \sum_{i=1}^{m} \xi_i \quad \text{subject to } y_i(\mathbf{w}^T \mathbf{x}_i + b) \ge 1 - \xi_i, \; \xi_i \ge 0
$$

2. **RBF (Radial Basis Function) Kernel Trick:** Computes similarity in infinite-dimensional space without explicitly transforming $\mathbf{x}$:

$$
K(\mathbf{x}_i, \mathbf{x}_j) = \exp\left(-\gamma \|\mathbf{x}_i - \mathbf{x}_j\|^2\right)
$$

*(Higher $\gamma$ creates tighter, curvier boundaries around points — risking overfitting; lower $\gamma$ creates smoother boundaries.)*

---

## 4. Code Walkthrough (`train.py` & `notebook.ipynb`)

- **Step 1 — Scaling Pipeline:** SVM relies on dot products and Euclidean distances, so `StandardScaler()` is mandatory inside the `Pipeline`.
- **Step 2 — Linear vs. RBF Comparison:** Fits both `SVC(kernel='linear')` and `SVC(kernel='rbf', C=1.0, gamma='scale')` on the exact same train/test split.
- **Step 3 — Support Vector Count:** Inspects `n_support_` to show that only a small subset of boundary points define the entire decision surface.
- **Step 4 — Visual 2D Boundary:** Evaluates a dense 2D meshgrid and plots `plots/svm_linear_vs_rbf.png` side-by-side.

---

## 5. Verified Results & Visual Plots

| Model | Test Accuracy | Notes |
|---|---|---|
| Dataset Size | **600 transactions** | Concentric safe vs. anomaly rings |
| **Linear SVM** | **64.17%** | Straight line cannot wrap around the inner circle |
| **RBF Kernel SVM** | **100.00%** (F1 = **1.000**) | Uses only **51 support vectors** |

![Linear SVM vs RBF Kernel SVM](plots/svm_linear_vs_rbf.png)

---

## 6. Top 3 ML Interview Trap Questions

<details>
<summary><strong>Q1. What are Support Vectors and why do they make SVM memory-efficient?</strong></summary>

Support Vectors are the training points closest to the decision boundary (lying on or inside the margin). Removing all other non-support points does not change the hyperplane at all.
</details>

<details>
<summary><strong>Q2. How do `C` and `gamma` control the Bias-Variance tradeoff in RBF SVM?</strong></summary>

**Large `C`** penalizes misclassifications heavily (narrow margin, low bias, high variance). **Large `gamma`** makes each support vector's influence very local (wiggly boundary, overfitting).
</details>

<details>
<summary><strong>Q3. Why is it called the 'Kernel Trick'?</strong></summary>

Instead of explicitly mapping data into high-dimensional coordinates $\phi(\mathbf{x})$ (which is computationally expensive or infinite for RBF), the kernel function $K(\mathbf{x}_i, \mathbf{x}_j) = \phi(\mathbf{x}_i)^T \phi(\mathbf{x}_j)$ computes the dot product directly in original space.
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

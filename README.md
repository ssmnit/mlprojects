# Classification Mastery Track — CodeCraft Academy

Welcome to the complete **Machine Learning Classification** hands-on repository by **CodeCraft Academy (`@learncodecraft`)**!  
Every project includes a relatable real-world problem, simple English explanations, rendered math equations, a self-contained dataset (`data.csv`), runnable Python code (`train.py`), an interactive Jupyter Notebook (`notebook.ipynb`), generated plots, and top Interview Q&As.

- **Live Notes & Reels Portal:** [https://ssmnit.github.io/codecraft-academy/](https://ssmnit.github.io/codecraft-academy/)
- **Instagram:** [@learncodecraft](https://www.instagram.com/learncodecraft)

---

## All 8 Classification Projects

| # | Project & Folder | Relatable Use-Case | Core Concepts Covered | Files |
|---|---|---|---|---|
| 01 | [Logistic Regression](01-logistic-regression-placement/README.md) | Campus Placement Shortlisting | Sigmoid, Log-Odds, Log Loss, Threshold Tuning | [Code](01-logistic-regression-placement/train.py) · [Notebook](01-logistic-regression-placement/notebook.ipynb) |
| 02 | [K-Nearest Neighbors (KNN)](02-knn-delivery-tier/README.md) | Food Delivery Speed Tier | Euclidean vs Manhattan, Optimal K, **Feature Scaling Proof (+32.5%)** | [Code](02-knn-delivery-tier/train.py) · [Notebook](02-knn-delivery-tier/notebook.ipynb) |
| 03 | [Naive Bayes](03-naive-bayes-upi-spam/README.md) | Indian SMS & UPI Scam Detector | Bayes' Theorem, Laplace Smoothing, TF-IDF Text Pipeline | [Code](03-naive-bayes-upi-spam/train.py) · [Notebook](03-naive-bayes-upi-spam/notebook.ipynb) |
| 04 | [Decision Tree (CART)](04-decision-tree-finkart-loan/README.md) | FinKart Loan Approval Engine | Gini vs Entropy from scratch, Depth Overfitting, Pruning | [Code](04-decision-tree-finkart-loan/train.py) · [Notebook](04-decision-tree-finkart-loan/notebook.ipynb) |
| 05 | [SVM & Kernel Trick](05-svm-kernel-trick/README.md) | Non-Linear Fraud Zone Classifier | Max-Margin Hyperplane, Support Vectors, Linear vs RBF Kernel | [Code](05-svm-kernel-trick/train.py) · [Notebook](05-svm-kernel-trick/notebook.ipynb) |
| 06 | [Random Forest](06-random-forest-churn/README.md) | Telecom / OTT Subscription Churn | Bagging, Feature Subsampling, OOB Score, Variance Reduction | [Code](06-random-forest-churn/train.py) · [Notebook](06-random-forest-churn/notebook.ipynb) |
| 07 | [Boosting (AdaBoost & GB)](07-boosting-credit-risk/README.md) | Bank Credit Default Risk | Sequential Residual Learning, Learning Rate, HistGradientBoosting | [Code](07-boosting-credit-risk/train.py) · [Notebook](07-boosting-credit-risk/notebook.ipynb) |
| 08 | [Metrics & Imbalanced Data](08-metrics-imbalanced-mastery/README.md) | Rare Banking Fraud Detection | Accuracy Paradox, Precision/Recall/F1, ROC-AUC vs PR-AUC, 7-Model Benchmark | [Code](08-metrics-imbalanced-mastery/train.py) · [Notebook](08-metrics-imbalanced-mastery/notebook.ipynb) |

---

## Quick Cheat Sheet: Which Classifier Should You Pick?

| Scenario | Best Starting Algorithm | Needs Scaling? |
|---|---|---|
| Need fast, explainable probabilities on linear data | **Logistic Regression** | Yes |
| Text classification / spam / fast NLP baseline | **Multinomial Naive Bayes** | No (use TF-IDF) |
| Small dataset with local similarity patterns | **KNN** | **Mandatory!** |
| Need human-readable `if-else` business rules | **Decision Tree (Pruned)** | No |
| Complex non-linear boundary on small/medium data | **SVM (RBF Kernel)** | **Mandatory!** |
| Strong, low-tuning tabular baseline | **Random Forest** | No |
| Maximum accuracy on structured tabular data | **Gradient Boosting / HistGB / XGBoost** | No |

---

## Quick Setup

```bash
git clone https://github.com/ssmnit/codecraft-academy.git
cd codecraft-academy
pip install -r requirements.txt
```

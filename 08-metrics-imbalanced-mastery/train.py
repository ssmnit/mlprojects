import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# CodeCraft Academy Dark Plot Theme
plt.rcParams.update({
    "figure.facecolor": "#0B0E14",
    "axes.facecolor": "#121722",
    "axes.edgecolor": "#2A3447",
    "axes.labelcolor": "#E2E8F0",
    "text.color": "#F8FAFC",
    "xtick.color": "#94A3B8",
    "ytick.color": "#94A3B8",
    "grid.color": "#1E293B",
    "grid.linestyle": "--",
    "grid.alpha": 0.6,
    "legend.facecolor": "#0F172A",
    "legend.edgecolor": "#334155",
    "font.size": 11,
})
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# 1. Load 95% Legit / 5% Fraud dataset
df = pd.read_csv(os.path.join(BASE_DIR, "data.csv"))
X = df.drop("is_fraud", axis=1)
y = df["is_fraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 2. Prove the Accuracy Paradox using a Dummy Classifier (predicts 0 always!)
dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
dummy_preds = dummy.predict(X_test)

# 3. Benchmark all 7 Classification Families on the exact same imbalanced split
models = {
    "Logistic Reg (Balanced)": Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(class_weight="balanced", max_iter=1000))]),
    "KNN (K=7)": Pipeline([("sc", StandardScaler()), ("m", KNeighborsClassifier(n_neighbors=7))]),
    "Gaussian Naive Bayes": GaussianNB(),
    "Decision Tree (Balanced)": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
    "SVM RBF (Balanced)": Pipeline([("sc", StandardScaler()), ("m", SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42))]),
    "Random Forest (Balanced)": RandomForestClassifier(n_estimators=120, max_depth=7, class_weight="balanced", random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=120, learning_rate=0.05, max_depth=3, random_state=42),
}

results = []
roc_data, pr_data = {}, {}
for name, mdl in models.items():
    mdl.fit(X_train, y_train)
    preds = mdl.predict(X_test)
    probs = mdl.predict_proba(X_test)[:, 1]
    results.append({
        "model": name,
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
    })
    roc_data[name] = roc_curve(y_test, probs)
    pr_data[name] = precision_recall_curve(y_test, probs)

# Plot: ROC Curve vs Precision-Recall Curve (top 4 models for clean visual)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
highlight = [
    ("Logistic Reg (Balanced)", "#38BDF8"),
    ("SVM RBF (Balanced)", "#FACC15"),
    ("Random Forest (Balanced)", "#10B981"),
    ("Gradient Boosting", "#8B5CF6"),
]
for name, col in highlight:
    fpr, tpr, _ = roc_data[name]
    prec, rec, _ = pr_data[name]
    axes[0].plot(fpr, tpr, color=col, linewidth=2.2, label=name)
    axes[1].plot(rec, prec, color=col, linewidth=2.2, label=name)

axes[0].plot([0, 1], [0, 1], color="#64748B", linestyle="--", label="Random Guess")
axes[0].set_title("ROC Curve (TPR vs FPR)", fontweight="bold")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate (Recall)")
axes[0].grid(True)
axes[0].legend(fontsize=8.5)

axes[1].axhline(y_test.mean(), color="#F43F5E", linestyle="--", label=f"Baseline Fraud Rate ({y_test.mean()*100:.1f}%)")
axes[1].set_title("Precision-Recall Curve (Best for Imbalanced Data)", fontweight="bold")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].grid(True)
axes[1].legend(fontsize=8.5)

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "roc_vs_pr_curves.png"), dpi=160)
plt.close()

metrics = {
    "rows": int(len(df)),
    "fraud_rate_pct": round(float(y.mean() * 100), 2),
    "dummy_accuracy": round(float(accuracy_score(y_test, dummy_preds)), 4),
    "dummy_recall": round(float(recall_score(y_test, dummy_preds, zero_division=0)), 4),
    "benchmark": results,
}
print(json.dumps(metrics, indent=2))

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
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# 1. Load OTT / Telecom churn dataset
df = pd.read_csv(os.path.join(BASE_DIR, "data.csv"))
X = df.drop("churned", axis=1)
y = df["churned"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Single Decision Tree baseline (High Variance)
single_tree = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
tree_acc = accuracy_score(y_test, single_tree.predict(X_test))

# 3. Random Forest with Out-of-Bag (OOB) validation across tree counts
tree_counts = [5, 15, 30, 60, 100, 150, 200]
rf_accs, oob_accs = [], []
for n_est in tree_counts:
    rf = RandomForestClassifier(
        n_estimators=n_est, max_depth=8, oob_score=True, random_state=42, n_jobs=-1
    ).fit(X_train, y_train)
    rf_accs.append(accuracy_score(y_test, rf.predict(X_test)))
    oob_accs.append(rf.oob_score_)

final_rf = RandomForestClassifier(
    n_estimators=150, max_depth=8, oob_score=True, random_state=42, n_jobs=-1
).fit(X_train, y_train)
rf_preds = final_rf.predict(X_test)
rf_probs = final_rf.predict_proba(X_test)[:, 1]

# Plot: OOB & Test Accuracy vs n_estimators + Feature Importance
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
axes[0].plot(tree_counts, [a * 100 for a in rf_accs], marker="o", color="#10B981", linewidth=2.4, label="RF Test Accuracy")
axes[0].plot(tree_counts, [a * 100 for a in oob_accs], marker="s", color="#38BDF8", linewidth=2.0, linestyle="--", label="RF OOB Score")
axes[0].axhline(tree_acc * 100, color="#F43F5E", linestyle=":", linewidth=2.0, label=f"Single Tree ({tree_acc * 100:.1f}%)")
axes[0].set_title("Bagging Stability: Single Tree vs Random Forest", fontweight="bold")
axes[0].set_xlabel("Number of Trees (n_estimators)")
axes[0].set_ylabel("Accuracy (%)")
axes[0].grid(True)
axes[0].legend(fontsize=9)

imp = final_rf.feature_importances_
order = np.argsort(imp)
axes[1].barh(X.columns[order], imp[order], color="#8B5CF6")
axes[1].set_title("Top Churn Drivers (Random Forest Importance)", fontweight="bold")
axes[1].set_xlabel("Mean Decrease in Impurity")
axes[1].grid(True, axis="x")

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "random_forest_bagging.png"), dpi=160)
plt.close()

metrics = {
    "rows": int(len(df)),
    "single_tree_accuracy": round(float(tree_acc), 4),
    "rf_test_accuracy": round(float(accuracy_score(y_test, rf_preds)), 4),
    "rf_oob_score": round(float(final_rf.oob_score_), 4),
    "rf_f1": round(float(f1_score(y_test, rf_preds)), 4),
    "rf_roc_auc": round(float(roc_auc_score(y_test, rf_probs)), 4),
}
print(json.dumps(metrics, indent=2))

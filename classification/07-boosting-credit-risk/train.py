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
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# 1. Load Credit Default Risk dataset
df = pd.read_csv(os.path.join(BASE_DIR, "data.csv"))
X = df.drop("defaulted", axis=1)
y = df["defaulted"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Train 3 Boosting Families: AdaBoost, Gradient Boosting, HistGradientBoosting (XGBoost/LightGBM style)
ada = AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=42).fit(X_train, y_train)
gb = GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42).fit(X_train, y_train)
hgb = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=4, random_state=42).fit(X_train, y_train)

# 3. Track Gradient Boosting learning curve across boosting stages
staged_test_auc = [roc_auc_score(y_test, p[:, 1]) for p in gb.staged_predict_proba(X_test)]
staged_train_auc = [roc_auc_score(y_train, p[:, 1]) for p in gb.staged_predict_proba(X_train)]

# Plot: Staged Boosting Curve + Model Comparison
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
stages = np.arange(1, len(staged_test_auc) + 1)
axes[0].plot(stages, staged_train_auc, color="#FACC15", linewidth=2.0, label="Train ROC-AUC")
axes[0].plot(stages, staged_test_auc, color="#38BDF8", linewidth=2.4, label="Test ROC-AUC")
axes[0].set_title("Gradient Boosting: Sequential Error Correction", fontweight="bold")
axes[0].set_xlabel("Boosting Stage (Number of Trees)")
axes[0].set_ylabel("ROC-AUC")
axes[0].grid(True)
axes[0].legend(fontsize=9)

names = ["AdaBoost", "Gradient\nBoosting", "HistGradient\nBoosting"]
aucs = [
    roc_auc_score(y_test, ada.predict_proba(X_test)[:, 1]),
    roc_auc_score(y_test, gb.predict_proba(X_test)[:, 1]),
    roc_auc_score(y_test, hgb.predict_proba(X_test)[:, 1]),
]
bars = axes[1].bar(names, aucs, color=["#F43F5E", "#38BDF8", "#10B981"], width=0.5)
axes[1].set_ylim(0.5, 1.02)
axes[1].set_ylabel("Test ROC-AUC")
axes[1].set_title("Boosting Models Comparison (Credit Risk)", fontweight="bold")
axes[1].grid(True, axis="y")
for bar, val in zip(bars, aucs):
    axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", fontweight="bold")

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "boosting_comparison.png"), dpi=160)
plt.close()

metrics = {
    "rows": int(len(df)),
    "adaboost_acc": round(float(accuracy_score(y_test, ada.predict(X_test))), 4),
    "adaboost_auc": round(float(aucs[0]), 4),
    "gb_acc": round(float(accuracy_score(y_test, gb.predict(X_test))), 4),
    "gb_f1": round(float(f1_score(y_test, gb.predict(X_test))), 4),
    "gb_auc": round(float(aucs[1]), 4),
    "hgb_acc": round(float(accuracy_score(y_test, hgb.predict(X_test))), 4),
    "hgb_auc": round(float(aucs[2]), 4),
}
print(json.dumps(metrics, indent=2))

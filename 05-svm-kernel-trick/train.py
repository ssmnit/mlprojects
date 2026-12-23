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
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# 1. Load non-linear fraud zone dataset
df = pd.read_csv(os.path.join(BASE_DIR, "data.csv"))
X = df[["velocity_zscore", "geo_deviation_zscore"]].values
y = df["is_anomaly"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Compare Linear SVM vs RBF Kernel SVM
linear_svm = Pipeline([("scaler", StandardScaler()), ("svm", SVC(kernel="linear", C=1.0))])
rbf_svm = Pipeline([("scaler", StandardScaler()), ("svm", SVC(kernel="rbf", C=1.0, gamma="scale"))])

linear_svm.fit(X_train, y_train)
rbf_svm.fit(X_train, y_train)

lin_acc = accuracy_score(y_test, linear_svm.predict(X_test))
rbf_preds = rbf_svm.predict(X_test)
rbf_acc = accuracy_score(y_test, rbf_preds)
rbf_f1 = f1_score(y_test, rbf_preds)
n_support = int(rbf_svm.named_steps["svm"].n_support_.sum())

# 3. Plot 2D Decision Boundaries side-by-side
xx, yy = np.meshgrid(
    np.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 240),
    np.linspace(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5, 240),
)
grid = np.c_[xx.ravel(), yy.ravel()]

fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
for ax, mdl, title, acc in [
    (axes[0], linear_svm, "Linear SVM (Fails on Rings)", lin_acc),
    (axes[1], rbf_svm, "RBF Kernel SVM (Kernel Trick)", rbf_acc),
]:
    Z = mdl.predict(grid).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.25, cmap="coolwarm")
    ax.scatter(X_test[y_test == 0, 0], X_test[y_test == 0, 1], c="#38BDF8", s=28, label="Safe Zone (0)")
    ax.scatter(X_test[y_test == 1, 0], X_test[y_test == 1, 1], c="#F43F5E", s=28, label="Anomaly Ring (1)")
    ax.set_title(f"{title} — Acc: {acc * 100:.1f}%", fontweight="bold")
    ax.set_xlabel("Transaction Velocity (z-score)")
    ax.set_ylabel("Geo Deviation (z-score)")
    ax.legend(fontsize=9)
    ax.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "svm_linear_vs_rbf.png"), dpi=160)
plt.close()

metrics = {
    "rows": int(len(df)),
    "linear_svm_accuracy": round(float(lin_acc), 4),
    "rbf_svm_accuracy": round(float(rbf_acc), 4),
    "rbf_svm_f1": round(float(rbf_f1), 4),
    "rbf_support_vectors": n_support,
}
print(json.dumps(metrics, indent=2))

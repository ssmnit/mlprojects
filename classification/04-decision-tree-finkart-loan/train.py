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
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)


def gini_impurity(labels):
    """Calculate Gini Impurity from scratch: 1 - sum(p_i^2)."""
    _, counts = np.unique(labels, return_counts=True)
    probs = counts / counts.sum()
    return float(1.0 - np.sum(probs ** 2))


def entropy(labels):
    """Calculate Shannon Entropy from scratch: -sum(p_i * log2(p_i))."""
    _, counts = np.unique(labels, return_counts=True)
    probs = counts / counts.sum()
    return float(-np.sum(probs * np.log2(probs + 1e-12)))


# 1. Load FinKart loan dataset
df = pd.read_csv(os.path.join(BASE_DIR, "data.csv"))
X = df.drop("loan_approved", axis=1)
y = df["loan_approved"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Unpruned Tree vs Pruned Tree across max_depth = 1..14
depths = list(range(1, 15))
train_accs, test_accs = [], []
for d in depths:
    clf = DecisionTreeClassifier(criterion="gini", max_depth=d, random_state=42)
    clf.fit(X_train, y_train)
    train_accs.append(accuracy_score(y_train, clf.predict(X_train)))
    test_accs.append(accuracy_score(y_test, clf.predict(X_test)))

unpruned = DecisionTreeClassifier(criterion="gini", random_state=42).fit(X_train, y_train)
unpruned_train = accuracy_score(y_train, unpruned.predict(X_train))
unpruned_test = accuracy_score(y_test, unpruned.predict(X_test))

best_depth = depths[int(np.argmax(test_accs))]
pruned = DecisionTreeClassifier(criterion="gini", max_depth=best_depth, min_samples_leaf=5, random_state=42)
pruned.fit(X_train, y_train)
pruned_train = accuracy_score(y_train, pruned.predict(X_train))
pruned_test = accuracy_score(y_test, pruned.predict(X_test))
pruned_f1 = f1_score(y_test, pruned.predict(X_test))

# Plot 1: Depth Overfitting Curve + Feature Importance
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
axes[0].plot(depths, [a * 100 for a in train_accs], marker="o", color="#F43F5E", linewidth=2.2, label="Train Accuracy")
axes[0].plot(depths, [a * 100 for a in test_accs], marker="s", color="#38BDF8", linewidth=2.4, label="Test Accuracy")
axes[0].axvline(best_depth, color="#10B981", linestyle="--", linewidth=1.6, label=f"Best max_depth = {best_depth}")
axes[0].set_title("Overfitting Proof: Tree Depth vs Accuracy", fontweight="bold")
axes[0].set_xlabel("max_depth")
axes[0].set_ylabel("Accuracy (%)")
axes[0].grid(True)
axes[0].legend(fontsize=9)

imp = pruned.feature_importances_
order = np.argsort(imp)
axes[1].barh(X.columns[order], imp[order], color="#FACC15")
axes[1].set_title("FinKart Decision Tree Feature Importance", fontweight="bold")
axes[1].set_xlabel("Gini Importance")
axes[1].grid(True, axis="x")

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "depth_and_importance.png"), dpi=160)
plt.close()

# Plot 2: Visual Decision Tree (top 3 levels for clarity)
fig, ax = plt.subplots(figsize=(14, 6.5))
fig.patch.set_facecolor("#F8FAFC")
ax.set_facecolor("#F8FAFC")
plot_tree(
    pruned,
    max_depth=3,
    feature_names=list(X.columns),
    class_names=["Rejected", "Approved"],
    filled=True,
    rounded=True,
    fontsize=9,
    ax=ax,
)
ax.set_title("FinKart Loan Approval Decision Tree (Top 3 Levels)", color="#0F172A", fontweight="bold", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "finkart_tree_visual.png"), dpi=160)
plt.close()

metrics = {
    "rows": int(len(df)),
    "root_gini": round(gini_impurity(y_train), 4),
    "root_entropy": round(entropy(y_train), 4),
    "unpruned_train_acc": round(float(unpruned_train), 4),
    "unpruned_test_acc": round(float(unpruned_test), 4),
    "best_depth": int(best_depth),
    "pruned_train_acc": round(float(pruned_train), 4),
    "pruned_test_acc": round(float(pruned_test), 4),
    "pruned_f1": round(float(pruned_f1), 4),
}
print(json.dumps(metrics, indent=2))

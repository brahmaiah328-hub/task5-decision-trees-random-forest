
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_graphviz
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load data
df = pd.read_csv("titanic_cleaned.csv")
X = df.drop("Survived", axis=1)
y = df["Survived"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 2. Decision tree (full depth)
dt = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
print("Full tree -> train:", round(dt.score(X_train, y_train), 3), "| test:", round(dt.score(X_test, y_test), 3))

# 3. Visualize a shallow tree
shallow = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_train, y_train)
plt.figure(figsize=(20, 10))
plot_tree(shallow, feature_names=list(X.columns), class_names=["Died", "Survived"], filled=True, rounded=True)
plt.savefig("decision_tree.png", dpi=150, bbox_inches="tight")
plt.show()
export_graphviz(shallow, out_file="decision_tree.dot", feature_names=list(X.columns), class_names=["Died", "Survived"], filled=True)

# 4. Overfitting analysis (best depth chosen with cross-validation, not the test set)
depths = list(range(1, 16))
trees = [DecisionTreeClassifier(max_depth=d, random_state=42).fit(X_train, y_train) for d in depths]
train_acc = [t.score(X_train, y_train) for t in trees]
test_acc = [t.score(X_test, y_test) for t in trees]
cv_acc = [cross_val_score(DecisionTreeClassifier(max_depth=d, random_state=42), X_train, y_train, cv=5).mean() for d in depths]
plt.plot(depths, train_acc, marker="o", label="Train")
plt.plot(depths, test_acc, marker="o", label="Test")
plt.plot(depths, cv_acc, marker="o", label="CV (train set)")
plt.xlabel("max_depth"); plt.ylabel("Accuracy"); plt.title("Overfitting vs Tree Depth"); plt.legend()
plt.savefig("overfitting_depth.png", dpi=150)
plt.show()
best_depth = depths[int(np.argmax(cv_acc))]
print("Best max_depth (by CV):", best_depth)

# 5. Tuned tree vs Random Forest
tuned = DecisionTreeClassifier(max_depth=best_depth, random_state=42).fit(X_train, y_train)
rf = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_train, y_train)
print("Tuned tree test accuracy:", round(accuracy_score(y_test, tuned.predict(X_test)), 3))
print("Random Forest test accuracy:", round(accuracy_score(y_test, rf.predict(X_test)), 3))
print(classification_report(y_test, rf.predict(X_test)))

# 6. Feature importance
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
imp.plot(kind="barh", figsize=(8, 6), title="Random Forest Feature Importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.show()
print(imp.sort_values(ascending=False))

# 7. Cross-validation on the full dataset
models_cv = {"Decision Tree (full)": DecisionTreeClassifier(random_state=42), "Decision Tree (tuned)": DecisionTreeClassifier(max_depth=best_depth, random_state=42), "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42)}
scores = {name: cross_val_score(m, X, y, cv=5) for name, m in models_cv.items()}
_ = [print(name, "-> CV accuracy:", round(s.mean(), 3), "+/-", round(s.std(), 3)) for name, s in scores.items()]

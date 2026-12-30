"""Train and compare Decision Tree and Random Forest. Run: python train.py"""
import io
import os
import urllib.request
import zipfile

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score, recall_score
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

SEED = 42
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Download the dataset the first time
if not os.path.exists("student-por.csv"):
    url = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
    print("Downloading dataset...")
    outer = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url, timeout=60).read()))
    inner = zipfile.ZipFile(io.BytesIO(outer.read("student.zip")))
    with open("student-por.csv", "wb") as f:
        f.write(inner.read("student-por.csv"))

data = pd.read_csv("student-por.csv", sep=";")

# Condition 1: grade ranges, and no information from after the first period
y = pd.cut(data["G3"], bins=[-1, 9, 13, 20], labels=["At Risk", "Average", "Strong"]).astype(str)
X = data.drop(columns=["G3", "G2", "absences"])

# 70% training, 15% validation, 15% held-out test
X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=SEED)

text_cols = X.select_dtypes(exclude="number").columns.tolist()

def scores(model, X_part, y_part):
    pred = model.predict(X_part)
    return {
        "macro_f1": f1_score(y_part, pred, average="macro"),
        "at_risk_recall": recall_score(y_part, pred, labels=["At Risk"], average="macro"),
        "accuracy": accuracy_score(y_part, pred),
    }

candidates = {
    "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
                      {"max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 5, 10],
                       "class_weight": [None, "balanced"]}),
    "Random Forest": (RandomForestClassifier(n_estimators=300, random_state=SEED),
                      {"max_depth": [5, 10, None], "min_samples_leaf": [1, 5, 10],
                       "class_weight": [None, "balanced"]}),
}

# Condition 2: both models use the same training and validation sets
best = {}
for name, (estimator, grid) in candidates.items():
    for params in ParameterGrid(grid):
        model = Pipeline([
            ("prep", ColumnTransformer([("text", OneHotEncoder(handle_unknown="ignore"), text_cols)],
                                       remainder="passthrough")),
            ("model", estimator.__class__(**{**estimator.get_params(), **params})),
        ]).fit(X_train, y_train)
        s = scores(model, X_val, y_val)
        key = (s["macro_f1"], s["at_risk_recall"])
        if name not in best or key > best[name][0]:
            best[name] = (key, model, s)

# The winner is chosen on validation results only
winner = max(best, key=lambda n: best[n][0])

rows = []
for name, (_, model, val) in best.items():
    rows.append({"model": name, "set": "validation", **val})
    rows.append({"model": name, "set": "test", **scores(model, X_test, y_test)})
    print(f"\n{name}: test report\n{classification_report(y_test, model.predict(X_test))}")

results = pd.DataFrame(rows).round(3)
results.to_csv("results.csv", index=False)
print(results.to_string(index=False))
print("\nSelected model (by validation):", winner)

joblib.dump({"model": best[winner][1], "name": winner, "inputs": X_train}, "model.joblib")

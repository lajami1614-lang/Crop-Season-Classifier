import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["temp_mean", "temp_max", "temp_min", "rain_total", "humidity_mean"]

df = pd.read_csv("data/monthly.csv").dropna(subset=FEATURES + ["season"])
train = df[df["year"] <= 2019]
val = df[(df["year"] >= 2020) & (df["year"] <= 2021)]
test = df[df["year"] >= 2022]

X_train, y_train = train[FEATURES], train["season"]
X_val, y_val = val[FEATURES], val["season"]
X_test, y_test = test[FEATURES], test["season"]

models = {
    "Majority Baseline": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Random Forest": RandomForestClassifier(class_weight="balanced", random_state=42),
}

best_name, best_model, best_f1 = None, None, -1.0
for name, model in models.items():
    model.fit(X_train, y_train)
    score = f1_score(y_val, model.predict(X_val), average="macro")
    print(f"Val macro-F1 ({name}): {score:.4f}")
    if score > best_f1:
        best_name, best_model, best_f1 = name, model, score

y_pred = best_model.predict(X_test)
print(f"\nBest model: {best_name}")
print(f"Test accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"Test macro-F1: {f1_score(y_test, y_pred, average='macro'):.4f}")

ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
plt.title(f"Confusion Matrix ({best_name})")
plt.tight_layout()
plt.savefig("confusion_matrix.png")

joblib.dump(best_model, "model.joblib")

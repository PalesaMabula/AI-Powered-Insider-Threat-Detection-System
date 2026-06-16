import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
#from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score, confusion_matrix
from xgboost import XGBClassifier
from data_preprocesing import load_and_prepare

os.makedirs("eda_plots", exist_ok=True)


x_train, x_val, x_test, y_train, y_val, y_test, features = load_and_prepare()
print("Data loaded")

#train model using random forest only 
print("\nTraining Random Forest (baseline)...")
rf_baseline = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=10,
    random_state=42
)
rf_baseline.fit(x_train, y_train)

rf_val_pred  = rf_baseline.predict(x_val)
rf_test_pred = rf_baseline.predict(x_test)

print("\nRANDOM FOREST — VALIDATION")
print("Accuracy :", accuracy_score(y_val, rf_val_pred))
print("Precision:", precision_score(y_val, rf_val_pred))
print("Recall   :", recall_score(y_val, rf_val_pred))
print("F1 Score :", f1_score(y_val, rf_val_pred))

print("\nRANDOM FOREST — TEST")
print("Accuracy :", accuracy_score(y_test, rf_test_pred))
print("Precision:", precision_score(y_test, rf_test_pred))
print("Recall   :", recall_score(y_test, rf_test_pred))
print("F1 Score :", f1_score(y_test, rf_test_pred))
print("Confusion Matrix")
print(confusion_matrix(y_test, rf_test_pred))


print("\nTraining stacking ensemble...")

rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=10,
    random_state=42,
)


xgb = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    eval_metric="logloss",
    verbosity=0,
)


# voting ENSEMBLE

print("\nTraining ensemble (Random Forest + XGBoost soft voting)...")
model = VotingClassifier(
    estimators=[
        ("random_forest", rf),
        ("xgboost", xgb),
    ],
    voting="soft"
)
model.fit(x_train, y_train)
print("Training done")


val_pred = model.predict(x_val)
print("\validation results")
print("Accuracy :", accuracy_score(y_val, val_pred))
print("Precision:", precision_score(y_val, val_pred))
print("Recall   :", recall_score(y_val, val_pred))
print("F1 Score :", f1_score(y_val, val_pred))
print("\nConfusion Matrix")
print(confusion_matrix(y_val, val_pred))

# test
test_pred = model.predict(x_test)
print("\ntest results ")
print("Accuracy :", accuracy_score(y_test, test_pred))
print("Precision:", precision_score(y_test, test_pred))
print("Recall   :", recall_score(y_test, test_pred))
print("F1 Score :", f1_score(y_test, test_pred))
print("\nConfusion Matrix")
print(confusion_matrix(y_test, test_pred))



#model saving 


joblib.dump({
    "model"        : model,
    "X_test"       : x_test.reset_index(drop=True),
    "y_test"       : y_test.reset_index(drop=True),
    "feature_means": x_test.mean().to_dict(),
}, "model.pkl")



# StackingClassifier does not support SHAP directly

print("Random Forest base model ")
rf_fitted  = model.estimators_[0]
x_sample   = x_test.sample(100, random_state=42)
explainer  = shap.TreeExplainer(rf_fitted)
shap_values = explainer.shap_values(x_sample)
print("SHAP done")

# feature importance bar chart
shap.summary_plot(
    shap_values[:, :, 1],
    x_sample,
    plot_type="bar",
    feature_names=features,
    show=False
)
plt.savefig("eda_plots/shap_feature_importance.png", bbox_inches="tight")
plt.close()
print("Saved → eda_plots/shap_feature_importance.png")

print("\nExplaining one employee...")
employee   = x_sample.iloc[[0]]
prediction = model.predict(employee)[0]
proba      = model.predict_proba(employee)[0]
label      = "MALICIOUS" if prediction == 1 else "NORMAL"
confidence = proba[1] if prediction == 1 else proba[0]

print("Prediction :", label)
print("Confidence :", round(confidence * 100, 2), "%")

# shap values 
single_shap    = explainer.shap_values(employee)
values         = single_shap[:, :, 1][0]
feature_scores = pd.Series(values, index=features)
feature_scores = feature_scores.sort_values(key=abs, ascending=False)

print("\nTop Features:")
for feat, val in feature_scores.head(5).items():
    direction = "High Risk" if val > 0 else "Low Risk"
    print(f"  {feat} : {round(val, 4)} ({direction})")

# simple risk contribution bar chart
plt.figure(figsize=(8, 5))
colors = ["red" if v > 0 else "teal" for v in feature_scores.values]
plt.barh(feature_scores.index, feature_scores.values, color=colors)
plt.axvline(0, color="white", linewidth=0.5)
plt.title(f"Risk Contribution — Prediction: {label} ({round(confidence*100, 1)}%)")
plt.xlabel("Contribution (positive = increases risk, negative = reduces risk)")
plt.savefig("eda_plots/shap_explanation.png", bbox_inches="tight")
plt.close()
print("Saved → eda_plots/shap_explanation.png")

print("\nDone")
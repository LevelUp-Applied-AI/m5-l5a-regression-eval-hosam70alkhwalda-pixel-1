"""
Module 5 Week A — Lab: Regression & Evaluation

Build and evaluate logistic and linear regression models on the
Petra Telecom customer churn dataset.

Run: python lab_regression.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    ConfusionMatrixDisplay, classification_report,
    mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score
)

def load_data(filepath="data/telecom_churn.csv"):
    df = pd.read_csv(filepath)
    print(df.shape)
    print(df.isnull().sum())
    print(df["churned"].value_counts(normalize=True))
    return df

def split_data(df, target_col, test_size=0.2, random_state=42):
    X = df.drop(columns=[target_col])
    y = df[target_col]

    stratify = y if target_col == "churned" else None

    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify
    )

def build_logistic_pipeline():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            random_state=42,
            max_iter=1000,
            class_weight="balanced"
        ))
    ])

def build_ridge_pipeline():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0))
    ])

def evaluate_classifier(pipeline, X_train, X_test, y_train, y_test):
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    print(classification_report(y_test, y_pred))

    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title("Confusion Matrix")
    plt.show()

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred)
    }

def evaluate_regressor(pipeline, X_train, X_test, y_train, y_test):
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("MAE:", mae)
    print("R²:", r2)

    return {"mae": mae, "r2": r2}

def run_cross_validation(pipeline, X_train, y_train):
    cv_splitter = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv_splitter,
        scoring="accuracy"
    )

    print("Scores:", scores)
    print("Mean:", scores.mean())
    print("Std:", scores.std())

    return scores

def lasso_vs_ridge_comparison(df):
    print("\n######## LASSO VS RIDGE START ########\n")

    import traceback
    try:
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import Ridge, Lasso

        df = df.copy()

        print("Step 1: Data received")

        df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")

        df = df.dropna()

        X = df.drop(columns=["monthly_charges"])
        y = df["monthly_charges"]

        X = X.select_dtypes(include=[np.number])

        print("Step 2: Splitting data")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        print("Step 3: Training models")

        ridge = Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0))
        ])

        lasso = Pipeline([
            ("scaler", StandardScaler()),
            ("model", Lasso(alpha=0.1, max_iter=50000))
        ])

        ridge.fit(X_train, y_train)
        lasso.fit(X_train, y_train)

        ridge_coefs = ridge.named_steps["model"].coef_
        lasso_coefs = lasso.named_steps["model"].coef_

        print("\n================ LASSO VS RIDGE ================")
        print(f"{'Feature':25} {'Ridge':>10} {'Lasso':>10}")
        print("-" * 55)

        for f, r, l in zip(X.columns, ridge_coefs, lasso_coefs):
            print(f"{f:25} {r:10.4f} {l:10.4f}")

        print("\nFeatures removed by Lasso:")
        found = False
        for f, c in zip(X.columns, lasso_coefs):
            if abs(c) < 1e-6:
                print(f)
                found = True

        if not found:
            print("None")

        print("\n######## LASSO VS RIDGE END ########\n")

    except Exception as e:
        print("\n❌ ERROR OCCURRED:")
        print(e)
        traceback.print_exc()

df = load_data()

print(f"Loaded {len(df)} rows, {df.shape[1]} columns")

# ---------------- CLASSIFICATION ----------------
features = [
    "tenure", "monthly_charges", "total_charges",
    "num_support_calls", "senior_citizen",
    "has_partner", "has_dependents"
]

df_cls = df[features + ["churned"]].dropna()
X_train, X_test, y_train, y_test = split_data(df_cls, "churned")

pipe = build_logistic_pipeline()

metrics = evaluate_classifier(pipe, X_train, X_test, y_train, y_test)
print("Logistic Regression:", metrics)

scores = run_cross_validation(build_logistic_pipeline(), X_train, y_train)
print(f"CV: {scores.mean():.3f} +/- {scores.std():.3f}")

# ---------------- REGRESSION ----------------
df_reg = df.copy()
df_reg["total_charges"] = pd.to_numeric(df_reg["total_charges"], errors="coerce")

df_reg = df_reg[
    ["tenure", "total_charges", "num_support_calls",
        "senior_citizen", "has_partner", "has_dependents",
        "monthly_charges"]
].dropna()

X_tr, X_te, y_tr, y_te = split_data(df_reg, "monthly_charges")

ridge_pipe = build_ridge_pipeline()

reg_metrics = evaluate_regressor(ridge_pipe, X_tr, X_te, y_tr, y_te)
print("Ridge Regression:", reg_metrics)

print(lasso_vs_ridge_comparison(df_reg))

"""
==================== TASK 7: SUMMARY OF FINDINGS ====================

1) Which features appear most important for predicting churn?

Based on the logistic regression results, the most important features
for predicting churn are typically:
- tenure (customers with shorter tenure are more likely to churn)
- num_support_calls (higher number of support calls often indicates dissatisfaction)
- contract_type (if included in model, long-term contracts reduce churn risk)
- monthly_charges (higher charges may increase churn probability)

Overall, behavioral features (tenure and support calls) are stronger predictors
than demographic features.

---------------------------------------------------------------------

2) How does the logistic regression model perform?
Is precision or recall more concerning?

The model shows moderate performance with accuracy around ~0.60–0.70.

- Recall for class 1 (churn) is more important and more concerning.
- The model has relatively low precision for churners,
  meaning it produces some false positives.
- However, missing churners (low recall) is worse in business context.

So improving recall is more important than precision,
because we want to identify as many churn customers as possible.

---------------------------------------------------------------------

3) What would you recommend as next steps to improve performance?

- Try advanced models (Random Forest, XGBoost, Gradient Boosting)
- Handle class imbalance using SMOTE or better class weighting
- Feature engineering (interaction features, charge ratios, etc.)
- Hyperparameter tuning using GridSearchCV
- Add categorical encoding instead of dropping useful features
- Try threshold tuning instead of default 0.5 decision boundary

=====================================================================
"""


 

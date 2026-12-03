from pathlib import Path
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import GroupKFold, RandomizedSearchCV

from preprocessing import (
    engineer_features,
    identify_feature_types,
    separate_features_target,
)
from train import load_data, build_logistic_model, build_random_forest_model, build_xgboost_model
from evaluation import classification_metrics, capacity_metrics

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

def tune_model(name, pipeline, params, X_train, y_train, groups, X_validation, y_validation, n_iter=50):    
       
        search = RandomizedSearchCV(
            estimator = pipeline,
            param_distributions = params,
            n_iter = n_iter,
            scoring="average_precision",
            cv = GroupKFold(n_splits=3),
            random_state=42,
            verbose=2,
            n_jobs=-1,
        )
    
        search.fit(X_train, y_train, groups=groups)
        return search
def main():
    train, validation = load_data()

    # patient IDs, so cross-validation keeps each patient in one fold
    groups = train["patient_nbr"]

    X_train, y_train = separate_features_target(train)
    X_validation, y_validation = separate_features_target(validation)

    X_train = engineer_features(X_train)
    X_validation = engineer_features(X_validation)

    categorical_columns, numerical_columns = identify_feature_types(X_train)

    # # ---- Logistic regression pipeline -----

    logistic_pipeline = build_logistic_model(categorical_columns, numerical_columns)
    logistic_params = {
        "classifier__C": loguniform(0.01, 10),
    }

    logistic_search = tune_model("Logistic Regression", logistic_pipeline, logistic_params, X_train, y_train, groups, X_validation, y_validation, n_iter=15)
    print("Best hyperparameters:", logistic_search.best_params_)
    print("Best CV pr_auc", logistic_search.best_score_)

    # score the best model on validation
    y_prob_logistic = logistic_search.best_estimator_.predict_proba(X_validation)[:, 1]
    classification_metrics("Tuned Logistic Regression", y_validation, y_prob_logistic)
    capacity_metrics("Tuned Logistic Regression", y_validation, y_prob_logistic)

    # # ---- Random forest pipeline -----
    # rf_pipeline = build_random_forest_model(categorical_columns, numerical_columns
    #                                         )
    # rf_pipeline.set_params(classifier__n_jobs=1)

    # rf_params = {
    #     "classifier__max_depth": [5, 10, 15, 20, None],
    #     "classifier__min_samples_leaf": [1, 5, 20, 50, 100],
    #     "classifier__max_features": ["sqrt", 0.3, 0.5],
    # }

    # rf_search = tune_model("Random Forest", rf_pipeline, rf_params, X_train, y_train, groups, X_validation, y_validation, n_iter=30)

    # print("Best hyperparameters:", rf_search.best_params_)
    # print("Best CV pr_auc", rf_search.best_score_)

    # # score the best model on validation
    # y_prob_rf = rf_search.best_estimator_.predict_proba(X_validation)[:, 1]
    # classification_metrics("Tuned Random Forest", y_validation, y_prob_rf)
    # capacity_metrics("Tuned Random Forest", y_validation, y_prob_rf)

    # ---- XGBoost pipeline -----
    xgb_pipeline = build_xgboost_model(categorical_columns, numerical_columns, y_train)
    xgb_pipeline.set_params(classifier__n_jobs=1)

    xgb_params = {
        "classifier__max_depth": randint(2, 8),
        "classifier__learning_rate": loguniform(0.01, 0.3),
        "classifier__n_estimators": randint(100, 800),
        "classifier__min_child_weight": randint(1, 20),
        "classifier__subsample": uniform(0.6, 0.4),
        "classifier__colsample_bytree": uniform(0.6, 0.4)
    }

    tuned_xgb_search = tune_model("XGBoost", xgb_pipeline, xgb_params, X_train, y_train, groups, X_validation, y_validation)

    print("Best hyperparameters:", tuned_xgb_search.best_params_)
    print("Best CV pr_auc", tuned_xgb_search.best_score_)

    # score the best model on validation
    y_prob_xgb = tuned_xgb_search.best_estimator_.predict_proba(X_validation)[:, 1]
    classification_metrics("Tuned XGBoost", y_validation, y_prob_xgb)
    capacity_metrics("Tuned XGBoost", y_validation, y_prob_xgb)

if __name__ == "__main__":
    main()

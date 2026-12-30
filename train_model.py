"""Train and compare the real-estate regression models."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

from utils.preprocessing import (
    DATASET_PATH,
    FEATURES,
    INDIA_LISTINGS_SOURCE,
    INDIA_SOURCE_LICENSE,
    INDIA_SOURCE_URL,
    MAX_INPUT_AREA,
    MIN_AREA_PER_BEDROOM,
    MAX_AREA_PER_BEDROOM,
    MIN_PRICE_PER_SQFT_INR,
    MAX_PRICE_PER_SQFT_INR,
    SPARSE_INPUT_AREA_START,
    UNION_TERRITORIES,
    SOURCE_LICENSE,
    SOURCE_MIRROR_URL,
    SOURCE_NAME,
    SOURCE_URL,
    SYNTHETIC_SOURCE,
    TARGET,
    build_preprocessor,
    load_dataset,
)


ROOT = Path(__file__).resolve().parent
MODELS_PATH = ROOT / "models"
REPORTS_PATH = ROOT / "reports"


def metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    percentage_errors = np.abs((actual - predicted) / np.where(actual != 0, actual, 1.0)) * 100
    return {
        "r2": float(r2_score(actual, predicted)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "median_percentage_error": float(np.median(percentage_errors)),
    }


def model_candidates():
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=12, min_samples_leaf=3, random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=120, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=120, learning_rate=0.05, max_depth=2, random_state=42
        ),
    }


def train_and_evaluate():
    data = load_dataset(DATASET_PATH)
    X = data[FEATURES]
    y = data[TARGET].astype(float)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_train_val, y_train_val, test_size=0.1875, random_state=42
    )

    candidates = model_candidates()
    validation_scores = {}
    fitted_validation_pipelines = {}
    for name, estimator in candidates.items():
        for label, wrapped_estimator in (
            (name, estimator),
            (
                f"Log target - {name}",
                TransformedTargetRegressor(
                    regressor=estimator,
                    func=np.log1p,
                    inverse_func=np.expm1,
                ),
            ),
        ):
            validation_pipeline = Pipeline(
                [("preprocessor", build_preprocessor()), ("model", wrapped_estimator)]
            )
            validation_pipeline.fit(X_train, y_train)
            fitted_validation_pipelines[label] = validation_pipeline
            validation_scores[label] = metrics(
                y_validation, validation_pipeline.predict(X_validation)
            )

    baseline_names = list(candidates)
    log_names = [f"Log target - {name}" for name in candidates]
    best_baseline_name = max(
        baseline_names, key=lambda name: validation_scores[name]["r2"]
    )
    best_log_name = max(log_names, key=lambda name: validation_scores[name]["r2"])
    baseline_validation = validation_scores[best_baseline_name]
    log_validation = validation_scores[best_log_name]
    log_improved = (
        log_validation["r2"] >= baseline_validation["r2"]
        and log_validation["mae"] <= baseline_validation["mae"]
        and log_validation["rmse"] <= baseline_validation["rmse"]
        and log_validation["median_percentage_error"]
        <= baseline_validation["median_percentage_error"]
    )
    best_name = best_log_name if log_improved else best_baseline_name
    results = {}
    fitted_models = {}
    for label in list(candidates) + log_names:
        if label.startswith("Log target - "):
            base_name = label.removeprefix("Log target - ")
            estimator = TransformedTargetRegressor(
                regressor=candidates[base_name],
                func=np.log1p,
                inverse_func=np.expm1,
            )
        else:
            estimator = candidates[label]
        pipeline = Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])
        pipeline.fit(X_train_val, y_train_val)
        fitted_models[label] = pipeline
        results[label] = {
            "validation": validation_scores[label],
            "training_plus_validation": metrics(y_train_val, pipeline.predict(X_train_val)),
            "testing": metrics(y_test, pipeline.predict(X_test)),
        }

    MODELS_PATH.mkdir(parents=True, exist_ok=True)
    REPORTS_PATH.mkdir(parents=True, exist_ok=True)
    best_pipeline = fitted_models[best_name]
    dump(best_pipeline, MODELS_PATH / "best_model.pkl")

    dataset_source = str(data["Data_Source"].mode().iloc[0])
    is_synthetic = dataset_source == SYNTHETIC_SOURCE
    is_india_listings = dataset_source == INDIA_LISTINGS_SOURCE
    state_coverage = {
        state: {
            "cities": sorted(group["City"].unique().tolist()),
            "listings": int(len(group)),
        }
        for state, group in data.groupby("State", sort=True)
    }
    if is_synthetic:
        limitations = [
            "The generated sample is synthetic and does not represent actual properties or market prices.",
            "Training and test metrics measure fit to the synthetic generator, not real-world accuracy.",
            "Predictions are demonstration outputs and are not a valuation, appraisal, or guarantee.",
            "All selected-city samples are synthetic and do not establish real-world city coverage or accuracy.",
        ]
    elif is_india_listings:
        limitations = [
            "Listings are historical asking prices, not verified completed-sale prices.",
            "The source has 81 city labels across 21 states and 3 union territories; it does not cover every Indian state or territory.",
            "Individual listing dates are not provided, so the data cannot establish current market prices or time-based accuracy.",
            "Estimates are not a professional valuation, sale guarantee, or financial advice.",
            "Property type is inferred from title text. About 98% of cleaned listings are Apartments, so property type has limited discriminative value.",
            "The cleaned dataset limits areas to 100-5,000 sq. ft. for accepted estimates; 3,000 sq. ft. and above has sparse coverage.",
        ]
    else:
        limitations = [
            "The historical source contains asking/listing prices, not verified completed-sale values.",
            "The 2018 source is not current market data and individual observation dates are undocumented.",
            "Predictions are estimates and are not a valuation, appraisal, or guarantee.",
            "The source covers Bengaluru only and uses the features present in that dataset.",
        ]
    metadata = {
        "best_model": best_name,
        "dataset_source": dataset_source,
        "dataset_label": (
            "Synthetic demo data - not market data"
            if is_synthetic
            else "India-wide historical property listings"
            if is_india_listings
            else "Historical Bengaluru house listings"
        ),
        "source_name": (
            "Generated local sample"
            if is_synthetic
            else "House Price by Juhi Bhojani (Kaggle)"
            if is_india_listings
            else SOURCE_NAME
        ),
        "source_url": INDIA_SOURCE_URL if is_india_listings else None if is_synthetic else SOURCE_URL,
        "source_mirror_url": None if is_synthetic or is_india_listings else SOURCE_MIRROR_URL,
        "source_license": (
            INDIA_SOURCE_LICENSE
            if is_india_listings
            else None
            if is_synthetic
            else SOURCE_LICENSE
        ),
        "data_period": (
            "Generated deterministically for software demonstration"
            if is_synthetic
            else "Published in 2023; individual listing dates are not provided"
            if is_india_listings
            else "Published in 2018; listing period is not fully documented"
        ),
        "target_semantics": (
            "Synthetic demonstration target; not a market price"
            if is_synthetic
            else "Historical advertised asking price converted to INR"
            if is_india_listings
            else "Source prices in ₹ lakh converted to INR"
        ),
        "dataset_rows": int(len(data)),
        "cleaning_limits": {
            "min_price_per_sqft_inr": MIN_PRICE_PER_SQFT_INR,
            "max_price_per_sqft_inr": MAX_PRICE_PER_SQFT_INR,
            "min_area_per_bedroom": MIN_AREA_PER_BEDROOM,
            "max_area_per_bedroom": MAX_AREA_PER_BEDROOM,
            "max_input_area": MAX_INPUT_AREA,
            "sparse_input_area_start": SPARSE_INPUT_AREA_START,
        },
        "state_group_count": int(data["State"].nunique()),
        "state_count": int(data.loc[~data["State"].isin(UNION_TERRITORIES), "State"].nunique()),
        "union_territory_count": int(
            data.loc[data["State"].isin(UNION_TERRITORIES), "State"].nunique()
        ),
        "city_count": int(data["City"].nunique()),
        "state_coverage": state_coverage,
        "features": FEATURES,
        "target": TARGET,
        "selection_metric": "validation R2, MAE, RMSE, and median percentage error",
        "target_transform_comparison": {
            "baseline_best_model": best_baseline_name,
            "baseline_validation": baseline_validation,
            "log_target_best_model": best_log_name,
            "log_target_validation": log_validation,
            "log_transform_kept": bool(log_improved),
        },
        "validation_metrics": validation_scores[best_name],
        "testing_metrics": results[best_name]["testing"],
        "limitations": limitations,
    }
    (MODELS_PATH / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    actual = y_test.to_numpy()
    predicted = best_pipeline.predict(X_test)
    fig, axis = plt.subplots(figsize=(8, 6))
    axis.scatter(actual / 1e7, predicted / 1e7, alpha=0.65, color="#315efb", edgecolors="white")
    bounds = [min(actual.min(), predicted.min()) / 1e7, max(actual.max(), predicted.max()) / 1e7]
    axis.plot(bounds, bounds, linestyle="--", color="#e08a3a", label="Ideal estimate")
    if is_synthetic:
        axis.set(
            title=f"Synthetic target vs predicted - {best_name}",
            xlabel="Synthetic target (INR crore)",
            ylabel="Predicted synthetic target (INR crore)",
        )
    elif is_india_listings:
        axis.set(
            title=f"Asking price vs predicted - {best_name}",
            xlabel="Asking price (INR crore)",
            ylabel="Predicted asking price (INR crore)",
        )
    else:
        axis.set(
            title=f"Asking price vs predicted - {best_name}",
            xlabel="Asking price (INR crore)",
            ylabel="Predicted price (INR crore)",
        )
    axis.legend()
    axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(REPORTS_PATH / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    lines = [
        "REAL ESTATE PRICE PREDICTION - MODEL EVALUATION",
        "=" * 58,
        f"Dataset: {metadata['dataset_source']} ({len(data)} rows)",
        f"Source: {metadata['source_name']} | license: {metadata['source_license'] or 'not applicable'}",
        f"Target: {metadata['target_semantics']}",
        "Split: 65% training / 15% validation / 20% held-out test; fixed random_state=42",
        "Preprocessing is fitted inside each pipeline on its training partition only.",
        "Selection: keep the log target only if validation R2 does not decrease and MAE, RMSE, "
        "and median percentage error do not increase versus the baseline. "
        "Choose the highest-validation-R2 model within the selected transform family; "
        "test metrics are reported after selection.",
        "Log target: compared only on validation metrics; no test metric is used for target-selection.",
        "Train+Val R2 is measured on the combined 80% partition used to refit each model.",
        (
            "Synthetic demo metrics are not evidence of real-world prediction accuracy."
            if is_synthetic
            else "Historic listing estimates are not current transaction prices or appraisals."
        ),
        "",
        f"{'Model':<22} {'Val R2':>9} {'Train+Val':>10} {'Test R2':>9} {'Test MAE':>14} {'Test RMSE':>14}",
        "-" * 82,
    ]
    for name, scores in results.items():
        lines.append(
            f"{name:<22} {scores['validation']['r2']:>9.4f} "
            f"{scores['training_plus_validation']['r2']:>10.4f} {scores['testing']['r2']:>9.4f} "
            f"₹{scores['testing']['mae']:>12,.0f} ₹{scores['testing']['rmse']:>12,.0f}"
        )
    lines.extend(
        [
            "",
            "Target-transform validation comparison",
            f"Baseline best: {best_baseline_name}",
            f"  R2={baseline_validation['r2']:.4f} MAE=INR {baseline_validation['mae']:,.0f} "
            f"RMSE=INR {baseline_validation['rmse']:,.0f} "
            f"Median pct error={baseline_validation['median_percentage_error']:.2f}%",
            f"Log-target best: {best_log_name}",
            f"  R2={log_validation['r2']:.4f} MAE=INR {log_validation['mae']:,.0f} "
            f"RMSE=INR {log_validation['rmse']:,.0f} "
            f"Median pct error={log_validation['median_percentage_error']:.2f}%",
            f"Log transform kept: {'yes' if log_improved else 'no'}",
            "",
            f"Selected model: {best_name}",
            (
                "Synthetic demo predictions do not represent actual properties or current market prices."
                if is_synthetic
                else "This historical listing dataset is not a source of current or verified sale prices."
            ),
        ]
    )
    (REPORTS_PATH / "model_evaluation.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(line.replace("₹", "INR ") for line in lines))
    return metadata


if __name__ == "__main__":
    train_and_evaluate()

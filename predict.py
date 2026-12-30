"""Reusable, validated prediction interface."""

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd
from joblib import load

from utils.preprocessing import (
    DATASET_PATH,
    FEATURES,
    MAX_INPUT_AREA,
    MIN_AREA_PER_BEDROOM,
    SPARSE_INPUT_AREA_START,
    get_city_options,
    get_property_type_options,
    load_dataset,
)


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.pkl"
METADATA_PATH = ROOT / "models" / "model_metadata.json"
LIMITS = {
    "Area": (100, MAX_INPUT_AREA),
    "Bedrooms": (1, 20),
    "Bathrooms": (1, 30),
    "Balconies": (0, 20),
}


class InputValidationError(ValueError):
    """Raised when submitted property details are invalid."""


@lru_cache(maxsize=1)
def dataset_options():
    dataset = load_dataset(DATASET_PATH)
    return get_city_options(dataset), get_property_type_options(dataset)


def validate_features(payload):
    if not isinstance(payload, dict):
        raise InputValidationError("Provide property details as an object.")
    missing = [field for field in FEATURES if field not in payload]
    if missing:
        raise InputValidationError(f"Missing required fields: {', '.join(missing)}.")
    features = {field: payload[field] for field in FEATURES}
    for field in ("State", "City", "Property_Type"):
        if not isinstance(features[field], str) or not features[field].strip():
            raise InputValidationError(f"{field.replace('_', ' ')} is required.")
        features[field] = features[field].strip()

    cities_by_state, property_types = dataset_options()
    if features["State"] not in cities_by_state:
        raise InputValidationError("Choose a state or union territory available in the dataset.")
    if features["City"] not in cities_by_state[features["State"]]:
        raise InputValidationError("Choose a city listed for the selected state or union territory.")
    if features["Property_Type"] not in property_types:
        raise InputValidationError("Choose an area type listed in the dataset.")

    for field, (minimum, maximum) in LIMITS.items():
        value = features[field]
        if isinstance(value, bool):
            raise InputValidationError(f"{field} must be a whole number between {minimum} and {maximum}.")
        try:
            numeric = float(value)
        except (TypeError, ValueError) as error:
            raise InputValidationError(
                f"{field} must be a whole number between {minimum} and {maximum}."
            ) from error
        if not numeric.is_integer() or not minimum <= numeric <= maximum:
            raise InputValidationError(f"{field} must be a whole number between {minimum} and {maximum}.")
        features[field] = int(numeric)
    minimum_area = features["Bedrooms"] * MIN_AREA_PER_BEDROOM
    if features["Area"] < minimum_area:
        raise InputValidationError(
            f"At least {minimum_area:,} sq. ft. is required for "
            f"{features['Bedrooms']} bedrooms."
        )
    return features


@lru_cache(maxsize=2)
def _load_model(model_path):
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Trained model not found at {path}. Run train_model.py first.")
    return load(path)


def predict_price(payload, model_path=MODEL_PATH):
    features = validate_features(payload)
    model = _load_model(str(Path(model_path).resolve()))
    row = pd.DataFrame([{field: features[field] for field in FEATURES}])
    price = float(model.predict(row)[0])
    return max(price, 0.0), features


def load_metadata(metadata_path=METADATA_PATH):
    path = Path(metadata_path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))

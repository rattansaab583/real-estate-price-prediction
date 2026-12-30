"""Dataset normalization and train-only preprocessing helpers."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "dataset" / "india_house_prices_clean.csv"
RAW_DATASET_PATH = ROOT / "dataset" / "bengaluru_house_prices_source.csv"
INDIA_RAW_DATASET_PATH = ROOT / "dataset" / "india_house_prices_source.csv"
CITY_NAME = "Bengaluru"
SYNTHETIC_SOURCE = "SYNTHETIC_DEVELOPMENT_SAMPLE"
INDIA_LISTINGS_SOURCE = "KAGGLE_INDIA_PROPERTY_LISTINGS_2023"
MAX_PRICE_PER_SQFT_INR = 100_000
MIN_PRICE_PER_SQFT_INR = 1_000
MIN_AREA_PER_BEDROOM = 150
MAX_AREA_PER_BEDROOM = 2_000
MAX_INPUT_AREA = 5_000
SPARSE_INPUT_AREA_START = 3_000
UNION_TERRITORIES = {"Chandigarh", "Delhi", "Puducherry"}
SYNTHETIC_STATE_CITIES = {
    "Karnataka": "Bengaluru",
    "Delhi": "New Delhi",
    "Maharashtra": "Mumbai",
    "Tamil Nadu": "Chennai",
    "Telangana": "Hyderabad",
    "West Bengal": "Kolkata",
    "Gujarat": "Ahmedabad",
    "Punjab": "Mohali",
}
LOCATION_STATE_MAP = {
    "agra": "Uttar Pradesh", "ahmadnagar": "Maharashtra", "ahmedabad": "Gujarat",
    "allahabad": "Uttar Pradesh", "aurangabad": "Maharashtra", "badlapur": "Maharashtra",
    "bangalore": "Karnataka", "belgaum": "Karnataka", "bhiwadi": "Rajasthan",
    "bhiwandi": "Maharashtra", "bhopal": "Madhya Pradesh", "bhubaneswar": "Odisha",
    "chandigarh": "Chandigarh", "chennai": "Tamil Nadu", "coimbatore": "Tamil Nadu",
    "dehradun": "Uttarakhand", "durgapur": "West Bengal", "ernakulam": "Kerala",
    "faridabad": "Haryana", "ghaziabad": "Uttar Pradesh", "goa": "Goa",
    "greater-noida": "Uttar Pradesh", "guntur": "Andhra Pradesh", "gurgaon": "Haryana",
    "guwahati": "Assam", "gwalior": "Madhya Pradesh", "haridwar": "Uttarakhand",
    "hyderabad": "Telangana", "indore": "Madhya Pradesh", "jabalpur": "Madhya Pradesh",
    "jaipur": "Rajasthan", "jamshedpur": "Jharkhand", "jodhpur": "Rajasthan",
    "kalyan": "Maharashtra", "kanpur": "Uttar Pradesh", "kochi": "Kerala",
    "kolkata": "West Bengal", "kozhikode": "Kerala", "lucknow": "Uttar Pradesh",
    "ludhiana": "Punjab", "madurai": "Tamil Nadu", "mangalore": "Karnataka",
    "mohali": "Punjab", "mumbai": "Maharashtra", "mysore": "Karnataka",
    "nagpur": "Maharashtra", "nashik": "Maharashtra", "navi-mumbai": "Maharashtra",
    "navsari": "Gujarat", "nellore": "Andhra Pradesh", "new-delhi": "Delhi",
    "noida": "Uttar Pradesh", "palakkad": "Kerala", "palghar": "Maharashtra",
    "panchkula": "Haryana", "patna": "Bihar", "pondicherry": "Puducherry",
    "pune": "Maharashtra", "raipur": "Chhattisgarh", "rajahmundry": "Andhra Pradesh",
    "ranchi": "Jharkhand", "satara": "Maharashtra", "shimla": "Himachal Pradesh",
    "siliguri": "West Bengal", "solapur": "Maharashtra", "sonipat": "Haryana",
    "surat": "Gujarat", "thane": "Maharashtra", "thrissur": "Kerala",
    "tirupati": "Andhra Pradesh", "trichy": "Tamil Nadu", "trivandrum": "Kerala",
    "udaipur": "Rajasthan", "udupi": "Karnataka", "vadodara": "Gujarat",
    "vapi": "Gujarat", "varanasi": "Uttar Pradesh", "vijayawada": "Andhra Pradesh",
    "visakhapatnam": "Andhra Pradesh", "vrindavan": "Uttar Pradesh", "zirakpur": "Punjab",
}
CITY_DISPLAY_NAMES = {
    "allahabad": "Prayagraj", "bangalore": "Bengaluru", "belgaum": "Belagavi",
    "mangalore": "Mangaluru", "mysore": "Mysuru", "new-delhi": "New Delhi",
    "pondicherry": "Puducherry", "trichy": "Tiruchirappalli", "trivandrum": "Thiruvananthapuram",
}
PUBLIC_SOURCE = "KAGGLE_BENGALURU_HOUSE_PRICE_CC0"
SOURCE_NAME = "Bengaluru House Price Data"
SOURCE_URL = "https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data"
SOURCE_MIRROR_URL = (
    "https://github.com/sbera7/Bengaluru-housing-price/blob/"
    "d559bb30da9f09f4c2bc64dd80e32cfd4e20ad36/Bengaluru_House_Data.csv"
)
SOURCE_LICENSE = "CC0 1.0 Universal (Public Domain)"
INDIA_SOURCE_URL = "https://www.kaggle.com/datasets/juhibhojani/house-price"
INDIA_SOURCE_LICENSE = "Community Data License Agreement - Sharing - Version 1.0"
NUMERIC_FEATURES = ["Area", "Bedrooms", "Bathrooms", "Balconies"]
CATEGORICAL_FEATURES = ["State", "City", "Property_Type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "Price_INR"
CANONICAL_COLUMNS = ["State", "City", "Property_Type"] + NUMERIC_FEATURES + [TARGET, "Data_Source"]


def clean_property_listings(frame):
    """Remove implausible listing values using explicit, reviewable limits."""
    cleaned = frame.copy()
    required = set(CANONICAL_COLUMNS)
    missing = required - set(cleaned.columns)
    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {', '.join(sorted(missing))}"
        )
    numeric = ["Area", "Bedrooms", "Bathrooms", "Balconies", TARGET]
    for column in numeric:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    cleaned = cleaned.dropna(subset=["State", "City", "Property_Type", "Area", "Bedrooms", TARGET])
    price_per_sqft = cleaned[TARGET].div(cleaned["Area"])
    area_per_bedroom = cleaned["Area"].div(cleaned["Bedrooms"])
    cleaned = cleaned.loc[
        cleaned["Area"].between(100, 100000)
        & cleaned["Bedrooms"].between(1, 20)
        & (cleaned["Bathrooms"].isna() | cleaned["Bathrooms"].between(1, 30))
        & (cleaned["Balconies"].isna() | cleaned["Balconies"].between(0, 20))
        & cleaned[TARGET].between(100_000, 5_000_000_000)
        & price_per_sqft.between(MIN_PRICE_PER_SQFT_INR, MAX_PRICE_PER_SQFT_INR)
        & area_per_bedroom.between(MIN_AREA_PER_BEDROOM, MAX_AREA_PER_BEDROOM)
    ].copy()
    cleaned = cleaned.drop_duplicates(subset=FEATURES + [TARGET])
    cleaned["Bedrooms"] = cleaned["Bedrooms"].astype(int)
    return cleaned


def build_preprocessor():
    """Build imputers, scaling, and one-hot encoding inside each model pipeline."""
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ]
    )


def _area_to_sqft(value):
    text = str(value).strip().lower().replace(",", "")
    numbers = re.findall(r"\d+(?:\.\d+)?", text)
    if not numbers:
        return np.nan

    amount = (
        (float(numbers[0]) + float(numbers[1])) / 2
        if "-" in text and len(numbers) > 1
        else float(numbers[0])
    )
    unit_factors = (
        (("sq. meter", "sq meter", "square meter", "sqm"), 10.7639104167),
        (("sq. yard", "sq yard", "square yard"), 9.0),
        (("acre",), 43560.0),
        (("perch",), 272.25),
        (("guntha",), 1089.0),
        (("cent",), 435.6),
        (("ground",), 2400.0),
    )
    for terms, factor in unit_factors:
        if any(term in text for term in terms):
            return amount * factor
    if re.search(r"[a-z]", text) and not any(
        unit in text for unit in ("sqft", "sq. ft", "sq ft", "square feet", "square foot")
    ):
        return np.nan
    return amount


def _bedrooms_from_size(value):
    match = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:bhk|rk|bedroom|bedrooms)\b", str(value), re.I)
    if not match:
        return np.nan
    return int(round(float(match.group(1))))


def _amount_to_inr(value):
    text = str(value).lower().replace(",", " ").strip()
    match = re.search(r"\d+(?:\.\d+)?", text)
    if not match:
        return np.nan
    amount = float(match.group())
    if re.search(r"\b(cr|crore|crores)\b", text):
        return amount * 10_000_000
    if re.search(r"\b(l|lac|lacs|lakh|lakhs)\b", text):
        return amount * 100_000
    return amount


def _location_key(value):
    return re.sub(r"[\s_]+", "-", str(value).strip().lower())


def _display_city(location):
    return CITY_DISPLAY_NAMES.get(location, location.replace("-", " ").title())


def _property_type_from_title(value):
    title = str(value).lower()
    if "plot" in title or "land" in title:
        return "Plot"
    if "villa" in title or "bungalow" in title:
        return "Villa"
    if (
        "independent house" in title
        or "house for sale" in title
        or "row house" in title
    ):
        return "Independent House"
    if "penthouse" in title:
        return "Penthouse"
    return "Apartment"


def normalize_india_dataset(raw_path=INDIA_RAW_DATASET_PATH, output_path=DATASET_PATH):
    """Normalize the licensed India listings CSV to the model's canonical schema."""
    raw_path = Path(raw_path)
    if not raw_path.exists():
        raise FileNotFoundError(f"India listings CSV is missing: {raw_path}")
    raw = pd.read_csv(raw_path, low_memory=False)
    required = {"Title", "Amount(in rupees)", "location", "Carpet Area", "Super Area"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"India listings CSV is missing columns: {', '.join(sorted(missing))}")
    if "Index" in raw.columns:
        raw = raw.drop_duplicates(subset=[column for column in raw.columns if column != "Index"])

    city_keys = raw["location"].map(_location_key)
    normalized = pd.DataFrame(
        {
            "State": city_keys.map(LOCATION_STATE_MAP),
            "City": city_keys.map(_display_city),
            "Property_Type": raw["Title"].map(_property_type_from_title),
            "Area": raw["Carpet Area"].map(_area_to_sqft).fillna(
                raw["Super Area"].map(_area_to_sqft)
            ),
            "Bedrooms": raw["Title"].map(_bedrooms_from_size),
            "Bathrooms": pd.to_numeric(raw.get("Bathroom"), errors="coerce"),
            "Balconies": pd.to_numeric(raw.get("Balcony"), errors="coerce"),
            "Price_INR": raw["Amount(in rupees)"].map(_amount_to_inr),
            "Data_Source": INDIA_LISTINGS_SOURCE,
        }
    )
    normalized = clean_property_listings(normalized)
    if len(normalized) < 1000:
        raise ValueError("Too few usable India listings remain after data cleaning.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    normalized[CANONICAL_COLUMNS].to_csv(output_path, index=False)
    return normalized[CANONICAL_COLUMNS]


def normalize_public_dataset(raw_path=RAW_DATASET_PATH, output_path=DATASET_PATH):
    """Normalize the retained Bengaluru source data to the canonical schema."""
    raw_path = Path(raw_path)
    if not raw_path.exists():
        raise FileNotFoundError(f"Public source CSV is missing: {raw_path}")
    raw = pd.read_csv(raw_path)
    required = {"area_type", "location", "size", "total_sqft", "bath", "balcony", "price"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Public dataset is missing columns: {', '.join(sorted(missing))}")

    normalized = pd.DataFrame(
        {
            "State": "Karnataka",
            "City": raw["location"].astype("string").str.strip(),
            "Property_Type": raw["area_type"].astype("string").str.split().str.join(" "),
            "Area": raw["total_sqft"].map(_area_to_sqft),
            "Bedrooms": raw["size"].map(_bedrooms_from_size),
            "Bathrooms": pd.to_numeric(raw["bath"], errors="coerce"),
            "Balconies": pd.to_numeric(raw["balcony"], errors="coerce"),
            "Price_INR": pd.to_numeric(raw["price"], errors="coerce") * 100_000,
            "Data_Source": PUBLIC_SOURCE,
        }
    )
    normalized["City"] = normalized["City"].replace("", pd.NA)
    normalized["Property_Type"] = normalized["Property_Type"].replace("", pd.NA)
    normalized = normalized.dropna(
        subset=["State", "City", "Property_Type", "Area", "Bedrooms", "Price_INR"]
    )
    normalized = normalized.loc[
        normalized["Area"].between(100, 100000)
        & normalized["Bedrooms"].between(1, 20)
        & (normalized["Bathrooms"].isna() | normalized["Bathrooms"].between(1, 30))
        & (normalized["Balconies"].isna() | normalized["Balconies"].between(0, 20))
        & (normalized["Price_INR"] > 0)
    ].copy()
    normalized["Bedrooms"] = normalized["Bedrooms"].astype(int)
    if len(normalized) < 30:
        raise ValueError("Too few usable property listings remain after data cleaning.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    normalized[CANONICAL_COLUMNS].to_csv(output_path, index=False)
    return normalized[CANONICAL_COLUMNS]


def create_synthetic_dataset(path: Path, rows: int = 720) -> pd.DataFrame:
    """Create deterministic, explicitly labelled data for the demo application."""
    rng = np.random.default_rng(2025)
    state_cities = list(SYNTHETIC_STATE_CITIES.items())
    city_price_factors = {
        "Bengaluru": 1.0,
        "New Delhi": 0.96,
        "Mumbai": 1.3,
        "Chennai": 0.85,
        "Hyderabad": 0.9,
        "Kolkata": 0.72,
        "Ahmedabad": 0.75,
        "Mohali": 0.8,
    }
    property_types = ["Apartment", "Independent House", "Plot", "Villa"]
    type_factors = [1.0, 0.94, 1.2, 0.9]
    data = []

    for row_index in range(rows):
        state, city = state_cities[row_index % len(state_cities)]
        type_index = int(rng.integers(0, len(property_types)))
        area = int(rng.integers(350, 2601))
        bedrooms = int(np.clip(round(area / 620 + rng.normal(0.35, 0.8)), 1, 5))
        bathrooms = float(np.clip(bedrooms + rng.integers(-1, 2), 1, 5))
        balconies = float(rng.integers(0, min(4, bedrooms + 1)))
        price = (
            area
            * 9000
            * city_price_factors[city]
            * type_factors[type_index]
        )
        price *= 1 + rng.normal(0, 0.1)
        data.append(
            {
                "State": state,
                "City": city,
                "Property_Type": property_types[type_index],
                "Area": area,
                "Bedrooms": bedrooms,
                "Bathrooms": bathrooms,
                "Balconies": balconies,
                "Price_INR": round(max(price, 500_000), 2),
                "Data_Source": SYNTHETIC_SOURCE,
            }
        )

    frame = pd.DataFrame(data, columns=CANONICAL_COLUMNS)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame


def load_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load canonical records and raise clearly when the required CSV is missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset CSV is missing: {path}")
    frame = pd.read_csv(path)
    if set(CANONICAL_COLUMNS).issubset(frame.columns):
        frame = clean_property_listings(frame)
        if len(frame) < 30:
            raise ValueError("Dataset must contain at least 30 rows with a target price.")
        return frame
    missing = set(CANONICAL_COLUMNS) - set(frame.columns)
    raise ValueError(
        f"Dataset is missing required columns: {', '.join(sorted(missing))}"
    )


def get_city_options(frame):
    """Return unique cities grouped by state for form validation."""
    return {
        state: sorted(group["City"].dropna().astype(str).unique().tolist())
        for state, group in frame.groupby("State")
    }


def get_property_type_options(frame):
    return sorted(frame["Property_Type"].dropna().astype(str).unique().tolist())

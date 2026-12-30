# EstateIQ — Real Estate Price Prediction System

## B.Tech Final-Year Project Technical Documentation

> **Scope and honesty note:** This document describes the code and generated reports currently present in this project. The active model is trained on historical advertised listings, not live market data or verified sale transactions. Model scores below are taken from `reports/model_evaluation.txt`; they are not claims of future or real-world accuracy.

## 1. Project Overview

EstateIQ is a local web application for exploring residential-property listing data and producing an indicative asking-price estimate. A user enters a property's state/union territory, city, property type, area, bedroom count, bathroom count, and balcony count. A saved scikit-learn regression pipeline predicts a price in INR. The application also displays dataset summaries and charts, and saves estimate records in SQLite.

The application is implemented with Flask and server-rendered Jinja templates. It is an academic/demo application, not a production valuation service.

### Objectives

- Prepare historical property listings in a consistent schema.
- Compare multiple regression algorithms using a validation set.
- Expose the selected trained pipeline through a web form and JSON API.
- Validate property inputs and restrict selections to locations/types represented by the loaded data.
- Display descriptive listing summaries and retain a local estimate history.
- Communicate the dataset's source, coverage, and limitations to users.

The navigation's **AI** badge is a UI label. The prediction itself is classical supervised machine learning; the project does not use a generative AI model or external AI service.

## 2. Problem Statement

Property asking prices vary with location, property type, size, and room counts. A user may want a quick, consistent reference estimate from those attributes. This project implements a regression workflow that learns associations from historical listings and returns an indicative model estimate.

The target is the advertised/listed asking price from the source data. The system does **not** predict a verified final transaction price, current market quote, appraisal, or guaranteed sale value. Listing dates are not available at row level, so the data cannot support a live or time-aware price estimate.

## 3. Implemented System Flow

```text
CSV source
   │
   ├─ normalize / clean ──> canonical CSV (State, City, features, INR target)
   │                              │
   │                              ├─> train and compare 4 regression pipelines
   │                              │       └─> selected joblib pipeline + metadata/reports
   │                              │
   │                              └─> SQLite property catalogue
   │
Browser ──> Flask/Jinja web app ──> validate form/API payload
                                      │
                                      ├─> saved scikit-learn pipeline ──> estimate
                                      └─> SQLite ──> save and display estimate history
```

### User-facing request flow

1. A visitor is redirected to the login page for protected application routes.
2. The visitor creates a local account at `/register` or signs in at `/login`.
3. The user opens the estimator and submits property details.
4. Flask validates field presence, integer ranges, and supported state/city/property type.
5. `predict.py` creates a one-row pandas DataFrame in the model's expected feature order.
6. The saved pipeline preprocesses the row and predicts a price. Negative outputs are clamped to zero.
7. Flask computes price per square foot, saves the estimate in SQLite, and renders the result.
8. The dashboard, history, and market-analysis pages query SQLite for the saved catalogue and estimates.

## 4. Architecture

### Frontend

- `templates/` contains Jinja HTML templates. `base.html` supplies the main authenticated layout and navigation.
- Bootstrap 5.3.3 and Bootstrap Icons are loaded from CDNs.
- IBM Plex fonts are requested from Google Fonts.
- `static/css/style.css` defines the application layout, components, responsive rules, and login page styling.
- `static/js/script.js` initializes Chart.js charts, filters city options when a state is selected, and controls the small-screen navigation menu.
- Chart.js 4.4.7 renders charts from JSON data embedded in the page.
- `templates/login.html` is a standalone sign-in/registration view.

Because Bootstrap, icons, Chart.js, and fonts are loaded from external CDNs, their visual assets may not load when the browser has no network access. The Flask application itself runs locally.

### Backend

- `app.py` creates the Flask app, loads the dataset, initializes SQLite, registers routes, and provides request/session handling.
- `predict.py` validates model inputs, loads the saved model, and runs prediction.
- `utils/preprocessing.py` contains source-specific normalizers, schema constants, dataset loading, and the model preprocessor.
- `train_model.py` trains candidate pipelines, chooses a model, and writes model metadata and evaluation artifacts.
- `utils/database.py` creates and queries SQLite tables for the catalogue, users, and prediction history.

### Main routes

| Route | Methods | Function |
|---|---|---|
| `/login` | GET, POST | Render sign-in form and authenticate a local account |
| `/register` | GET, POST | Render registration form and create a local account |
| `/logout` | POST | Clear the session |
| `/`, `/dashboard` | GET | Dataset overview, summaries, charts, and recent estimates |
| `/predict` | GET, POST | Render estimator and process a form prediction |
| `/api/predict` | POST | Accept JSON input and return a prediction JSON object |
| `/history` | GET | Display saved predictions |
| `/history/<id>` | GET | Display one saved prediction |
| `/history/<id>/delete` | POST | Delete a saved prediction |
| `/market-analysis` | GET | Display descriptive price and city charts |
| `/about` | GET | Display data, method, coverage, and limitations |

The 404 handler renders the not-found template. Web pages outside login/registration/static endpoints require a session. An unauthenticated API request receives HTTP 401; an unauthenticated browser request is redirected to login.

## 5. Technologies and Libraries

| Technology | Use in this project |
|---|---|
| Python | Application, data processing, and model training |
| Flask | HTTP routes, sessions, request validation, and template rendering |
| Jinja | Server-rendered HTML templates |
| pandas, NumPy | CSV processing, tabular input, and numerical operations |
| scikit-learn | Preprocessing pipelines, regression estimators, splitting, and metrics |
| joblib | Persisting/loading the selected fitted pipeline |
| SQLite (`sqlite3`) | Local property catalogue, user records, and prediction history |
| Werkzeug security helpers | Password hashing and password verification |
| Matplotlib | Static actual-vs-predicted evaluation plot |
| Bootstrap, Bootstrap Icons | Frontend layout and icons, loaded from CDNs |
| Chart.js | Browser-rendered descriptive charts, loaded from a CDN |

The dependency ranges are listed in `requirements.txt`. No JavaScript package manager or frontend build step is required.

## 6. Dataset

### Active source

The current model metadata identifies the active source as **House Price by Juhi Bhojani**, published on Kaggle in 2023:

- Source page: <https://www.kaggle.com/datasets/juhibhojani/house-price>
- License recorded in metadata: Community Data License Agreement - Sharing - Version 1.0
- Raw file expected by the normalizer: `dataset/india_house_prices_source.csv`
- Active normalized model input: `dataset/india_house_prices_clean.csv`
- Raw source size documented by the project: 187,531 rows and 81 city labels.
- Current model metadata: 58,686 normalized rows, 81 cities, 21 states, and 3 union territories (24 state/UT groups total).

The source does not provide row-level listing dates. It is historical advertised-price data, not a live feed or transaction registry. The 24 groups are not all Indian states/union territories. Check the source license before redistributing source data or derivatives.

The workspace also contains a Bengaluru source CSV and a Bengaluru-specific normalizer. That is a retained alternate source path; it is **not** the active model input indicated by current metadata. The retained synthetic sample is not the active model input.

### Source fields and canonical model columns

The India normalizer requires source columns `Title`, `Amount(in rupees)`, `location`, `Carpet Area`, and `Super Area`. It optionally reads `Bathroom`, `Balcony`, and `Index`.

The normalized CSV has the following canonical columns:

| Canonical column | Meaning | Model input? |
|---|---|---:|
| `State` | State or union territory inferred from the source location label | Yes |
| `City` | Normalized city display name | Yes |
| `Property_Type` | Coarse property type derived from the listing title | Yes |
| `Area` | Area in square feet | Yes |
| `Bedrooms` | Bedroom count parsed from the title | Yes |
| `Bathrooms` | Bathroom count; may be missing | Yes |
| `Balconies` | Balcony count; may be missing | Yes |
| `Price_INR` | Asking-price target converted to INR | Target |
| `Data_Source` | Dataset provenance identifier | No |

The Bengaluru alternate normalizer expects fields such as `area_type`, `location`, `size`, `total_sqft`, `bath`, `balcony`, and `price`. The application model still uses the shared canonical columns.

## 7. Data Preprocessing

The India normalizer in `utils/preprocessing.py` performs these operations:

1. Reads the raw CSV with pandas and checks required columns.
2. Removes exact duplicate raw rows while ignoring the source `Index` column, if present.
3. Normalizes location labels and maps supported city keys to state/UT names; display names such as Bangalore/Bengaluru and Allahabad/Prayagraj are standardized.
4. Infers `Property_Type` from title text: plot/land, villa, independent house, penthouse, or apartment as the default category.
5. Converts area strings to square feet. Carpet area is preferred; super area is used if carpet area cannot be parsed. Recognized units include square metres, square yards, acres, perch, guntha, cents, and grounds; numeric ranges are averaged.
6. Parses bedroom counts from BHK/RK/bedroom patterns in titles.
7. Converts asking-price strings to INR. Crore values are multiplied by 10,000,000 and lakh values by 100,000.
8. Converts bathroom and balcony fields to numeric values where present.
9. Drops rows missing state, city, property type, area, bedrooms, or target price.
10. Keeps rows with area 100–100,000 sq. ft., 1–20 bedrooms, 1–30 bathrooms when known, 0–20 balconies when known, INR 100,000–5,000,000,000 asking price, and at most INR 500,000 per sq. ft.
11. Removes duplicate rows on model features plus target and writes the canonical CSV.
12. Fails explicitly if fewer than 1,000 usable India listings remain.

During model fitting, preprocessing is inside each scikit-learn pipeline:

- Numeric features: median imputation, then `StandardScaler`.
- Categorical features: most-frequent imputation, then `OneHotEncoder(handle_unknown="ignore")`.
- `ColumnTransformer` applies the respective operations to their feature sets.

Keeping preprocessing in the fitted pipeline means the same transformations are applied at inference time. The pipeline is fitted only on its training partition during candidate evaluation, avoiding fitting the imputers/encoder on validation/test data.

## 8. Machine-Learning Method

### Target and inputs

The target is `Price_INR`, a numeric regression target. The seven input columns are:

- Numeric: `Area`, `Bedrooms`, `Bathrooms`, `Balconies`
- Categorical: `State`, `City`, `Property_Type`

### Candidate algorithms

`train_model.py` compares four regressors:

| Algorithm | Configured settings in code |
|---|---|
| Linear Regression | scikit-learn `LinearRegression()` |
| Decision Tree | `max_depth=12`, `min_samples_leaf=3`, `random_state=42` |
| Random Forest | `n_estimators=120`, `min_samples_leaf=2`, `random_state=42`, `n_jobs=-1` |
| Gradient Boosting | `n_estimators=120`, `learning_rate=0.05`, `max_depth=2`, `random_state=42` |

### Model selection

The project selects the candidate with the highest validation R-squared (`R²`). The generated report records Random Forest as the selected model because it has the highest validation R² among these four candidates. The selected fitted pipeline is saved as `models/best_model.pkl`.

This is the repository's implemented selection rule—not a claim that Random Forest is always best for property estimation. The selected model is a conventional regression ensemble; there is no neural network or generative AI component.

### Train/validation/test protocol

With 58,686 rows and the fixed `random_state=42`:

- 20% is held out as test data.
- The remaining 80% is split into 65% of the full dataset for training and 15% for validation.
- Candidate validation pipelines fit on the training partition and are scored on the validation partition.
- After selecting a model, each candidate pipeline is refitted on the combined training+validation 80% partition; test metrics are calculated on the untouched 20% test partition.
- The split is random, not chronological, because source listing dates are unavailable.

### Reported metrics

Values below are the current contents of `reports/model_evaluation.txt`:

| Model | Validation R² | Train+validation R² | Test R² | Test MAE (INR) | Test RMSE (INR) |
|---|---:|---:|---:|---:|---:|
| Linear Regression | 0.3846 | 0.4270 | 0.4488 | 4,896,918 | 10,862,994 |
| Decision Tree | 0.5755 | 0.8284 | 0.6336 | 3,509,263 | 8,857,214 |
| Random Forest (**selected**) | **0.6654** | 0.8779 | **0.7254** | **3,042,288** | **7,667,276** |
| Gradient Boosting | 0.6303 | 0.6582 | 0.6626 | 3,733,903 | 8,498,358 |

**Metric interpretation:**

- `R²` measures explained variance relative to a constant-mean baseline; it is not classification accuracy or a promise of percentage correctness.
- `MAE` is the mean absolute error in INR on the test split.
- `RMSE` is the square root of mean squared error in INR and penalizes larger errors more strongly.
- These values describe a random held-out sample of historical listings. They do not measure error against today's prices or completed sale transactions.

The trainer also writes `reports/actual_vs_predicted.png`, a scatter plot of test targets and predictions in INR crore, with a dashed ideal-estimate line. It is an evaluation chart, not a screenshot of the web interface.

## 9. Actual Prediction Workflow

### Browser form

1. `/predict` serves state, city, property-type, area, bedroom, bathroom, and balcony controls.
2. State/city/property type options are derived from the currently loaded canonical dataset.
3. The browser submits a form POST to `/predict`.
4. `predict_price()` calls `validate_features()`:
   - Payload must be a mapping.
   - Every model input must be present.
   - State, city, and property type must be non-empty strings and must exist in the loaded dataset options.
   - Area must be a whole number from 100 through 100,000.
   - Bedrooms: 1–20; bathrooms: 1–30; balconies: 0–20. All must be whole numbers.
5. The fitted pipeline predicts from a one-row DataFrame. Its result is converted to float and clamped to a minimum of zero.
6. The application computes `price_per_sqft = predicted_price / Area`, saves the result, and displays the INR estimate and disclaimer.

### JSON API

`POST /api/predict` accepts JSON using the same feature names, for example:

```json
{
  "State": "Maharashtra",
  "City": "Mumbai",
  "Property_Type": "Apartment",
  "Area": 800,
  "Bedrooms": 2,
  "Bathrooms": 2,
  "Balconies": 1
}
```

The API response shape is:

```json
{
  "id": 123,
  "predicted_price_inr": 0.0,
  "price_per_sqft_inr": 0.0,
  "property": {
    "State": "Maharashtra",
    "City": "Mumbai",
    "Property_Type": "Apartment",
    "Area": 800,
    "Bedrooms": 2,
    "Bathrooms": 2,
    "Balconies": 1
  },
  "disclaimer": "Estimate based on historical advertised listings; not a live or verified transaction price."
}
```

The numeric values above are placeholders illustrating the response schema, **not an actual model result**. Successful predictions are saved in the history. Invalid JSON or fields produce HTTP 400; missing model files produce HTTP 503; unexpected prediction failures are logged and return HTTP 500; unauthenticated API requests receive HTTP 401.

## 10. Database Structure

The app uses a local SQLite database at `database.db` by default. `utils/database.py` initializes three tables:

### `properties`

| Column | Type/role |
|---|---|
| `id` | Integer primary key |
| `state`, `city`, `property_type` | Text catalogue fields |
| `area` | Real area in square feet |
| `bedrooms` | Integer bedroom count |
| `bathrooms`, `balconies` | Nullable real values |
| `price_inr` | Real historical asking price |
| `data_source` | Text provenance identifier |

The table is loaded from the active normalized CSV during app startup; existing catalogue rows are cleared and repopulated when that CSV is available.

### `predictions`

| Column | Type/role |
|---|---|
| `id` | Integer primary key |
| `features_json` | Submitted model features serialized as JSON text |
| `predicted_price` | Model output |
| `price_per_sqft` | Output divided by area |
| `created_at` | Local timezone-aware ISO timestamp |
| `model_source` | Dataset/model provenance identifier; defaults to `UNKNOWN` for older records |

### `users`

| Column | Type/role |
|---|---|
| `id` | Integer primary key |
| `username` | Unique, case-insensitive text username |
| `password_hash` | Werkzeug-generated password hash; plaintext password is not stored |
| `created_at` | Local timezone-aware ISO timestamp |

The app uses parameterized SQL for database operations. There is no `user_id` foreign key on predictions, so prediction history is shared by authenticated users of this local app rather than isolated per account.

## 11. Login and Registration

Login and registration are implemented in `app.py`, `utils/database.py`, and `templates/login.html`.

- `/register` accepts username, password, and password confirmation.
- Username must contain at least 3 characters; password must contain at least 8 characters.
- Duplicate usernames are rejected case-insensitively.
- Passwords are stored as hashes using Werkzeug's security helpers.
- `/login` verifies credentials and places the user id/name in Flask's signed session cookie.
- `/logout` clears the session and redirects to login.
- Normal app routes require a session; `/login`, `/register`, and static assets are public.

**Deployment limitations:** Set `SECRET_KEY` explicitly in shared environments. The development server binds to `127.0.0.1`; use a production WSGI server and production session controls before public deployment.

## 12. Modules and Functionalities

| File/module | Implemented responsibilities |
|---|---|
| `app.py` | App factory, dataset-derived form options, session gate, authentication endpoints, dashboard, estimator form/API, history, deletion, market analysis, 404 |
| `predict.py` | Feature validation, dataset option caching, joblib model loading, one-row inference, metadata loading |
| `train_model.py` | Candidate regressors, data splitting, metric calculation, validation selection, model persistence, metadata, evaluation report, plot |
| `utils/preprocessing.py` | Source constants, location/area/price/title parsing, India/Bengaluru normalization, synthetic fallback generation, canonical dataset loading, city/type options, preprocessing pipeline |
| `utils/database.py` | SQLite connection handling, schema initialization, user registration/authentication, prediction persistence, dashboard aggregates, chart data |
| `templates/base.html` | Shared authenticated navigation, header, messages, footer |
| `templates/login.html` | Sign-in and create-account UI |
| `templates/dashboard.html` | Dataset overview, summary cards, charts, recent estimates |
| `templates/predict.html` | Property form, validation messages, estimate output |
| `templates/history.html` | Estimate history, detail view, delete action |
| `templates/market_analysis.html` | Descriptive chart view |
| `templates/about.html` | Method, provenance, source coverage, limitations |
| `templates/index.html` | Not-found page template |
| `static/css/style.css` | Visual styling and responsive layout |
| `static/js/script.js` | Chart rendering and navigation/form interactions |
| `tests/test_app.py` | Route, dataset coverage, auth gate, API validation/prediction, and persistence tests |

## 13. Project Folder Structure

```text
real estate price prediction/
├── app.py
├── predict.py
├── train_model.py
├── requirements.txt
├── README.md
├── PROJECT_DOCUMENTATION.md
├── database.db
├── dataset/
│   ├── india_house_prices_source.csv
│   ├── india_house_prices_clean.csv
│   ├── bengaluru_house_prices_source.csv
├── models/
│   ├── best_model.pkl
│   └── model_metadata.json
├── reports/
│   ├── model_evaluation.txt
│   └── actual_vs_predicted.png
├── templates/
│   ├── base.html
│   ├── login.html
│   ├── dashboard.html
│   ├── predict.html
│   ├── history.html
│   ├── market_analysis.html
│   ├── about.html
│   └── index.html
├── static/
│   ├── css/style.css
│   └── js/script.js
├── tests/
│   └── test_app.py
└── utils/
    ├── __init__.py
    ├── database.py
    └── preprocessing.py
```

The active data/model files are present in the described workspace. No synthetic development CSV is required for normal operation.

## 14. Screens and Output Evidence

The project contains an evaluation plot at `reports/actual_vs_predicted.png`; it is generated by model training and is not a browser screenshot. The implemented interface includes:

- **Login/register:** account access and account creation forms.
- **Dashboard:** records count, average asking price/rate, saved estimate count, asking-price distribution, city averages, and recent predictions.
- **Price estimator:** location/property form and, after submission, an estimate card showing price, price per sq. ft., key inputs, and a historical-data disclaimer.
- **Estimate history:** saved inputs, price, creation time, details, and delete action.
- **Dataset analysis:** price-band and city-average charts.
- **Method and data:** source, coverage, model method, and caveats.

The API request and response schema in §9 are examples of the implemented I/O format. The response's numbers there are placeholders; the actual estimate depends on the loaded model and submitted features.

## 15. Advantages

- End-to-end implementation from CSV normalization through web inference and persistence.
- Shared training/inference preprocessing pipeline reduces transformation mismatch.
- Input validation restricts categorical options to supported data values and checks numeric ranges.
- Four candidate regression algorithms are evaluated with a held-out test split.
- Dataset source, license, geographic coverage, and non-live nature are visible in app documentation.
- Local SQLite storage keeps the catalogue, accounts, and estimate history in one application database.
- Test coverage exercises important routes, authentication gating, API validation, prediction persistence, and dataset expectations.

## 16. Limitations

- Data is historical asking-price listings from a 2023 publication; no row-level dates are supplied. It cannot provide a current/live estimate.
- Asking prices are not verified transaction prices; stale, duplicated, miscategorized, or inaccurate advertisements can remain.
- Coverage is limited to 81 city labels, 21 states, and 3 union territories; it is not nationwide coverage.
- Features omit neighborhood-level location, property condition, floor, age, legal status, amenities, ownership, and negotiation context.
- Random splitting can put similar listings in both training and test partitions; it does not measure future-time generalization.
- Random Forest test R² of 0.7254 and test MAE of INR 3,042,288 are sample metrics, not guarantees. Error size is material and can vary by location/price range.
- No automatic data refresh or live property-price API is implemented.
- When `SECRET_KEY` is absent, the app generates a random process key and warns in logs; set it explicitly to preserve sessions across restarts.
- Current app startup uses Flask's development server configuration and should not be treated as production deployment.

## 17. Future Scope (Not Currently Implemented)

These are suggestions, not existing features:

- Obtain appropriately licensed recent listings or verified sale-price data and preserve observation dates.
- Add time-based validation and evaluate drift and regional error segments.
- Improve feature representation with neighborhood-level and property-condition attributes where reliable data exists.
- Provide prediction intervals and segment-specific model evaluation rather than only a point estimate.
- Add scheduled, auditable dataset refresh and retraining workflow.
- Add CSRF protection, configurable secret management, password reset/rate limiting, and per-account authorization.
- Deploy behind a production WSGI server and HTTPS after security review.
- Add real screenshots, accessibility checks, and broader automated tests if required for project submission.

## 18. Installation and Execution (Windows)

Open PowerShell or the VS Code integrated terminal in the project directory:

```powershell
cd "C:\Users\ratta\OneDrive\Desktop\real estate price prediction"
```

Create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install packages:

```powershell
python -m pip install -r requirements.txt
```

If `dataset/india_house_prices_clean.csv` needs to be regenerated and the raw source CSV is available:

```powershell
python -c "from utils.preprocessing import normalize_india_dataset; normalize_india_dataset()"
```

Train models and regenerate model/evaluation artifacts:

```powershell
python train_model.py
```

Run the test suite:

```powershell
python -m unittest discover -s tests -v
```

Start the local app:

```powershell
python app.py
```

Open <http://127.0.0.1:5000>, create an account at `/register`, then sign in. The Flask development-server warning is expected during local development. Keep the terminal open while using the app; press **Ctrl+C** in that terminal to stop it.

### Generated artifacts

Running `train_model.py` writes/updates:

- `models/best_model.pkl`
- `models/model_metadata.json`
- `reports/model_evaluation.txt`
- `reports/actual_vs_predicted.png`

Starting the app initializes or refreshes the `properties` catalogue from the configured normalized CSV and creates SQLite tables if needed. If the configured canonical dataset file is missing, `load_dataset()` can create an explicitly labelled synthetic development dataset; do not confuse that fallback with real listing evidence.

## 19. Viva Summary

**What does the system do?** It predicts an indicative INR asking price from a property's location, type, area, and room counts using a trained supervised regression model.

**Which model is used?** The current saved model is Random Forest Regression. Four models are compared, and the one with the highest validation R² is selected.

**What does the reported 0.7254 mean?** It is the selected model's R² on a random 20% held-out test split. It is not 72.54% classification accuracy or a guarantee that an estimate is within 27.46% of the actual price.

**Is the estimate live?** No. It is based on historical asking-price listings published in 2023, without listing dates; it is neither a live quote nor a verified sale price.

**How is login implemented?** Local registration stores a Werkzeug password hash in SQLite; Flask session state gates application routes. This is a local academic implementation and is not production-hardened.

**Where is the model stored?** As a joblib-serialized scikit-learn preprocessing-and-regression pipeline at `models/best_model.pkl`.

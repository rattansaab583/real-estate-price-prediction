# EstateIQ

EstateIQ is a Flask and scikit-learn academic project for viewing historical property listings and producing indicative asking-price estimates.

## Setup

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Set a persistent secret key before running in a shared environment:

```powershell
$env:SECRET_KEY = "replace-with-a-long-random-value"
```

The active model input is `dataset/india_house_prices_clean.csv`. It combines the India-wide 2023 listings with a 2023 99acres listing sample. The original India raw CSV is included locally; the 99acres source archive is not committed because its raw files include contact and listing-link fields. To rebuild the combined CSV, download the source archive from [Kaggle](https://www.kaggle.com/datasets/arvanshul/gurgaon-real-estate-99acres-com), place it at `dataset/india_99acres_source.zip`, then run:

```powershell
python -c "from utils.preprocessing import normalize_all_datasets; normalize_all_datasets()"
```

The cleaned 99acres rows retain source property types, price, area, city, and selected property features; contact names, images, map details, and listing URLs are excluded. Both listing datasets are provided under the [Community Data License Agreement - Sharing 1.0](https://cdla.dev/sharing-1-0/); source attribution is retained in the app and model report. The 99acres data adds Apartments, Builder Floors, Independent House / Villa, and Plots in a limited set of city markets. Plot records have no room counts, which are handled as not applicable. Category coverage is uneven, and every price is a historical asking price, not a verified sale price.

## Train

```powershell
python train_model.py
```

Training writes `models/best_model.pkl`, `models/model_metadata.json`, and files under `reports/`. Model and target-transform selection uses validation partitions only; the held-out test split is for reporting.

The original feature-free Random Forest baseline test R² of 0.741 (MAE INR 3,005,282) was measured on the India-only data returned by `load_dataset()`, which filtered listings to INR 1,000–100,000 per sq. ft. before the train/test split. It is not the score for the expanded multi-source dataset. Current model metrics are written to `reports/model_evaluation.txt`.

The model also uses source-provided society, furnishing, transaction, and floor details when available. Society is a sparse proxy for a society or locality; missing or unfamiliar values are handled as unknown/infrequent. Property-type labels for the India-wide source are interpreted from listing titles, while 99acres types come from the source's explicit property-type field.

## Run

```powershell
python app.py
```

Open `http://127.0.0.1:5000` and create a local account or sign in. Prediction history is private to the logged-in user.

## Deploy publicly

The repository includes a Render Blueprint (`render.yaml`). Push the repository to GitHub, open it in Render, and choose **New > Blueprint**, then select this repository. Render assigns an HTTPS URL such as `https://estateiq.onrender.com`.

## Test

```powershell
python -m unittest discover -s tests -v
```

## API CSRF

GET a page or the application login page to obtain a Flask-WTF token, then send it to `/api/predict` as:

```text
X-CSRFToken: <token>
```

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

The active model input is `dataset/india_house_prices_clean.csv`. If it is missing or stale, prepare it from the raw Kaggle CSV:

```powershell
python -c "from utils.preprocessing import normalize_india_dataset; normalize_india_dataset()"
```

## Train

```powershell
python train_model.py
```

Training writes `models/best_model.pkl`, `models/model_metadata.json`, and files under `reports/`. Model and target-transform selection uses validation partitions only; the held-out test split is for reporting.

## Run

```powershell
python app.py
```

Open `http://127.0.0.1:5000` and create a local account or sign in. Prediction history is private to the logged-in user.

## Test

```powershell
python -m unittest discover -s tests -v
```

## API CSRF

GET a page or the application login page to obtain a Flask-WTF token, then send it to `/api/predict` as:

```text
X-CSRFToken: <token>
```

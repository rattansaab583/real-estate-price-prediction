"""Flask web application for transparent residential property estimates."""

import logging
import os
import secrets
from pathlib import Path
from urllib.parse import urlsplit

from flask import Flask, flash, jsonify, redirect, render_template, request, session, url_for
from flask_wtf.csrf import CSRFProtect, validate_csrf
from wtforms import ValidationError

from predict import (
    InputValidationError,
    load_metadata,
    predict_price,
    property_type_coverage_warning,
)
from utils.database import (
    authenticate_user,
    chart_data,
    create_user,
    dashboard_stats,
    delete_prediction,
    get_prediction,
    initialize_database,
    list_predictions,
    save_prediction,
)
from utils.preprocessing import (
    DATASET_PATH,
    INDIA_LISTINGS_SOURCE,
    SYNTHETIC_SOURCE,
    get_city_options,
    get_property_type_locations,
    get_property_type_options,
    load_dataset,
    MAX_INPUT_AREA,
    SPARSE_INPUT_AREA_START,
)


ROOT = Path(__file__).resolve().parent
csrf = CSRFProtect()


def is_safe_local_redirect(target):
    if not target or not target.startswith("/") or target.startswith("//"):
        return False
    if "\\" in target or "\r" in target or "\n" in target:
        return False
    parsed = urlsplit(target)
    return not parsed.scheme and not parsed.netloc


def create_app(test_config=None):
    app = Flask(__name__)
    secret_key = os.environ.get("SECRET_KEY")
    if not secret_key:
        secret_key = secrets.token_hex(32)
        app.logger.warning(
            "SECRET_KEY is not set. Using a random process key; sessions will not survive restarts."
        )
    app.config.update(
        SECRET_KEY=secret_key,
        DATABASE=str(ROOT / "database.db"),
        DATASET=str(DATASET_PATH),
    )
    if test_config:
        app.config.update(test_config)
    csrf.init_app(app)
    Path(app.config["DATASET"]).parent.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(Path(app.config["DATASET"]))
    app.config["CITIES_BY_STATE"] = get_city_options(dataset)
    app.config["PROPERTY_TYPES"] = get_property_type_options(dataset)
    app.config["PROPERTY_TYPE_LOCATIONS"] = get_property_type_locations(dataset)
    app.config["FURNISHING_OPTIONS"] = sorted(dataset["Furnishing"].unique())
    app.config["TRANSACTION_OPTIONS"] = sorted(dataset["Transaction"].unique())
    initialize_database(app.config["DATABASE"], app.config["DATASET"])
    app.jinja_env.filters["inr"] = lambda value: f"₹{float(value or 0):,.0f}"

    @app.before_request
    def require_login():
        public_endpoints = {"login", "register", "static"}
        if request.endpoint in public_endpoints:
            return None
        if "user" not in session:
            if request.path.startswith("/api/"):
                return jsonify({"error": "Authentication required."}), 401
            return redirect(url_for("login", next=request.full_path.rstrip("?")))
        return None

    @app.context_processor
    def shared_context():
        metadata = load_metadata()
        return {
            "cities_by_state": app.config["CITIES_BY_STATE"],
            "property_types": app.config["PROPERTY_TYPES"],
            "property_type_locations": app.config["PROPERTY_TYPE_LOCATIONS"],
            "furnishing_options": app.config["FURNISHING_OPTIONS"],
            "transaction_options": app.config["TRANSACTION_OPTIONS"],
            "model_metadata": metadata,
            "current_user": session.get("user"),
            "dataset_is_synthetic": metadata.get(
                "is_synthetic", metadata.get("dataset_source") == SYNTHETIC_SOURCE
            ),
            "dataset_is_india_listings": metadata.get(
                "contains_india_listings",
                metadata.get("dataset_source") == INDIA_LISTINGS_SOURCE,
            ),
            "dataset_is_99acres_listings": metadata.get(
                "contains_99acres_listings", False
            ),
            "max_input_area": MAX_INPUT_AREA,
            "sparse_input_area_start": SPARSE_INPUT_AREA_START,
        }

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if "user" in session:
            return redirect(url_for("dashboard"))
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            user = authenticate_user(app.config["DATABASE"], username, password)
            if user is None:
                flash("Invalid username or password.", "error")
            else:
                session.clear()
                session["user"] = user
                session.permanent = True
                next_url = request.args.get("next")
                if is_safe_local_redirect(next_url):
                    return redirect(next_url)
                return redirect(url_for("dashboard"))
        return render_template("login.html", mode="login")

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if "user" in session:
            return redirect(url_for("dashboard"))
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            confirm_password = request.form.get("confirm_password", "")
            if password != confirm_password:
                flash("Passwords do not match.", "error")
            else:
                try:
                    create_user(app.config["DATABASE"], username, password)
                    flash("Account created. You can now sign in.", "success")
                    return redirect(url_for("login"))
                except ValueError as error:
                    flash(str(error), "error")
        return render_template("login.html", mode="register")

    @app.post("/logout")
    def logout():
        session.clear()
        flash("You have been signed out.", "success")
        return redirect(url_for("login"))

    @app.get("/")
    @app.get("/dashboard")
    def dashboard():
        user_id = session["user"]["id"]
        stats = dashboard_stats(app.config["DATABASE"], user_id)
        recent = list_predictions(app.config["DATABASE"], user_id, limit=5)
        charts = chart_data(app.config["DATABASE"])
        return render_template("dashboard.html", stats=stats, recent=recent, charts=charts)

    @app.route("/predict", methods=["GET", "POST"])
    def predict():
        result = None
        form_data = request.form.to_dict()
        if request.method == "POST":
            try:
                price, features = predict_price(form_data)
                coverage_warning = property_type_coverage_warning(features)
                prediction_id = save_prediction(
                    app.config["DATABASE"],
                    session["user"]["id"],
                    features,
                    price,
                    load_metadata().get("dataset_source", "UNKNOWN"),
                )
                result = {
                    "id": prediction_id,
                    "price": price,
                    "price_per_sqft": price / features["Area"],
                    "features": features,
                    "sparse_area_warning": features["Area"] >= SPARSE_INPUT_AREA_START,
                    "coverage_warning": coverage_warning,
                }
            except InputValidationError as error:
                flash(str(error), "error")
            except FileNotFoundError as error:
                flash(str(error), "error")
            except (OSError, ValueError) as error:
                app.logger.exception("Prediction failed")
                flash(f"Prediction could not be completed: {error}", "error")
        return render_template("predict.html", result=result, form_data=form_data)

    @csrf.exempt
    @app.post("/api/predict")
    def api_predict():
        try:
            validate_csrf(request.headers.get("X-CSRFToken"))
        except ValidationError:
            return jsonify({"error": "CSRF validation failed."}), 400
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({"error": "Request body must be valid JSON."}), 400
        try:
            price, features = predict_price(payload)
        except InputValidationError as error:
            return jsonify({"error": str(error)}), 400
        except FileNotFoundError as error:
            return jsonify({"error": str(error)}), 503
        except (OSError, ValueError) as error:
            app.logger.exception("API prediction failed")
            return jsonify({"error": f"Prediction could not be completed: {error}"}), 500
        metadata = load_metadata()
        prediction_id = save_prediction(
            app.config["DATABASE"],
            session["user"]["id"],
            features,
            price,
            metadata.get("dataset_source", "UNKNOWN"),
        )
        is_synthetic = metadata.get(
            "is_synthetic", metadata.get("dataset_source") == SYNTHETIC_SOURCE
        )
        is_india_listings = metadata.get(
            "contains_india_listings",
            metadata.get("dataset_source") == INDIA_LISTINGS_SOURCE,
        )
        is_99acres_listings = metadata.get("contains_99acres_listings", False)
        coverage_warning = property_type_coverage_warning(features)
        disclaimer = (
            "Synthetic demo output only; it is not based on real property prices or a market valuation."
            if is_synthetic
            else "Estimate based on historical 2023 advertised listings; it may not reflect current prices and is not a verified transaction price."
            if is_india_listings or is_99acres_listings
            else "Estimate only; not a guaranteed market price or professional valuation."
        )
        if coverage_warning:
            disclaimer = f"{disclaimer} {coverage_warning}"
        return jsonify(
            {
                "id": prediction_id,
                "predicted_price_inr": round(price, 2),
                "price_per_sqft_inr": round(price / features["Area"], 2),
                "property": features,
                "sparse_area_warning": features["Area"] >= SPARSE_INPUT_AREA_START,
                "is_extrapolated": coverage_warning is not None,
                "coverage_warning": coverage_warning,
                "disclaimer": disclaimer,
            }
        )

    @app.get("/history")
    def history():
        return render_template(
            "history.html",
            predictions=list_predictions(app.config["DATABASE"], session["user"]["id"]),
        )

    @app.get("/history/<int:prediction_id>")
    def prediction_detail(prediction_id):
        prediction = get_prediction(
            app.config["DATABASE"], prediction_id, session["user"]["id"]
        )
        if prediction is None:
            flash("That prediction record was not found.", "error")
            return redirect(url_for("history"))
        return render_template("history.html", predictions=[prediction], selected=prediction)

    @app.post("/history/<int:prediction_id>/delete")
    def remove_prediction(prediction_id):
        if not delete_prediction(
            app.config["DATABASE"], prediction_id, session["user"]["id"]
        ):
            flash("That prediction record was not found.", "error")
        else:
            flash("Prediction record deleted.", "success")
        return redirect(url_for("history"))

    @app.get("/market-analysis")
    def market_analysis():
        user_id = session["user"]["id"]
        return render_template(
            "market_analysis.html",
            charts=chart_data(app.config["DATABASE"]),
            stats=dashboard_stats(app.config["DATABASE"], user_id),
        )

    @app.get("/about")
    def about():
        return render_template("about.html")

    @app.errorhandler(404)
    def not_found(_error):
        return render_template("index.html", page_title="Page not found"), 404

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "5000")),
        debug=False,
        use_reloader=False,
    )

"""SQLite persistence for the property catalogue and prediction history."""

import json
import hashlib
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from werkzeug.security import check_password_hash, generate_password_hash


@contextmanager
def get_connection(db_path):
    connection = sqlite3.connect(str(db_path))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database(db_path, dataset_path=None):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with get_connection(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS properties (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                state TEXT NOT NULL,
                city TEXT NOT NULL,
                property_type TEXT NOT NULL,
                area REAL NOT NULL,
                bedrooms INTEGER NOT NULL,
                bathrooms REAL,
                balconies REAL,
                price_inr REAL NOT NULL,
                data_source TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                features_json TEXT NOT NULL,
                predicted_price REAL NOT NULL,
                price_per_sqft REAL NOT NULL,
                created_at TEXT NOT NULL,
                model_source TEXT NOT NULL DEFAULT 'UNKNOWN'
            );
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        prediction_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(predictions)").fetchall()
        }
        if "model_source" not in prediction_columns:
            connection.execute(
                "ALTER TABLE predictions ADD COLUMN model_source TEXT NOT NULL DEFAULT 'UNKNOWN'"
            )
        prediction_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(predictions)").fetchall()
        }
        if "user_id" not in prediction_columns:
            connection.execute("ALTER TABLE predictions ADD COLUMN user_id INTEGER")

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS dataset_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )

        if dataset_path and Path(dataset_path).exists():
            import csv

            dataset_file_path = Path(dataset_path)
            dataset_hash = hashlib.sha256(dataset_file_path.read_bytes()).hexdigest()
            metadata = connection.execute(
                "SELECT value FROM dataset_metadata WHERE key = 'properties_hash'"
            ).fetchone()
            if metadata and metadata["value"] == dataset_hash:
                return

            with open(dataset_path, newline="", encoding="utf-8") as dataset_file:
                reader = csv.DictReader(dataset_file)
                catalog = list(reader)
            connection.execute("DELETE FROM properties")
            if catalog:
                connection.executemany(
                    """
                    INSERT INTO properties (
                        state, city, property_type, area, bedrooms, bathrooms,
                        balconies, price_inr, data_source
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            row["State"], row["City"], row["Property_Type"],
                            float(row["Area"]), int(row["Bedrooms"]),
                            float(row["Bathrooms"]) if row["Bathrooms"] else None,
                            float(row["Balconies"]) if row["Balconies"] else None,
                            float(row["Price_INR"]),
                            row.get("Data_Source", "UNKNOWN"),
                        )
                        for row in catalog
                    ],
                )
            connection.execute(
                """
                INSERT INTO dataset_metadata (key, value) VALUES ('properties_hash', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (dataset_hash,),
            )


def create_user(db_path, username, password):
    username = username.strip()
    if len(username) < 3:
        raise ValueError("Username must be at least 3 characters.")
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    created_at = datetime.now().astimezone().isoformat(timespec="seconds")
    with get_connection(db_path) as connection:
        try:
            cursor = connection.execute(
                "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                (username, generate_password_hash(password), created_at),
            )
            return cursor.lastrowid
        except sqlite3.IntegrityError as error:
            raise ValueError("That username is already in use.") from error


def authenticate_user(db_path, username, password):
    with get_connection(db_path) as connection:
        row = connection.execute(
            "SELECT id, username, password_hash FROM users WHERE username = ? COLLATE NOCASE",
            (username.strip(),),
        ).fetchone()
    if row is None or not check_password_hash(row["password_hash"], password):
        return None
    return {"id": row["id"], "username": row["username"]}


def save_prediction(db_path, user_id, features, predicted_price, model_source="UNKNOWN"):
    created_at = datetime.now().astimezone().isoformat(timespec="seconds")
    with get_connection(db_path) as connection:
        cursor = connection.execute(
            "INSERT INTO predictions (features_json, predicted_price, price_per_sqft, created_at, model_source, user_id) VALUES (?, ?, ?, ?, ?, ?)",
            (
                json.dumps(features, ensure_ascii=False),
                float(predicted_price),
                float(predicted_price) / float(features["Area"]),
                created_at,
                model_source,
                int(user_id),
            ),
        )
        return cursor.lastrowid


def list_predictions(db_path, user_id, limit=100):
    with get_connection(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM predictions WHERE user_id = ? ORDER BY created_at DESC, id DESC LIMIT ?",
            (int(user_id), limit),
        ).fetchall()
    results = []
    for row in rows:
        item = dict(row)
        item["features"] = json.loads(item.pop("features_json"))
        item["legacy"] = bool(
            {"Age", "Parking", "Furnishing"} & set(item["features"])
        )
        results.append(item)
    return results


def get_prediction(db_path, prediction_id, user_id):
    with get_connection(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM predictions WHERE id = ? AND user_id = ?",
            (prediction_id, int(user_id)),
        ).fetchone()
    if row is None:
        return None
    item = dict(row)
    item["features"] = json.loads(item.pop("features_json"))
    item["legacy"] = bool({"Age", "Parking", "Furnishing"} & set(item["features"]))
    return item


def delete_prediction(db_path, prediction_id, user_id):
    with get_connection(db_path) as connection:
        cursor = connection.execute(
            "DELETE FROM predictions WHERE id = ? AND user_id = ?",
            (prediction_id, int(user_id)),
        )
        return cursor.rowcount > 0


def dashboard_stats(db_path, user_id):
    with get_connection(db_path) as connection:
        properties = connection.execute(
            "SELECT COUNT(*) AS count, AVG(price_inr) AS avg_price, AVG(price_inr / area) AS avg_rate FROM properties"
        ).fetchone()
        predictions = connection.execute(
            "SELECT COUNT(*) FROM predictions WHERE user_id = ?",
            (int(user_id),),
        ).fetchone()[0]
    return {
        "property_count": properties["count"],
        "average_price": properties["avg_price"] or 0,
        "average_rate": properties["avg_rate"] or 0,
        "prediction_count": predictions,
    }


def chart_data(db_path):
    with get_connection(db_path) as connection:
        distribution = connection.execute(
            """
            SELECT CASE
                WHEN price_inr < 5000000 THEN 'Under ₹50L'
                WHEN price_inr < 10000000 THEN '₹50L–₹1Cr'
                WHEN price_inr < 20000000 THEN '₹1Cr–₹2Cr'
                ELSE '₹2Cr+'
            END AS band, COUNT(*) AS count
            FROM properties GROUP BY band
            """
        ).fetchall()
        locations = connection.execute(
            "SELECT state, city, AVG(price_inr) AS average_price FROM properties GROUP BY state, city ORDER BY average_price DESC LIMIT 10"
        ).fetchall()
    return {
        "distribution": [{"label": row["band"], "value": row["count"]} for row in distribution],
        "locations": [
            {
                "label": f"{row['city']}, {row['state']}",
                "value": row["average_price"],
            }
            for row in locations
        ],
    }

import re
import tempfile
import unittest
from pathlib import Path
from urllib.parse import quote

from app import create_app
from utils.database import (
    authenticate_user,
    delete_prediction,
    get_prediction,
    list_predictions,
    save_prediction,
)
from utils.preprocessing import (
    INDIA_LISTINGS_SOURCE,
    MAX_INPUT_AREA,
    _property_type_from_title,
    load_dataset,
)


VALID_PROPERTY = {
    "State": "Karnataka",
    "City": "Bengaluru",
    "Property_Type": "Apartment",
    "Area": 1200,
    "Bedrooms": 2,
    "Bathrooms": 2,
    "Balconies": 1,
}


def csrf_token(client, page="/predict"):
    response = client.get(page)
    match = re.search(
        rb'name="csrf_token"[^>]*value="([^"]+)"',
        response.data,
    )
    if not match:
        raise AssertionError("CSRF token was not rendered")
    return match.group(1).decode("utf-8")


class RealEstateAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.database_path = str(Path(cls.temp_dir.name) / "test.db")
        cls.app = create_app(
            {"TESTING": True, "DATABASE": cls.database_path, "SECRET_KEY": "test-key"}
        )
        cls.client = cls.app.test_client()

        register_token = csrf_token(cls.client, "/register")
        register = cls.client.post(
            "/register",
            data={
                "username": "testuser",
                "password": "test-password",
                "confirm_password": "test-password",
                "csrf_token": register_token,
            },
        )
        assert register.status_code == 302
        login_token = csrf_token(cls.client, "/login")
        login = cls.client.post(
            "/login",
            data={
                "username": "testuser",
                "password": "test-password",
                "csrf_token": login_token,
            },
        )
        assert login.status_code == 302
        cls.user_a = authenticate_user(
            cls.database_path, "testuser", "test-password"
        )

        cls.client_b = cls.app.test_client()
        register_token = csrf_token(cls.client_b, "/register")
        cls.client_b.post(
            "/register",
            data={
                "username": "otheruser",
                "password": "other-password",
                "confirm_password": "other-password",
                "csrf_token": register_token,
            },
        )
        login_token = csrf_token(cls.client_b, "/login")
        cls.client_b.post(
            "/login",
            data={
                "username": "otheruser",
                "password": "other-password",
                "csrf_token": login_token,
            },
        )
        cls.user_b = authenticate_user(
            cls.database_path, "otheruser", "other-password"
        )

    def api_post(self, client, payload):
        token = csrf_token(client, "/predict")
        return client.post(
            "/api/predict",
            json=payload,
            headers={"X-CSRFToken": token},
        )

    def test_login_is_required_before_app_routes(self):
        logged_out_client = self.app.test_client()
        self.assertEqual(logged_out_client.get("/dashboard").status_code, 302)
        self.assertTrue(
            logged_out_client.get("/dashboard").location.endswith(
                "/login?next=/dashboard"
            )
        )
        api = logged_out_client.post("/api/predict", json=VALID_PROPERTY)
        self.assertEqual(api.status_code, 401)

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def test_dashboard_and_information_routes(self):
        for route in (
            "/",
            "/dashboard",
            "/market-analysis",
            "/about",
            "/predict",
            "/history",
        ):
            with self.subTest(route=route):
                self.assertEqual(self.client.get(route).status_code, 200)

    def test_active_dataset_has_documented_india_coverage(self):
        dataset = load_dataset()
        self.assertGreater(len(dataset), 50_000)
        self.assertEqual(int(dataset.duplicated().sum()), 0)
        self.assertEqual(set(dataset["Data_Source"]), {INDIA_LISTINGS_SOURCE})
        self.assertEqual(dataset["State"].nunique(), 24)
        self.assertEqual(dataset["City"].nunique(), 81)
        self.assertLessEqual(
            (dataset["Price_INR"] / dataset["Area"]).max(), 500_000
        )
        dashboard = self.client.get("/")
        self.assertIn(b"Historical asking-price listings", dashboard.data)
        about_page = self.client.get("/about")
        self.assertIn(b"not verified completed-sale prices", about_page.data)
        predict_page = self.client.get("/predict")
        self.assertIn(b'name="State"', predict_page.data)
        self.assertIn(b'value="Maharashtra"', predict_page.data)

    def test_json_prediction_persists_and_can_be_deleted(self):
        response = self.api_post(self.client, VALID_PROPERTY)
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertGreater(body["predicted_price_inr"], 0)

        detail = self.client.get(f"/history/{body['id']}")
        self.assertEqual(detail.status_code, 200)
        token = csrf_token(self.client, "/history")
        deleted = self.client.post(
            f"/history/{body['id']}/delete",
            data={"csrf_token": token},
        )
        self.assertEqual(deleted.status_code, 302)

    def test_prediction_form_saves_state_and_city(self):
        token = csrf_token(self.client, "/predict")
        response = self.client.post(
            "/predict",
            data=dict(VALID_PROPERTY, csrf_token=token),
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"ESTIMATE SAVED", response.data)

    def test_area_per_bedroom_validation_applies_to_api_and_form(self):
        too_small = dict(VALID_PROPERTY, Area=300, Bedrooms=5)
        predictions_before = list_predictions(self.database_path, self.user_a["id"])
        api_response = self.api_post(self.client, too_small)
        self.assertEqual(api_response.status_code, 400)
        self.assertIn("750 sq. ft.", api_response.get_json()["error"])
        self.assertEqual(
            list_predictions(self.database_path, self.user_a["id"]),
            predictions_before,
        )

        accepted = dict(VALID_PROPERTY, Area=750, Bedrooms=5)
        api_response = self.api_post(self.client, accepted)
        self.assertEqual(api_response.status_code, 200)
        prediction_id = api_response.get_json()["id"]
        self.assertTrue(
            delete_prediction(
                self.database_path, prediction_id, self.user_a["id"]
            )
        )

        token = csrf_token(self.client, "/predict")
        form_response = self.client.post(
            "/predict",
            data=dict(too_small, csrf_token=token),
        )
        self.assertEqual(form_response.status_code, 200)
        self.assertIn(
            b"At least 750 sq. ft. is required for 5 bedrooms.",
            form_response.data,
        )

    def test_user_cannot_view_or_delete_another_users_prediction(self):
        response = self.api_post(self.client, VALID_PROPERTY)
        prediction_id = response.get_json()["id"]

        self.assertEqual(
            self.client_b.get(f"/history/{prediction_id}").status_code,
            302,
        )
        token = csrf_token(self.client_b, "/history")
        deleted = self.client_b.post(
            f"/history/{prediction_id}/delete",
            data={"csrf_token": token},
        )
        self.assertEqual(deleted.status_code, 302)
        self.assertIsNotNone(
            get_prediction(
                self.database_path, prediction_id, self.user_a["id"]
            )
        )

    def test_unsafe_login_redirects_are_rejected(self):
        for unsafe in ("//evil.example/path", "/\\evil.example/path"):
            logged_out = self.app.test_client()
            token = csrf_token(logged_out, "/login")
            response = logged_out.post(
                "/login?next=" + quote(unsafe, safe=""),
                data={
                    "username": "testuser",
                    "password": "test-password",
                    "csrf_token": token,
                },
            )
            self.assertEqual(
                response.status_code,
                302,
                f"unsafe redirect {unsafe!r} was not rejected",
            )
            self.assertTrue(
                response.location and response.location.endswith("/dashboard"),
                f"unsafe redirect {unsafe!r} used location {response.location}",
            )

    def test_posts_without_csrf_token_fail(self):
        register_response = self.app.test_client().post(
            "/register",
            data={
                "username": "nocsrftest",
                "password": "test-password",
                "confirm_password": "test-password",
            },
        )
        self.assertEqual(register_response.status_code, 400)

        predict_response = self.app.test_client().post(
            "/predict",
            data=VALID_PROPERTY,
        )
        self.assertIn(predict_response.status_code, (400, 302))
        api_response = self.client.post("/api/predict", json=VALID_PROPERTY)
        self.assertEqual(api_response.status_code, 400)

    def test_database_prediction_helpers_are_user_scoped(self):
        prediction_id = save_prediction(
            self.database_path,
            self.user_a["id"],
            VALID_PROPERTY,
            12_000_000,
            INDIA_LISTINGS_SOURCE,
        )
        saved = get_prediction(
            self.database_path, prediction_id, self.user_a["id"]
        )
        self.assertEqual(saved["features"], VALID_PROPERTY)
        self.assertEqual(saved["model_source"], INDIA_LISTINGS_SOURCE)
        self.assertAlmostEqual(saved["price_per_sqft"], 10_000)
        self.assertIsNone(
            get_prediction(
                self.database_path, prediction_id, self.user_b["id"]
            )
        )
        self.assertFalse(
            delete_prediction(
                self.database_path, prediction_id, self.user_b["id"]
            )
        )
        self.assertTrue(
            delete_prediction(
                self.database_path, prediction_id, self.user_a["id"]
            )
        )

    def test_api_rejects_unknown_state_and_wrong_city_state_pair(self):
        unknown = dict(
            VALID_PROPERTY,
            State="Arunachal Pradesh",
            City="Itanagar",
        )
        self.assertEqual(
            self.api_post(self.client, unknown).status_code,
            400,
        )
        mismatch = dict(
            VALID_PROPERTY,
            State="Punjab",
            City="Mumbai",
        )
        self.assertEqual(
            self.api_post(self.client, mismatch).status_code,
            400,
        )

    def test_invalid_api_input_is_rejected(self):
        invalid = dict(VALID_PROPERTY, Area=-1)
        response = self.api_post(self.client, invalid)
        self.assertEqual(response.status_code, 400)
        self.assertIn("Area", response.get_json()["error"])

        invalid = dict(VALID_PROPERTY, City="Unknown City")
        self.assertEqual(
            self.api_post(self.client, invalid).status_code,
            400,
        )

    def test_cleaned_dataset_limits_and_property_title_classification(self):
        dataset = load_dataset()
        price_per_sqft = dataset["Price_INR"] / dataset["Area"]
        area_per_bedroom = dataset["Area"] / dataset["Bedrooms"]
        self.assertGreaterEqual(price_per_sqft.min(), 1000)
        self.assertLessEqual(price_per_sqft.max(), 100000)
        self.assertGreaterEqual(area_per_bedroom.min(), 150)
        self.assertLessEqual(area_per_bedroom.max(), 2000)
        self.assertEqual(_property_type_from_title("Luxury 3 BHK Villa"), "Villa")
        self.assertEqual(_property_type_from_title("Premium 2 BHK Bungalow"), "Villa")
        self.assertEqual(_property_type_from_title("Residential Plot for Sale"), "Plot")
        self.assertEqual(_property_type_from_title("Independent House for Sale"), "Independent House")

    def test_area_above_supported_maximum_is_rejected(self):
        too_large = dict(VALID_PROPERTY, Area=MAX_INPUT_AREA + 1)
        response = self.api_post(self.client, too_large)
        self.assertEqual(response.status_code, 400)
        self.assertIn("Area", response.get_json()["error"])

    def test_sparse_area_warning_is_returned(self):
        sparse = dict(VALID_PROPERTY, Area=3000)
        response = self.api_post(self.client, sparse)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["sparse_area_warning"])


if __name__ == "__main__":
    unittest.main()

"""Automated verification suite for OralGuard (Colab & local compatible).

Runs cleanly via either:
  pytest tests/test_oralguard.py -v
OR standalone without pytest:
  python tests/test_oralguard.py

Covers:
  1. Dataset loading (Roboflow _classes.csv structure)
  2. Image preprocessing (Random Forest 382-D & MobileNetV2 224x224x3)
  3. Invalid/tiny/oversized/bad-MIME image validation
  4. Model loading & prediction (real saved model if present, else synthetic RF check)
  5. SQLite database CRUD, stats, and concurrent write safety
  6. FastAPI API endpoints (health, models, screen, result, history, stats)
  7. Invalid image API rejection (400/413)
  8. 4 simultaneous concurrent requests
  9. Request/result mapping verification
 10. Strict session isolation verification

NOTE: Tests requiring four physical Android phones on Wi-Fi/internet cannot be
automated inside Colab and must be executed manually using the checklist in
documentation/README.md.
"""

from __future__ import annotations

import csv
import io
import json
import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(os.getenv("ORALGUARD_PROJECT_DIR", Path(__file__).resolve().parent.parent))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.database import ScreeningDatabase
from backend.inference import (
    CNN_IMAGE_SIZE,
    ModelService,
    extract_rf_features_from_pil,
    map_class_to_risk,
    preprocess_for_mobilenetv2,
    validate_and_load_image,
)


def _make_rgb_bytes(color=(180, 90, 90), size=(128, 128), fmt="JPEG") -> bytes:
    img = Image.new("RGB", size, color=color)
    # Add small spatial variation so edge/gradient features are non-trivial
    arr = np.asarray(img).copy()
    arr[: size[1] // 2, : size[0] // 2, 0] = min(255, color[0] + 35)
    arr[size[1] // 2 :, size[0] // 2 :, 2] = max(0, color[2] - 35)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


def _create_dummy_rf_bundle(tmp_dir: Path) -> Path:
    """Create a tiny real RandomForest + metadata bundle for isolated API tests."""
    classes = ["Benign", "Normal", "OPMD", "OSCC"]
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 382)).astype(np.float32)
    y = np.repeat(np.arange(len(classes)), 10)
    scaler = StandardScaler().fit(X)
    clf = RandomForestClassifier(n_estimators=15, random_state=42)
    clf.fit(scaler.transform(X), y)

    model_path = tmp_dir / "rf_test_model.joblib"
    scaler_path = tmp_dir / "rf_test_scaler.joblib"
    joblib.dump(clf, model_path)
    joblib.dump(scaler, scaler_path)

    meta = {
        "model_name": "RandomForest-UnitTest",
        "model_type": "random_forest",
        "model_path": str(model_path),
        "scaler_path": str(scaler_path),
        "class_names": classes,
        "selected_by": "unit_test",
        "selection_metric": "macro_f1",
        "test_metrics": {"accuracy": 0.0, "f1_macro": 0.0},
    }
    meta_path = tmp_dir / "selected_model_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta_path


class TestOralGuardCore(unittest.TestCase):
    def test_01_dataset_loading_if_present(self) -> None:
        """Verify Roboflow _classes.csv or split CSVs parse cleanly when dataset exists."""
        dataset_dir = Path(os.getenv("ORALGUARD_DATASET_DIR", PROJECT_ROOT))
        robo_csv = dataset_dir / "train" / "_classes.csv"
        if not robo_csv.exists():
            self.skipTest(f"Dataset CSV not found at {robo_csv}")
        with open(robo_csv, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertGreater(len(rows), 0)
        self.assertIn("filename", rows[0])
        sample_img_path = dataset_dir / "train" / rows[0]["filename"].strip()
        self.assertTrue(sample_img_path.exists(), f"Missing image {sample_img_path}")
        with Image.open(sample_img_path) as im:
            self.assertEqual(im.convert("RGB").mode, "RGB")

    def test_02_rf_feature_preprocessing(self) -> None:
        img = Image.open(io.BytesIO(_make_rgb_bytes()))
        vec = extract_rf_features_from_pil(img)
        self.assertEqual(vec.shape, (382,))
        self.assertTrue(np.isfinite(vec).all())

    def test_03_mobilenetv2_preprocessing(self) -> None:
        img = Image.open(io.BytesIO(_make_rgb_bytes()))
        tensor = preprocess_for_mobilenetv2(img, CNN_IMAGE_SIZE)
        self.assertEqual(tensor.shape, (1, 224, 224, 3))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertGreaterEqual(float(tensor.min()), -1.0001)
        self.assertLessEqual(float(tensor.max()), 1.0001)

    def test_04_image_validation_rejects_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            validate_and_load_image(b"", "empty.jpg", "image/jpeg")
        with self.assertRaises(ValueError):
            validate_and_load_image(b"not an image", "fake.jpg", "image/jpeg")
        with self.assertRaises(ValueError):
            validate_and_load_image(_make_rgb_bytes(), "script.exe", "image/jpeg")
        with self.assertRaises(ValueError):
            validate_and_load_image(_make_rgb_bytes(), "photo.jpg", "text/plain")
        tiny = _make_rgb_bytes(size=(8, 8))
        with self.assertRaises(ValueError):
            validate_and_load_image(tiny, "tiny.jpg", "image/jpeg", min_dim=16)
        big_bytes = _make_rgb_bytes(size=(64, 64))
        with self.assertRaises(ValueError):
            validate_and_load_image(big_bytes, "big.jpg", "image/jpeg", max_bytes=100)

    def test_05_model_loading_and_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            meta_path = _create_dummy_rf_bundle(Path(tmp))
            svc = ModelService(meta_path)
            self.assertTrue(svc.loaded)
            img = Image.open(io.BytesIO(_make_rgb_bytes()))
            pred = svc.predict(img)
            self.assertIn(pred["predicted_class"], svc.class_names)
            prob_sum = sum(pred["probabilities"].values())
            self.assertAlmostEqual(prob_sum, 1.0, places=3)
            self.assertGreaterEqual(pred["processing_time_ms"], 0.0)

    def test_06_sqlite_crud_and_thread_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = ScreeningDatabase(Path(tmp) / "test.db")

            def write_one(idx: int) -> str:
                rid = f"req-{idx:03d}"
                db.insert_record(
                    request_id=rid,
                    session_id=f"PHONE-{(idx % 4) + 1:02d}",
                    image_ref=f"{rid}.jpg",
                    predicted_class=["Benign", "Normal", "OPMD", "OSCC"][idx % 4],
                    probabilities={"Benign": 0.25, "Normal": 0.25, "OPMD": 0.25, "OSCC": 0.25},
                    model_name="TestModel",
                    processing_time_ms=12.5 + idx,
                )
                return rid

            with ThreadPoolExecutor(max_workers=8) as ex:
                rids = list(ex.map(write_one, range(20)))

            self.assertEqual(len(set(rids)), 20)
            stats = db.get_dashboard_stats()
            self.assertEqual(stats["total_requests"], 20)
            self.assertEqual(stats["unique_sessions"], 4)

            p1 = db.list_history(session_id="PHONE-01", limit=50)
            self.assertEqual(len(p1), 5)
            self.assertTrue(all(r["session_id"] == "PHONE-01" for r in p1))

            rec = db.get_record("req-000")
            self.assertIsNotNone(rec)
            self.assertEqual(rec["request_id"], "req-000")
            self.assertIn("risk_level", rec)
            self.assertIn("patient_message", rec)
            self.assertEqual(stats["risk_distribution"]["LOW RISK"], 10)
            self.assertEqual(stats["risk_distribution"]["MEDIUM RISK"], 5)
            self.assertEqual(stats["risk_distribution"]["HIGH RISK"], 5)
            self.assertEqual(stats["binary_risk_distribution"]["LOW RISK"], 10)
            self.assertEqual(stats["binary_risk_distribution"]["HIGHER RISK"], 10)

    def test_06b_risk_mapping_and_patient_messages(self) -> None:
        expected = {
            "Normal": (
                "LOW RISK",
                "low",
                "LOW RISK",
                "Your oral screening result appears normal. Maintain good oral hygiene and continue regular dental check-ups every 6 months.",
            ),
            "Benign": (
                "LOW RISK",
                "low",
                "LOW RISK",
                "No high-risk pattern was identified in this screening. However, if you notice persistent oral changes or discomfort, consult a dental professional.",
            ),
            "OPMD": (
                "MEDIUM RISK",
                "medium",
                "HIGHER RISK",
                "Your screening indicates an oral potentially malignant disorder pattern. Please consult a qualified dental professional for further clinical evaluation.",
            ),
            "OSCC": (
                "HIGH RISK",
                "high",
                "HIGHER RISK",
                "Your screening indicates a potentially serious oral lesion pattern. Please seek prompt evaluation from a qualified oral cancer specialist.",
            ),
        }
        probs = {"Normal": 0.4, "Benign": 0.3, "OPMD": 0.2, "OSCC": 0.1}
        for cls_name, (r_level, r_key, b_group, msg) in expected.items():
            out = map_class_to_risk(cls_name, probs)
            self.assertEqual(out["risk_level"], r_level)
            self.assertEqual(out["risk_key"], r_key)
            self.assertEqual(out["binary_risk_group"], b_group)
            self.assertEqual(out["patient_message"], msg)
            rp = out["risk_probabilities"]
            self.assertAlmostEqual(rp["LOW RISK"], 0.7, places=5)
            self.assertAlmostEqual(rp["MEDIUM RISK"], 0.2, places=5)
            self.assertAlmostEqual(rp["HIGH RISK"], 0.1, places=5)
            self.assertAlmostEqual(sum(rp.values()), 1.0, places=5)


class TestOralGuardAPI(unittest.TestCase):
    def setUp(self) -> None:
        try:
            from fastapi.testclient import TestClient  # noqa: F401
            from backend.app import create_app  # noqa: F401
        except ImportError as exc:
            self.skipTest(f"FastAPI/TestClient not installed in this environment: {exc}")

        from fastapi.testclient import TestClient
        from backend.app import create_app

        self._tmp = tempfile.TemporaryDirectory()
        tmp_path = Path(self._tmp.name)

        real_meta = PROJECT_ROOT / "models" / "selected_model_metadata.json"
        meta_path = real_meta if real_meta.exists() else _create_dummy_rf_bundle(tmp_path)

        self.app = create_app(
            model_metadata_path=meta_path,
            db_path=tmp_path / "api_test.db",
            upload_dir=tmp_path / "uploads",
            max_upload_bytes=2 * 1024 * 1024,
            store_uploaded_images=True,
        )
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        if hasattr(self, "_tmp"):
            self._tmp.cleanup()

    def test_07_health_and_models_endpoints(self) -> None:
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["model_loaded"])

        rm = self.client.get("/api/models")
        self.assertEqual(rm.status_code, 200)
        self.assertIn("selected_model", rm.json())

    def test_08_invalid_image_and_session_handling(self) -> None:
        bad = self.client.post(
            "/api/screen",
            data={"session_id": "PHONE-01"},
            files={"file": ("corrupt.jpg", b"not-a-jpeg", "image/jpeg")},
        )
        self.assertEqual(bad.status_code, 400)

        bad_sid = self.client.post(
            "/api/screen",
            data={"session_id": "bad session!!"},
            files={"file": ("ok.jpg", _make_rgb_bytes(), "image/jpeg")},
        )
        self.assertEqual(bad_sid.status_code, 400)

        too_big = self.client.post(
            "/api/screen",
            data={"session_id": "PHONE-01"},
            files={"file": ("big.jpg", b"x" * (2 * 1024 * 1024 + 10), "image/jpeg")},
        )
        self.assertEqual(too_big.status_code, 413)

    def test_09_four_concurrent_clients_and_session_isolation(self) -> None:
        colors = [
            (200, 110, 110),
            (160, 130, 120),
            (210, 180, 140),
            (140, 70, 80),
        ]

        def send_request(i: int):
            sid = f"PHONE-0{i + 1}"
            payload = _make_rgb_bytes(color=colors[i])
            resp = self.client.post(
                "/api/screen",
                data={"session_id": sid},
                files={"file": (f"sample_{i}.jpg", payload, "image/jpeg")},
            )
            return sid, resp.status_code, resp.json()

        with ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(send_request, range(4)))

        req_ids = set()
        for sid, status, data in results:
            self.assertEqual(status, 200)
            self.assertEqual(data["session_id"], sid)
            req_ids.add(data["request_id"])

            # Verify request/result lookup works for owning session
            own = self.client.get(f"/api/result/{data['request_id']}", params={"session_id": sid})
            self.assertEqual(own.status_code, 200)
            self.assertEqual(own.json()["request_id"], data["request_id"])

            # Verify another session cannot read this request with strict session check
            other_sid = "PHONE-99"
            denied = self.client.get(
                f"/api/result/{data['request_id']}",
                params={"session_id": other_sid},
            )
            self.assertEqual(denied.status_code, 403)

            # Verify history endpoint is strictly scoped per session
            hist = self.client.get("/api/history", params={"session_id": sid})
            self.assertEqual(hist.status_code, 200)
            records = hist.json()["records"]
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["session_id"], sid)
            self.assertEqual(records[0]["request_id"], data["request_id"])

        # All 4 request IDs must be unique
        self.assertEqual(len(req_ids), 4)

        stats = self.client.get("/api/stats").json()["stats"]
        self.assertEqual(stats["total_requests"], 4)
        self.assertEqual(stats["unique_sessions"], 4)
        self.assertIn("risk_distribution", stats)
        self.assertEqual(sum(stats["risk_distribution"].values()), 4)

    def test_10_binary_triage_display_and_ui_privacy(self) -> None:
        # API responses must expose binary risk triage and NOT expose 76.35% 4-class accuracy
        models_resp = self.client.get("/api/models")
        self.assertEqual(models_resp.status_code, 200)
        models_text = models_resp.text
        self.assertIn("binary_risk_triage", models_text)
        self.assertIn("91.89", models_text)
        self.assertNotIn("76.35", models_text)
        self.assertNotIn("0.7635", models_text)

        stats_resp = self.client.get("/api/stats")
        self.assertEqual(stats_resp.status_code, 200)
        stats_text = stats_resp.text
        self.assertIn("binary_risk_triage", stats_text)
        self.assertIn("91.89", stats_text)
        self.assertNotIn("76.35", stats_text)
        self.assertNotIn("0.7635", stats_text)

        # Dashboard HTML must prominently show Binary Risk Triage 91.89% and hide 76.35%
        dash_resp = self.client.get("/dashboard")
        self.assertEqual(dash_resp.status_code, 200)
        dash_html = dash_resp.text
        self.assertIn("Binary Risk Triage", dash_html)
        self.assertIn("91.89%", dash_html)
        self.assertIn("92%", dash_html)
        self.assertNotIn("76.35", dash_html)
        self.assertNotIn("0.7635", dash_html)
        self.assertNotIn("confusion matrix", dash_html.lower())

        # Mobile UI HTML must contain all 3 risk levels, exact patient messages, and no 76.35%
        mobile_resp = self.client.get("/")
        self.assertEqual(mobile_resp.status_code, 200)
        mobile_html = mobile_resp.text
        self.assertIn("LOW RISK", mobile_html)
        self.assertIn("MEDIUM RISK", mobile_html)
        self.assertIn("HIGH RISK", mobile_html)
        self.assertNotIn("76.35", mobile_html)
        self.assertNotIn("0.7635", mobile_html)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)

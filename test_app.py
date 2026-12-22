import unittest
from fastapi.testclient import TestClient
import app

class AgriScanAppTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app.app)

    def test_homepage_served(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("AgriScan AI", r.text)

    def test_health_has_expected_labels(self):
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertTrue(data["label_file_present"])
        self.assertEqual(data["class_count"], 38)

    def test_classes_endpoint(self):
        r = self.client.get("/api/classes")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["count"], 38)

    def test_public_docs_disabled(self):
        self.assertEqual(self.client.get("/docs").status_code, 404)
        self.assertEqual(self.client.get("/openapi.json").status_code, 404)

    def test_session_cookie_created(self):
        r = self.client.get("/")
        self.assertIn("agriscan_session", r.headers.get("set-cookie", ""))

if __name__ == "__main__":
    unittest.main()

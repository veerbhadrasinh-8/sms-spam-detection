"""Check packaged data, pipeline, CLI, and optional API: python verify.py."""
import asyncio
import json
from pathlib import Path
import subprocess
import sys
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from predict import predict_message

ROOT = Path(__file__).resolve().parent


class SubmissionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = pd.read_csv(ROOT / "data/SMSSpamCollection", sep="\t",
                           names=["label", "message"], keep_default_na=False)
        cls.raw = data
        data = data.loc[data.message.str.strip().ne("")].drop_duplicates("message")
        cls.train, cls.test = train_test_split(data, test_size=.2, stratify=data.label, random_state=42)
        cls.model = joblib.load(ROOT / "model.joblib")

    def test_data_split(self):
        self.assertEqual(len(self.raw), 5572)
        self.assertEqual((len(self.train), len(self.test)), (4135, 1034))
        self.assertFalse(set(self.train.message) & set(self.test.message))

    def test_vectorizer_fitted_only_on_training(self):
        from sklearn.base import clone
        expected = clone(self.model.named_steps["tfidf"]).fit(self.train.message)
        actual = self.model.named_steps["tfidf"]
        self.assertEqual(expected.vocabulary_, actual.vocabulary_)
        np.testing.assert_allclose(expected.idf_, actual.idf_)

    def test_saved_model_matches_reported_confusion_matrix(self):
        expected = json.loads((ROOT / "metrics.json").read_text())["test"]["confusion_matrix"]
        actual = confusion_matrix(self.test.label, self.model.predict(self.test.message), labels=["ham", "spam"])
        self.assertEqual(actual.tolist(), expected)

    def test_inference_and_probabilities(self):
        for record in json.loads((ROOT / "examples.json").read_text()):
            result = predict_message(record["message"])
            self.assertIn(result["label"], ["ham", "spam"])
            self.assertEqual(set(result["probabilities"]), {"ham", "spam"})
            self.assertAlmostEqual(sum(result["probabilities"].values()), 1, places=5)

    def test_invalid_input(self):
        for value in [None, 42, [], {}]:
            with self.assertRaises(TypeError):
                predict_message(value)
        for value in ["", " \n\t"]:
            with self.assertRaises(ValueError):
                predict_message(value)

    def test_cli(self):
        for value, code in [("Are we meeting at 6?", 0), (" ", 2)]:
            result = subprocess.run([sys.executable, str(ROOT / "predict.py"), value], capture_output=True, text=True)
            self.assertEqual(result.returncode, code)
            if code == 0:
                self.assertIn(json.loads(result.stdout)["label"], ["ham", "spam"])

    def test_masking(self):
        from train import mask
        for value in ["08452810075over18", "sms.example.net", "name@example.com", "LKPOBOX177HP51FL", "JANINExx"]:
            self.assertNotIn(value, mask(value))

    def test_api(self):
        try:
            import httpx
        except ImportError:
            self.skipTest("Install requirements-test.txt to verify HTTP API")
        from api import app

        async def check_requests():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                for body, status in [({"message": "Are we meeting at 6?"}, 200),
                                     ({"message": " "}, 422), ({"message": 42}, 422),
                                     ({"message": None}, 422), ({}, 422)]:
                    with self.subTest(body=body):
                        response = await client.post("/predict", json=body)
                        self.assertEqual(response.status_code, status)
                        if status == 200:
                            self.assertEqual(response.json(), predict_message(body["message"]))

        asyncio.run(check_requests())


if __name__ == "__main__":
    unittest.main(verbosity=2)

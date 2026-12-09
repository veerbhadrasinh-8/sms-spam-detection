"""Predict one SMS using the saved, complete pipeline."""
import argparse
import json
from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"


def predict_message(message: str, model_path: Path = MODEL_PATH) -> dict:
    if not isinstance(message, str):
        raise TypeError("message must be a string")
    if not message.strip():
        raise ValueError("message must contain non-whitespace text")
    model = joblib.load(model_path)
    probabilities = model.predict_proba([message])[0]
    return {
        "label": str(model.predict([message])[0]),
        "probabilities": {str(label): round(float(prob), 6)
                          for label, prob in zip(model.classes_, probabilities)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("message", help="One SMS message")
    args = parser.parse_args()
    try:
        print(json.dumps(predict_message(args.message), indent=2))
    except (TypeError, ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

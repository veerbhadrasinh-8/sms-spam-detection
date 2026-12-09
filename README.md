# SMS Spam Detection

**One SMS in. A label and probability estimate out.**

A reproducible text-classification project using TF-IDF and Multinomial Naive Bayes, with model comparison, a command-line predictor, and a FastAPI endpoint.

| Test accuracy | Spam precision | Spam recall | Spam F1 |
|---:|---:|---:|---:|
| 98.26% | 96.69% | 89.31% | 92.86% |

Results are from 1,034 held-out messages. They describe this dataset and split, rather than production performance.

## Start here

| What would you like to review? | Open |
|---|---|
| Understand the complete product visually | [Visual technical report](docs/Technical_Report.pdf) |
| Inspect methodology, decisions and limitations | [Technical notes](docs/TECHNICAL_NOTES.md) |
| Read the training workflow | [train.py](train.py) |
| Inspect final results | [metrics.json](metrics.json) |
| Compare models and folds | [Model comparison](model_comparison.csv) · [Fold scores](cv_fold_scores.csv) |
| Reproduce the verification | [verify.py](verify.py) |
| Review the API in two minutes | [API demonstration guide](docs/API_DEMO.md) |

## How it works

```mermaid
flowchart TD
    A[5,572 labeled messages] --> B[Validate and remove 403 exact duplicates]
    B --> C[5,169 unique messages]
    C --> D[4,135 training messages]
    C --> E[1,034 held-out test messages]
    D --> F[Five-fold stratified cross-validation]
    F --> G[TF-IDF + Dummy / Naive Bayes / Logistic Regression]
    G --> H[Select highest mean CV spam F1]
    H --> I[Fit selected pipeline on training data]
    I --> J[Evaluate on held-out test data]
    E --> J
    J --> K[Save complete pipeline and evidence]
```

At prediction time: **new SMS → saved TF-IDF → saved Naive Bayes → ham/spam + probabilities**. The input does not retrain the model. TF-IDF has 10,188 learned features; the report walks through an actual eight-feature SMS example.

## Run a prediction

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py "Are we meeting at 6?"
```

On Windows, create the environment with `py -m venv .venv` and activate with `.venv\Scripts\activate`.

Example response from the supplied model:

```json
{
  "label": "ham",
  "probabilities": {
    "ham": 0.997616,
    "spam": 0.002384
  }
}
```

Ham means a legitimate message. Probabilities are model estimates; calibration has not been validated. Blank and non-string inputs are rejected.

## Try the API

For exact requests, expected responses, input-validation checks and troubleshooting, follow the [two-minute API guide](docs/API_DEMO.md).

```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000/docs**, expand **POST /predict**, choose **Try it out**, and submit:

```json
{"message": "Congratulations, claim your free prize now"}
```

Press Ctrl+C in the terminal to stop the server.

## Reproduce and verify

```bash
python train.py
python -m pip install -r requirements-test.txt
python verify.py
```

Training regenerates the model, figures, statistics, CV results and error examples. Eight verification checks cover split integrity, training-only vocabulary/IDF, saved-model metrics, inference, input validation, CLI behavior, masking and API validation. The HTTP check is skipped if its optional dependency is missing.

Python 3.11+ and a CPU are sufficient. Dependencies require installation access; the bundled model and dataset permit offline prediction/training afterward. [environment.json](environment.json) records the versions used. Serialized scikit-learn artifacts may be incompatible with other releases; use matching versions or retrain. Load joblib artifacts only from trusted sources.

## Evaluation at a glance

| Actual / predicted | Ham | Spam |
|---|---:|---:|
| Ham | 899 | 4 |
| Spam | 14 | 117 |

The model flagged **4 legitimate messages** and missed **14 spam messages**. Selection used training-only CV spam F1; test results were not used to choose the classifier. The close CV comparison and error-cost trade-off are explained in the technical notes.

![Held-out test confusion matrix](figures/confusion_matrix.png)

## Data and scope

Source: Almeida & Hidalgo (2011), [UCI SMS Spam Collection](https://doi.org/10.24432/C5CC84), listed by UCI under CC BY 4.0. Original data and source readme are included in `data/`.

The downloaded file contains 5,572 rows, although the assignment lists 5,574. Removing 403 exact duplicates leaves 5,169 messages: **4,135 training / 1,034 test**, stratified with `random_state=42`. Both TF-IDF and classifier fitting remain inside each CV pipeline.

This historical corpus does not establish accuracy on current campaigns, other languages, near-duplicate templates or adversarial text. The system classifies messages and does not itself block SMS. See the report for limitations, error examples, the TF-IDF leakage explanation and the complete submission map.

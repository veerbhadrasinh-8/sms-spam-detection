"""Train and evaluate the Set D SMS classifier.

Run ``python train.py`` to regenerate the exploration, cross-validation,
held-out evaluation, and complete inference pipeline in this directory.
"""
from dataclasses import dataclass
import json
import logging
import re
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")  # Support training on machines without a display.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "SMSSpamCollection"
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_FOLDS = 5
CLASS_LABELS = ["ham", "spam"]
LOGGER = logging.getLogger(__name__)

CV = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
SCORING = {
    "accuracy": "accuracy",
    "spam_precision": make_scorer(precision_score, zero_division=0),
    "spam_recall": make_scorer(recall_score, zero_division=0),
    "spam_f1": make_scorer(f1_score, zero_division=0),
}


@dataclass(frozen=True)
class DataSplit:
    """Keep the training and held-out partitions explicit throughout the workflow."""

    train_messages: pd.Series
    test_messages: pd.Series
    train_labels: pd.Series
    test_labels: pd.Series


def load_dataset(path: Path) -> pd.DataFrame:
    """Read the original tab-delimited corpus and validate its label mapping."""
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; see README dataset instructions")
    data = pd.read_csv(
        path,
        sep="\t",
        names=["label", "message"],
        header=None,
        encoding="utf-8",
        keep_default_na=False,
    )
    if set(data.label) != set(CLASS_LABELS):
        raise ValueError(f"Unexpected labels: {set(data.label)}")
    return data


def clean_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove blank messages and exact duplicate texts before any splitting."""
    blank_messages = raw.message.str.strip().eq("")
    conflicting_texts = int(raw.groupby("message").label.nunique().gt(1).sum())
    if conflicting_texts:
        raise ValueError(
            f"{conflicting_texts} identical messages have conflicting labels; "
            "resolve before split"
        )
    audit = {
        "raw_rows": len(raw),
        "empty_messages": int(blank_messages.sum()),
        "duplicate_text_rows": int(raw.message.duplicated().sum()),
        "conflicting_duplicate_texts": conflicting_texts,
    }
    cleaned = raw.loc[~blank_messages].drop_duplicates("message").copy()
    cleaned["length"] = cleaned.message.str.len()
    return cleaned, audit


def mask(text: str) -> str:
    """Mask supported identifiers in exported examples, not in model inputs."""
    text = re.sub(r"https?://\S+|www\.\S+", "[URL]", text, flags=re.I)
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "[EMAIL]", text)
    text = re.sub(
        r"\b(?:[\w-]+\.)+(?:com|net|org|co|uk)\S*", "[URL]", text, flags=re.I
    )
    text = re.sub(r"\b(?:[A-Z]*POBOX|BOX)\s*\w+", "[ADDRESS]", text, flags=re.I)
    # Names identified in the exported examples; this is not general NER.
    text = re.sub(r"\b(?:vivek|lucy|janine)(?:xx)?\b", "[NAME]", text, flags=re.I)
    return re.sub(r"\+?\d[\d\s().-]{5,}\d|\d{5,}", "[NUMBER]", text)


def export_exploration(raw: pd.DataFrame, cleaned: pd.DataFrame) -> None:
    """Write descriptive statistics and display the requested masked preview."""
    preview = cleaned.head(10).assign(message=lambda frame: frame.message.map(mask))
    print("First 10 records (masked):")
    print(preview.to_string(index=False))
    print("Raw shape:", raw.shape, "Clean shape:", cleaned.shape)
    print("Class counts:", cleaned.label.value_counts().to_dict())
    print("Length summary:\n", cleaned.groupby("label").length.agg(["mean", "median"]).round(2))

    length_summary = cleaned.groupby("label").length.describe(
        percentiles=[0.25, 0.5, 0.75, 0.95]
    )
    length_summary.to_csv(ROOT / "length_summary.csv")
    class_audit = pd.DataFrame({
        "raw": raw.label.value_counts(),
        "unique": cleaned.label.value_counts(),
    })
    class_audit["removed_duplicates"] = class_audit.raw - class_audit.unique
    class_audit.to_csv(ROOT / "data_audit.csv", index_label="label")
    plot_exploration(cleaned)


def plot_exploration(data: pd.DataFrame) -> None:
    """Compare class balance and length densities using common histogram bins."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    data.label.value_counts().reindex(CLASS_LABELS).plot.bar(
        ax=axes[0], color=["#31708e", "#d86649"]
    )
    axes[0].set(
        title="Class balance after deduplication", ylabel="Messages", xlabel="Label"
    )
    bins = np.linspace(0, data.length.max(), 41)
    for label, color in [("ham", "#31708e"), ("spam", "#d86649")]:
        axes[1].hist(
            data.loc[data.label.eq(label), "length"],
            bins=bins,
            alpha=0.55,
            label=label,
            color=color,
            density=True,
        )
    axes[1].set(
        title="Message length distribution (normalized)",
        xlabel="Characters",
        ylabel="Density",
    )
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(ROOT / "figures" / "exploration.png", dpi=160)
    plt.close(figure)


def split_dataset(data: pd.DataFrame) -> DataSplit:
    """Reserve a stratified test partition and enforce exact-text separation."""
    partitions = train_test_split(
        data.message,
        data.label,
        test_size=TEST_SIZE,
        stratify=data.label,
        random_state=RANDOM_STATE,
    )
    split = DataSplit(*partitions)
    if set(split.train_messages).intersection(split.test_messages):
        raise ValueError("Identical messages found in training and test partitions")
    return split


def pipeline(classifier: BaseEstimator) -> Pipeline:
    """Keep learned text preprocessing together with its classifier."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("classifier", classifier),
    ])


def build_candidates() -> dict[str, Pipeline]:
    """Construct the three required fixed model configurations."""
    return {
        "dummy": pipeline(DummyClassifier(strategy="most_frequent")),
        "naive_bayes": pipeline(MultinomialNB(alpha=0.1)),
        "logistic_regression": pipeline(LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        )),
    }


def compare_candidates(
    candidates: dict[str, Pipeline], split: DataSplit
) -> pd.DataFrame:
    """Compare training-only CV scores and export aggregate and fold evidence."""
    comparison_rows = []
    fold_rows = []
    # Scorers use numeric 1 as positive; the final artifact retains string labels.
    positive_labels = split.train_labels.eq("spam").astype(int)
    for name, model in candidates.items():
        LOGGER.info("Cross-validating %s", name)
        scores = cross_validate(
            model, split.train_messages, positive_labels,
            cv=CV, scoring=SCORING, n_jobs=1,
        )
        mean_scores = {
            metric: float(scores[f"test_{metric}"].mean()) for metric in SCORING
        }
        comparison_rows.append({
            "model": name,
            **mean_scores,
            "spam_f1_std": float(scores["test_spam_f1"].std()),
            "mean_fit_seconds": float(scores["fit_time"].mean()),
        })
        for fold in range(N_FOLDS):
            fold_rows.append({
                "model": name,
                "fold": fold + 1,
                **{metric: float(scores[f"test_{metric}"][fold]) for metric in SCORING},
            })

    comparison = pd.DataFrame(comparison_rows).sort_values("spam_f1", ascending=False)
    comparison.to_csv(ROOT / "model_comparison.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(ROOT / "cv_fold_scores.csv", index=False)
    return comparison


def wilson_interval(successes: int, total: int) -> list[float]:
    """Approximate 95% binomial interval, conditional on this fixed model."""
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    variance = proportion * (1 - proportion) / total + z * z / (4 * total * total)
    half = z * np.sqrt(variance) / denominator
    return [float(centre - half), float(centre + half)]


def evaluate_predictions(labels: pd.Series, predictions: np.ndarray) -> dict[str, Any]:
    """Calculate held-out metrics with spam as the explicit positive class."""
    matrix = confusion_matrix(labels, predictions, labels=CLASS_LABELS)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "spam_precision": precision_score(labels, predictions, pos_label="spam"),
        "spam_recall": recall_score(labels, predictions, pos_label="spam"),
        "spam_f1": f1_score(labels, predictions, pos_label="spam"),
        "confusion_matrix_labels": CLASS_LABELS,
        "confusion_matrix": matrix.tolist(),
        "ham_blocked": int(matrix[0, 1]),
        "spam_allowed": int(matrix[1, 0]),
        "precision_95pct_wilson": wilson_interval(matrix[1, 1], matrix[:, 1].sum()),
        "recall_95pct_wilson": wilson_interval(matrix[1, 1], matrix[1, :].sum()),
    }


def plot_confusion_matrix(test_metrics: dict[str, Any]) -> None:
    """Save a labeled matrix with actual rows and predicted columns."""
    display = ConfusionMatrixDisplay(
        np.asarray(test_metrics["confusion_matrix"]), display_labels=CLASS_LABELS
    )
    display.plot(cmap="Blues", values_format="d")
    display.ax_.set_title("Held-out test confusion matrix")
    display.figure_.tight_layout()
    display.figure_.savefig(ROOT / "figures" / "confusion_matrix.png", dpi=160)
    plt.close(display.figure_)


def export_error_analysis(
    model: Pipeline, split: DataSplit, predictions: np.ndarray
) -> pd.DataFrame:
    """Summarize all outcomes and export at most ten masked mistakes."""
    outcomes = pd.DataFrame({
        "actual": split.test_labels,
        "predicted": predictions,
        "message": split.test_messages,
    })
    spam_column = list(model.classes_).index("spam")
    outcomes["predicted_spam_probability"] = model.predict_proba(split.test_messages)[:, spam_column]
    outcomes["length"] = outcomes.message.str.len()
    breakdown = outcomes.groupby(["actual", "predicted"]).agg(
        count=("length", "size"),
        mean_length=("length", "mean"),
        median_spam_probability=("predicted_spam_probability", "median"),
    )
    breakdown.to_csv(ROOT / "error_breakdown.csv")
    errors = outcomes.loc[outcomes.actual.ne(outcomes.predicted)].copy()
    errors["message"] = errors.message.map(mask)
    errors.head(10).to_csv(ROOT / "masked_errors.csv", index=False)
    return errors


def save_metrics(
    audit: dict[str, int],
    data: pd.DataFrame,
    split: DataSplit,
    selected_name: str,
    test_metrics: dict[str, Any],
) -> None:
    """Combine dataset provenance and held-out results in the existing schema."""
    metrics = {
        **audit,
        "clean_rows": len(data),
        "class_counts": {label: int(count) for label, count in data.label.value_counts().items()},
        "length_by_class": data.groupby("label").length.agg(["mean", "median"]).round(2).to_dict("index"),
        "train_rows": len(split.train_messages),
        "test_rows": len(split.test_messages),
        "selected_model": selected_name,
        "selection_rule": "highest mean training-CV spam F1; no test-set selection",
        "test": test_metrics,
    }
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


def main() -> None:
    """Orchestrate exploration, training-only selection, and final evaluation."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    (ROOT / "figures").mkdir(exist_ok=True)

    LOGGER.info("Loading and validating the dataset")
    raw = load_dataset(DATA)
    data, audit = clean_dataset(raw)
    export_exploration(raw, data)
    split = split_dataset(data)

    candidates = build_candidates()
    comparison = compare_candidates(candidates, split)
    selected_name = str(comparison.iloc[0].model)
    model = candidates[selected_name]

    LOGGER.info("Fitting selected model: %s", selected_name)
    model.fit(split.train_messages, split.train_labels)
    predictions = model.predict(split.test_messages)
    test_metrics = evaluate_predictions(split.test_labels, predictions)

    save_metrics(audit, data, split, selected_name, test_metrics)
    plot_confusion_matrix(test_metrics)
    errors = export_error_analysis(model, split, predictions)
    joblib.dump(model, ROOT / "model.joblib")

    print("\nCV comparison:\n", comparison.to_string(index=False))
    print("\nSelected:", selected_name, "Test metrics:\n", json.dumps(test_metrics, indent=2))
    print("\nMasked errors:\n", errors.head(3).to_string(index=False))
    LOGGER.info("Saved model and reports to %s", ROOT)


if __name__ == "__main__":
    main()

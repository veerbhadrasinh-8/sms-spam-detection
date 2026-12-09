# SMS Spam Detection — Set D

Reproducible, CPU-only SMS spam classifier. Python 3.11+.

## Reviewer overview

This submission compares three required classifiers under the same training-only cross-validation protocol, selects Multinomial Naive Bayes by mean spam F1, and evaluates the selected pipeline on a separate test set. Test accuracy is 98.26%, spam precision 96.69%, recall 89.31%, and F1 92.86%. These results describe this dataset and split, rather than production performance.

Start with `Technical_Report.pdf`: a 14-page visual guide with training and prediction architecture diagrams, stage inputs/outputs, cross-validation graphics, an actual TF-IDF feature example, and a readable results walkthrough. This README is the detailed installation and reproduction reference.

## Setup and run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python predict.py "Congratulations, claim your free prize now"
uvicorn api:app --host 127.0.0.1 --port 8000
```

macOS/Linux commands are shown above. On Windows, activate with `.venv\Scripts\activate` after creating the environment with `py -m venv .venv`. A CPU is sufficient; no GPU or external API key is needed. Training and prediction work offline once dependencies are installed because the source dataset and model are included. Use the recorded versions in `environment.json` when reproducing the supplied serialized model; `requirements.txt` pins scikit-learn to the saved model's version (1.8.0); other library versions are recorded for reference.

Training regenerates the model, metrics, error samples, and figures in this folder. Prediction uses the existing model without retraining. `examples.json` contains synthetic input records for demonstration; these are not additional evaluation data. Open `http://127.0.0.1:8000/docs` while the server is running to try the endpoint, and press Ctrl+C in its terminal to stop it.

API example (in another terminal):

```bash
curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"message":"Are we meeting at 6?"}'
```

The endpoint returns a label and probabilities for both classes. Empty strings receive HTTP 422. The CLI rejects blank input; `predict_message` rejects non-string input. Only load `model.joblib` from a trusted source because joblib uses pickle.

## Data and preprocessing

Source: [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), Almeida and Hidalgo (2011), DOI [10.24432/C5CC84](https://doi.org/10.24432/C5CC84), CC BY 4.0. The original `data/SMSSpamCollection` and UCI `data/readme` are included; `data/source.zip` is the downloaded archive. The supplied file contains **5,572** rows, although the assignment and UCI landing page say 5,574. No records were fabricated to make up the difference.

Labels are exactly `ham` and `spam`; there are no empty messages. There are **403** repeated message-text rows. Identical text with conflicting labels would stop training; there were **zero** such conflicts. We remove exact text duplicates *before* the split, keeping the first record, so no identical text can occur in train and test. This leaves **5,169** messages: 4,516 ham and 653 spam. Case or whitespace variants remain distinct; this is an exact-duplicate policy.

The cleaned set is split 80/20, stratified, with `random_state=42` (4,135 train / 1,034 test). TF-IDF word unigrams and bigrams, `min_df=2`, and sublinear term frequency are fitted inside each pipeline and each CV fold. The held-out test set is used once after training-based model selection.

| Partition | Ham | Spam | Total |
|---|---:|---:|---:|
| Training | 3,613 | 522 | 4,135 |
| Held-out test | 903 | 131 | 1,034 |
| Clean total | 4,516 | 653 | 5,169 |

The final pipeline is fitted on the 4,135 training records, not on all 5,169 records. During CV, each candidate is fitted on four training folds and validated on the fifth. Reported EDA describes the cleaned corpus; no EDA-derived length rule is used for classification. Length is an exploratory measurement, not a model input.

![Class balance and message lengths](../figures/exploration.png)

Ham messages average **70.91** characters (median **53**); spam averages **137.70** (median **148**). Spam tends to be longer, but the distributions overlap, so length alone is insufficient for filtering. The retained set is imbalanced: ham is about 87%; a majority-class dummy model can look accurate despite finding no spam.

The source contains 4,825 ham and 747 spam records. Deduplication removes 309 ham and 94 spam copies (`data_audit.csv`); repeated spam templates therefore make up a larger share of spam records. Keeping those copies across partitions could overstate generalization. Exact deduplication does not address near-duplicate templates.

| Character-length statistic | Ham | Spam |
|---|---:|---:|
| 25th percentile | 34 | 132 |
| Median | 53 | 148 |
| 75th percentile | 91 | 157 |
| 95th percentile | 159 | 162 |
| Maximum | 910 | 223 |

The median and quartiles reinforce the difference in typical lengths. However, the longest retained message is ham (910 characters), so a simple long-message rule would fail. The histogram uses common bins and separately normalized class densities, preventing the majority ham class from dominating the visual comparison. Full descriptive statistics are in `length_summary.csv`. EDA observations are descriptive; neither length nor an EDA-derived cutoff is used in training.

## Model selection

Five-fold `StratifiedKFold(shuffle=True, random_state=42)` on training data only. Spam is the positive class. The decision rule was highest mean spam F1 in CV, balancing blocked legitimate texts against missed spam.

| Model | CV accuracy | Spam precision | Spam recall | Spam F1 | F1 fold SD |
|---|---:|---:|---:|---:|---:|
| Dummy majority | 0.8738 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Multinomial Naive Bayes | 0.9848 | 0.9894 | 0.8888 | **0.9363** | 0.0136 |
| Balanced Logistic Regression | 0.9833 | 0.9302 | 0.9386 | 0.9343 | 0.0074 |

The Naive Bayes F1 lead is small (0.0020), so it does not establish broad superiority. Logistic Regression has better spam recall in CV and may suit an application where missed spam costs more. The predefined F1 rule selected Naive Bayes; selection never used the test set. The table rounds to four decimal places, while `model_comparison.csv` stores unrounded scores and selection uses unrounded means. `cv_fold_scores.csv` exposes all 15 model/fold results. The reported SD measures variation across five folds; it is not a confidence interval, and these overlapping-training folds are not independent trials.

All candidates use the same TF-IDF settings: word unigrams and bigrams, `min_df=2`, and `sublinear_tf=True`. Default lowercasing and tokenization apply; no stemming or explicit stop-word removal is used. Naive Bayes uses `alpha=0.1`; Logistic Regression uses `class_weight="balanced"`, `max_iter=2000`, and `random_state=42`; the dummy always predicts the majority class. These are fixed configurations, not an exhaustive hyperparameter search. Undefined dummy precision is explicitly assigned zero because it predicts no spam.

The dummy establishes an imbalance baseline rather than a useful spam filter. Naive Bayes is a fast, smoothed probabilistic text model whose conditional-independence assumption is approximate for language. Logistic Regression learns linear feature weights jointly; balanced class weights increase the cost assigned to minority spam errors during fitting. TF-IDF keeps nonnegative sparse features, uses phrases to retain limited local context, and suppresses one-document terms to reduce rare-token noise. Smoothing avoids zero feature likelihoods in Naive Bayes. These are defensible design choices, not claims of optimal settings.

The CSV also records mean per-fold pipeline fit time, including TF-IDF; the local run took approximately 0.06-0.08 seconds per fold. Timings depend on hardware and load and are not general performance benchmarks. Both classifiers permit inspecting feature weights or likelihoods, but neither understands intent or establishes that a message is fraudulent. F1 balances precision and recall without specifying a monetary cost ratio; a real filtering policy would need explicit error costs before choosing a threshold. No test-driven tuning was performed.

## Final held-out evaluation

Selected model: TF-IDF + Multinomial Naive Bayes (`alpha=0.1`). Accuracy **0.9826**, spam precision **0.9669**, spam recall **0.8931**, spam F1 **0.9286**. The confusion matrix uses rows = actual and columns = predicted, both ordered `[ham, spam]`:

| | Predicted ham | Predicted spam |
|---|---:|---:|
| Actual ham | 899 | 4 |
| Actual spam | 14 | 117 |

Thus **4 legitimate messages were flagged as spam** (false positives), and **14 spam messages were predicted ham** (false negatives). In an automatic filter these would correspond to blocked ham and allowed spam; this project itself only predicts labels. The latter matters if spam contains fraud, while false positives can hide important personal messages. A threshold can be tuned on training folds when an explicit cost ratio is known, then evaluated on an untouched test set; no threshold was optimized using this test set.

Taking spam as positive, precision is 117/(117+4), recall is 117/(117+14), accuracy is (899+117)/1,034, and F1 is the harmonic mean of precision and recall. A majority-only filter misses every spam message despite high accuracy. Here the false-positive rate is 4/903 = 0.44% of legitimate messages, while the false-negative rate is 14/131 = 10.69% of spam messages; denominators differ, so the rates answer different questions.

Approximate 95% Wilson intervals are 91.81-98.71% for spam precision and 82.86-93.53% for spam recall (`metrics.json`). They describe binomial sampling uncertainty conditional on this fitted model and an independent sample assumption. They do not capture model-selection uncertainty, residual template similarity, or distribution shift. With only 131 test spam cases, a single additional missed spam changes recall by about 0.76 percentage points.

![Held-out confusion matrix](../figures/confusion_matrix.png)

Three masked held-out mistakes (also in `masked_errors.csv`):

1. Spam → ham: a message advertising “saucy daytime fun” and a paid call; a number is replaced by `[NUMBER]`.
2. Ham → spam: “I'm [NAME]:)i got call from your number.” The short phrase resembles call-oriented spam despite being legitimate.
3. Spam → ham: a complaint about chat-line billing and customer service. Its conversational wording may resemble ham.

These are hypotheses about individual errors, not proven causal explanations. Error examples are from the publicly released corpus; output masks URL, email, number and mailbox patterns, plus names identified in the exported examples. This rule-based masking is not general named-entity recognition and does not guarantee anonymization of arbitrary messages. Avoid adding private SMS to this repository.

`error_breakdown.csv` summarizes every test prediction, not just displayed examples. The four ham false positives average 32.75 characters, compared with 70.59 for correctly classified ham. The 14 missed spam messages average 106 characters versus 141.37 for detected spam. Their median predicted spam probability is about 0.103, while the ham false positives have median probability about 0.549. This suggests that some false alarms sit near the default boundary, whereas many misses are assigned substantially lower spam scores. Aggregate summaries cannot prove why an individual prediction occurred. We retain the existing model and threshold; these findings motivate future validation rather than retuning on observed test errors.

## Leakage and limitations

TF-IDF fitted before the split would learn vocabulary and inverse-document frequencies from test messages. Even without their labels, that gives the training representation information about the held-out distribution and can inflate apparent performance. Keeping the vectorizer in the pipeline makes each fold fit it only on that fold's training partition.

This is a historical, English-heavy SMS corpus. It does not establish performance on current campaigns, other languages, adversarial spellings, or another provider's messages. The 1,034-message test set is one random sample; its 131 spam cases make recall estimates uncertain. The model's output probabilities are estimates, not verified calibrated risk scores. For deployment, monitor false alarms, missed spam, language drift, and user appeals; retrain with consented contemporary data and evaluate on time-separated samples.

## Files and integrity

- `train.py`: EDA, deduplication, CV, model selection, held-out evaluation, charts, and artifact generation.
- `predict.py`: one-message CLI and reusable validated inference function.
- `api.py`: optional FastAPI `/predict` endpoint.
- `model.joblib`, `metrics.json`, `model_comparison.csv`, `masked_errors.csv`, `figures/`: generated evidence and deliverables.

### Reading the training code

`main()` lists the workflow in execution order. Each stage has a focused function:

| Stage | Function | Responsibility |
|---|---|---|
| Load | `load_dataset()` | Read the corpus and validate label mappings |
| Clean | `clean_dataset()` | Check conflicts, remove blanks/duplicates, retain audit counts |
| Explore | `export_exploration()` | Preview records and write statistics and plots |
| Split | `split_dataset()` | Create explicit training/test partitions and reject overlap |
| Build | `build_candidates()` | Define the three required pipeline configurations |
| Compare | `compare_candidates()` | Run training-only CV and export scores |
| Evaluate | `evaluate_predictions()` | Calculate test metrics and uncertainty intervals |
| Export | `save_metrics()`, `export_error_analysis()` | Save provenance, results, and masked error examples |

`DataSplit` keeps training messages, test messages, and their labels together under explicit names. Shared constants define the seed, split size, folds, and class order. Type hints, stage logging, and brief docstrings make the workflow easier to inspect. Plotting and probability calculations remain separate from orchestration. The final joblib artifact still contains the complete preprocessing/classifier pipeline.

## Submission requirements and evidence

| Requirement | Marks | Evidence |
|---|---:|---|
| Load and validate labels, blanks and duplicates; class and length analysis; two findings | 15 | `train.py`, `metrics.json`, `figures/exploration.png`, Data section above |
| Exact-duplicate policy, fixed stratified split, TF-IDF fitted inside each pipeline | 10 | `train.py`, Data section above |
| Dummy, Naive Bayes, Logistic Regression; five-fold stratified CV; minority-class comparison | 15 | `train.py`, `model_comparison.csv`, Model selection section |
| Accuracy, spam precision/recall/F1, confusion matrix, masked errors and error costs | 15 | `metrics.json`, `masked_errors.csv`, `figures/confusion_matrix.png`, Evaluation section |
| Complete saved pipeline; validated single-SMS prediction with probabilities | 10 | `model.joblib`, `predict.py`, `examples.json` |
| Requirements, commands, source, decisions, results and limitations | 5 | `requirements.txt`, this README, `environment.json` |
| Special reasoning: TF-IDF leakage without test labels | Required | Leakage section above; technical report |
| Optional FastAPI prediction endpoint | Up to +5 | `api.py`, API command and example above |

Deliver one ZIP or GitHub repository link. A separate PDF, notebook, slides, hosted website, or deployed API is not mandated; the PDF here is supporting documentation. No unpublished personal, medical, or banking records are included. Public corpus data remains attributed to UCI and its creators.

## Verification performed

For repeatable checks, run:

```bash
python -m pip install -r requirements-test.txt
python verify.py
```

The eight checks cover data counts and split separation, vocabulary/IDF equality with a training-only vectorizer, saved-model agreement with the reported confusion matrix, inference probabilities, invalid input, CLI exit codes, masking, and HTTP API validation. The API check is explicitly skipped if its optional HTTP test dependency is unavailable; inspect the test summary rather than treating a skip as a pass.

Training and cross-validation completed and generated the supplied artifacts. The saved model classified both synthetic CLI examples and rejected whitespace-only input. The FastAPI endpoint returned HTTP 200 for a valid prediction and HTTP 422 for blank or numeric input in local checks; the live local server also returned a successful prediction. These checks establish local operation, not a deployed service or independent external validation.

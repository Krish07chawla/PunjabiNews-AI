# PunjabiNews AI

**Punjabi news classification — UCS551 Conversational AI: Accelerated Data Science**

Live research demo: [PunjabiNews AI](https://punjabinews-ai.netlify.app) (published research demo). The local website works without a model API, internet connection, or account after the files are downloaded.

PunjabiNews AI classifies Gurmukhi headlines and articles into **Business, Entertainment, Sports, Politics, Education and Health**. It compares six traditional classifiers with a fully connected neural network implemented from scratch in NumPy. The web application executes the actual trained model parameters in the browser, not hardcoded keyword predictions.

## Multi-label extension (new)

- Separate NumPy model: 2,500 TF-IDF features → 48 ReLU units → six independent sigmoid outputs. Binary cross-entropy, Adam, per-class validation-selected thresholds.
- 113 existing headlines were AI-reviewed for multiple eligible categories (62 training, 23 validation, 28 test). Original corpus split and seven models remain unchanged. The inherited labels are weak, not verified negatives; 6,000 deliberately constructed training combinations supplement 7,930 weakly labeled training views. These combinations are **not additional real articles**.
- On the small overlap-enriched reviewed test set: micro F1 75.27%, macro F1 71.43%, exact match 46.43%. Results are exploratory, not directly comparable with single-label accuracy.
- The screenshot example from the user returns Politics (95.9%) and Entertainment (31.9%). Independent sigmoid scores are not calibrated probabilities. No fixed number of topics is forced.

Reproduce: `python upgrade/train_multilabel.py` then `node tests/test_multilabel.mjs`. See `report/Multi_Label_Extension.md` and `results/multilabel/` for methodology, limitations and measured outputs.

## Results from the upgraded run (single-label)

| Model | Accuracy | Macro F1 | Headline subset accuracy |
|---|---:|---:|---:|
| KNN | 96.61% | 95.82% | 90.01% |
| Decision Tree | 87.83% | 86.40% | 72.69% |
| Random Forest | 95.73% | 95.31% | 85.32% |
| Naive Bayes | 96.74% | 96.07% | 92.95% |
| Logistic Regression | 96.49% | 95.73% | 91.78% |
| Linear SVM | 96.99% | 96.32% | 91.78% |
| Scratch DNN | 96.99% | 96.35% | 92.07% |

Evaluation: 797 held-out mixed-format source records; headline subset n=681 and article subset n=523. Training, validation and test are group-separated. Test scores are observed results, not a guarantee on unseen sources.
The original test set of 399 articles remains unchanged. The upgraded scratch DNN reaches 95.49% on those articles (old reported best DNN 97.0%); on the original identical 293 usable headline subset it improves from the original reported 78.2% to 83.62%. Best new headline score on that exact subset: Naive Bayes 86.01%. More categories and data improve scope but do not guarantee higher old-benchmark accuracy.

## Dataset

- **5,304 unique retained source records:** 2,655 AI4Bharat + 2,649 L3Cube-IndicNews.
- **3,572 article bodies**, **4,529 usable headlines**, overlapping within records.
- Train 3,712 / validation 795 / test 797 records; training contains 7,992 views (headlines, articles, excerpts). Views are **not** independent articles.
- Source labels were inherited. A 36-record AI-assisted audit flagged 3 ambiguous and 1 questionable labels; human audit still recommended.
- Agriculture was not supplied as a verified category; Health is included instead.
- Class imbalance and cross-source difference are limitations. Both source corpora are **CC BY-NC-SA 4.0** (research/non-commercial). See `dataset/DATA_SOURCES.md` for pinned sources, annotation and provenance. Do not redistribute commercially.

## Quick start — website

Python 3's built-in HTTP server is sufficient; no Python ML dependencies required to use the exported website:

```bash
cd website
python -m http.server 8000
```

Open http://localhost:8000. Paste Gurmukhi text, select **Multi-label** (the default) and click **Detect topics**, or select **Single-label**, choose a model and click **Classify text**. Use **Compare all models** and **Research** to inspect real metrics. Model probability estimates are uncalibrated; SVM displays decision margins. The input never leaves the browser.

## Reproduce the ML experiments

Use Python 3.12 and the versions in `requirements.txt`.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python upgrade/restore_artifacts.py

# Requires internet only if re-downloading external source data:
# python upgrade/fetch_l3cube.py
python upgrade/build_dataset.py
python upgrade/train.py
python upgrade/experiments.py
python upgrade/postprocess.py
python -m unittest discover -s tests -v
node tests/test_browser.mjs
```

Training experiments take several minutes depending on hardware. The browser inference parity tests require Node.js. The companion notebook `06_Expanded_Pipeline.ipynb` calls these scripts (run from the project root or notebooks folder). The first five notebooks are the original four-class benchmark, preserved with the original results. They can be run separately in the order described by `README_baseline.md`. They were not all re-executed in this upgrade; the new scripts were executed directly.

### Optional Punjabi-BERT

The separate GPU script is prepared but **not trained in this delivery** (no PyTorch/Transformers installed, restricted model download and no GPU). To run on a network-connected GPU/Colab after the main setup:

```bash
pip install -r requirements-bert.txt
python upgrade/train_bert.py
```

It fine-tunes `l3cube-pune/punjabi-bert`, uses the same partitions, selects checkpoints by validation F1, and writes real metrics only after evaluation. It is deliberately independent of the scratch NumPy model.

## Project layout

```
PunjabiNews-AI/
├── dataset/
│   ├── raw.csv, processed.csv, features.npz    # original baseline
│   ├── expanded.csv, provenance.csv           # new mixed-format corpus
│   ├── external/l3cube_candidates.jsonl        # sourced candidate records
│   └── DATA_SOURCES.md
├── src/                                        # original NumPy algorithms
├── notebooks/                                  # original 01–05 plus upgrade 06
├── upgrade/                                    # fetch, build, train, experiments, BERT
├── models/                                     # trained sklearn and NumPy artifacts
├── website/                                    # portable frontend + actual model weights
├── tests/                                      # mathematical tests and JS/Python parity
├── results/
│   ├── graphs/, comparison_tables/             # original four-class results
│   └── upgraded/                               # new results, plots, logs and audits
└── report/                                     # original and upgraded academic reports
```

The supplied trained artifacts are for this trusted project only; never unpickle untrusted joblib files. For other hosting providers, deploy the contents of `website/` as a static site. No server or secret is required. Public sharing must respect the source license, and hosting access controls must be configured by the repository/site owner.

## Methodology

Raw text → website boilerplate removal + Unicode NFC normalization → Punjabi-specific tokenization + stopword removal → TF-IDF → chi-square 2,500 features → ML or NumPy DNN. Three-fold group-aware CV tunes the traditional models inside feature-fitting pipelines. DNN experiments include all six optimizers, configurable depth, activation/init, hyperparameters and regularization. An independent test is used only after fit/selection. Full tables include precision, recall, macro/weighted F1, ROC-AUC, confusion matrices, and inference/training timings.

## Limitations

The two datasets differ in time, source and label distributions; a model can learn source-correlated patterns. Near-duplicate removal is approximate, not semantic proof. New Education/Health classes are sourced from L3Cube alone; no cross-publisher validation is available for all six categories. The original models predict a single topic; the separate experimental multi-label model supports several topics. Neither mode predicts news credibility or gives medical advice. The original old test results are retained for comparison, not asserted as newly reproduced. See the academic and improvements reports.

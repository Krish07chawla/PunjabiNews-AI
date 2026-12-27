<div align="center">

# PunjabiNews AI

### Regional language intelligence for Punjabi news

**An end-to-end NLP and machine learning project | UCS551 Conversational AI**

[**Launch live classifier**](https://punjabinews-ai.netlify.app/) · [**Watch website demo**](https://punjabinews-ai.netlify.app/watch.html#demo) · [**Watch use-case reel**](https://punjabinews-ai.netlify.app/watch.html#reel) · [**Research methodology**](RESEARCH.md)

[![Website walkthrough — actual classifier output](website/media/demo-poster.jpg)](https://punjabinews-ai.netlify.app/watch.html#demo)

</div>

## What problem does it solve?

Punjabi-language news platforms publish thousands of stories across multiple subjects. Manual tagging is time-consuming; English-focused tools often do not adequately support Gurmukhi. This project investigates automatic, privacy-preserving Punjabi topic classification for publishers, readers, researchers and content discovery.

Paste a Punjabi headline or full article, and the tool can identify Business, Entertainment, Sports, Politics, Education and Health.

- **Multi-label:** identify more than one valid topic with independent sigmoid outputs.
- **Single-label:** classify the primary topic or compare seven trained models.
- **Research:** inspect the measured results, dataset provenance and limitations.
- **Private inference:** actual exported weights run locally in the browser; no API key or sign-in.

## Watch the project

| Website walkthrough | Use-case reel |
| :---: | :---: |
| [![Watch actual classifier walkthrough](website/media/demo-poster.jpg)](https://punjabinews-ai.netlify.app/watch.html#demo) | [<img src="website/media/reel-poster.jpg" width="170" alt="Watch the use-case reel">](https://punjabinews-ai.netlify.app/watch.html#reel) |
| [Play walkthrough](https://punjabinews-ai.netlify.app/watch.html#demo) | [Play reel](https://punjabinews-ai.netlify.app/watch.html#reel) |

The walkthrough is assembled from authentic browser captures of the working website. Both videos play on the hosted page.

## Test the AI yourself

<details>
<summary><b>Example 1 · Politics + Entertainment (multi-label)</b></summary>

```text
ਪੰਜਾਬੀ ਅਦਾਕਾਰ ਨੇ ਸਿਆਸੀ ਪਾਰਟੀ ਵਿੱਚ ਸ਼ਾਮਲ ਹੋਣ ਤੋਂ ਬਾਅਦ ਵਿਧਾਨ ਸਭਾ ਚੋਣਾਂ ਲੜਨ ਦਾ ਐਲਾਨ ਕੀਤਾ।
```

Observed result: **Politics (95.9%) + Entertainment (31.9%)**. These are independent, uncalibrated topic scores, not guaranteed probabilities.

</details>
<details>
<summary><b>Example 2 · Sports (single-label)</b></summary>

```text
ਪੰਜਾਬ ਦੀ ਕ੍ਰਿਕਟ ਟੀਮ ਨੇ ਫਾਈਨਲ ਮੈਚ ਜਿੱਤ ਕੇ ਟਰਾਫੀ ਆਪਣੇ ਨਾਮ ਕੀਤੀ।
```

Try selecting Single-label → Compare all models.

</details>
<details>
<summary><b>Example 3 · Health</b></summary>

```text
ਸਿਹਤ ਵਿਭਾਗ ਨੇ ਹਸਪਤਾਲਾਂ ਵਿੱਚ ਮਰੀਜ਼ਾਂ ਦੀ ਜਾਂਚ ਅਤੇ ਟੀਕਾਕਰਨ ਲਈ ਵਿਸ਼ੇਸ਼ ਮੁਹਿੰਮ ਸ਼ੁਰੂ ਕੀਤੀ।
```

Try the multi-label or single-label modes.

</details>

## Measured results

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Logistic Regression | 96.49% | 95.73% |
| Linear SVM | **96.99%** | 96.32% |
| Naive Bayes | 96.74% | 96.07% |
| KNN | 96.61% | 95.82% |
| Decision Tree | 87.83% | 86.40% |
| Random Forest | 95.73% | 95.31% |
| NumPy Scratch DNN | **96.99%** | **96.35%** |

Single-label test: 797 held-out records, group-separated from training and validation.

**Experimental multi-label DNN:** 75.27% micro F1, 71.43% macro F1, 46.43% exact match on 28 overlap-enriched AI-reviewed test headlines. This is a separate task with a small evaluation set, not directly comparable to single-label accuracy. The model does not force two topics. Scores are uncalibrated.

## Dataset and architecture

**5,304 unique source records** from AI4Bharat IndicNLP (2,655) and L3Cube-IndicNews (2,649); 3,572 article bodies and 4,529 usable headlines overlap within these records. Six source categories, group-separated train/validation/test partitions. The multi-label model additionally uses weak labels and constructed mixtures, which are not new independent news articles.

```mermaid
flowchart LR
    A[Punjabi text] --> B[Normalization]
    B --> C[TF-IDF and feature selection]
    C --> D[Seven single-label models]
    C --> E[Multi-label NumPy DNN]
    D --> F[Top category and comparison]
    E --> G[Independent topic scores]
```

Tech stack: Python, NumPy, scikit-learn, Pandas, Jupyter, JavaScript, HTML and CSS. See [data provenance](dataset/DATA_SOURCES.md) and [full methodology](RESEARCH.md).

## Run locally

```bash
git clone https://github.com/Krish07chawla/PunjabiNews-AI.git
cd PunjabiNews-AI
python -m http.server 8000 --directory website
```

Open http://localhost:8000. No API key or ML package is needed for website inference.

## Reproduce and evaluate

See [RESEARCH.md](RESEARCH.md) for the training commands, optional Punjabi-BERT plan and results. BERT training was **not performed** in this delivery.

```bash
pip install -r requirements.txt
python upgrade/restore_artifacts.py
python -m unittest discover -s tests -v
node tests/test_browser.mjs
node tests/test_multilabel.mjs
```

## Explore the repository

| Folder | Contents |
|---|---|
| [website/](website/) | Static classifier, model exports and two playable videos |
| [dataset/](dataset/) | Data and source attribution |
| [src/](src/) | NumPy algorithms, feature processing and evaluation |
| [upgrade/](upgrade/) | Reproducible data and training pipeline |
| [notebooks/](notebooks/) | Original experiments and upgraded pipeline |
| [models/](models/) | Trained artifacts |
| [results/](results/) | Metrics, plots and test predictions |
| [tests/](tests/) | Python tests and JavaScript/Python parity |
| [report/](report/) | Academic report and project-improvement report |

### Academic reports

- [Final expanded academic report](report/Expanded_Academic_Report_Multilabel.pdf)
- [Project improvement report](report/Project_Improvement_Report_Multilabel.pdf)
- [Multi-label extension methodology](report/Multi_Label_Extension.md)

### Limitations and responsible use

Topic classification is not fact-checking. Short, unfamiliar or mixed-language text may be uncertain; labels are inherited or AI-reviewed, and the experimental multi-label test is small. The source corpus is **CC BY-NC-SA 4.0**. Academic and non-commercial research use only; see the [data sources](dataset/DATA_SOURCES.md) for attribution and licensing.

---

**Krish Chawla** · Punjabi-language NLP · Academic research project

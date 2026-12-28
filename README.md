# PunjabiNews AI

**Punjabi-language news classification with machine learning, a NumPy neural network built from scratch, and transformer benchmarking.**

Portfolio · [Krish Chawla](https://github.com/Krish07chawla)

[**Live application**](https://punjabinews-ai-website.vercel.app) · [**Website demo**](https://krish07chawla.github.io/PunjabiNews-AI/#demo) · [**Use-case reel**](https://krish07chawla.github.io/PunjabiNews-AI/#reel)

## Project overview

PunjabiNews AI turns unstructured Punjabi headlines and articles into useful topic labels. It supports both single-topic and multi-topic classification, making regional-language news easier to organize, search, and discover.

**Supported categories:** Politics · Sports · Business · Entertainment · Agriculture · Education

| Dataset | Scratch DNN accuracy | Punjabi BERT accuracy | Browser models |
| :---: | :---: | :---: | :---: |
| 7,200 real articles | **94.0%** | **95.6%** | 9 |

Accuracy values are measured on the held-out article test set. BERT is an offline research benchmark, not a model served by the website.

## See it in action

| Live application walkthrough | Problem and use case |
| :---: | :---: |
| [![Website walkthrough](media/demo-poster.jpg)](https://krish07chawla.github.io/PunjabiNews-AI/#demo) | [<img src="media/reel-poster.jpg" width="180" alt="Use-case reel">](https://krish07chawla.github.io/PunjabiNews-AI/#reel) |
| [▶ Watch demo](https://krish07chawla.github.io/PunjabiNews-AI/#demo) | [▶ Watch reel](https://krish07chawla.github.io/PunjabiNews-AI/#reel) |

Try the [live classifier](https://punjabinews-ai-website.vercel.app) with these examples:

| Punjabi input | Expected topic |
| --- | --- |
| ਭਾਰਤੀ ਕ੍ਰਿਕਟ ਟੀਮ ਨੇ ਮੈਚ ਜਿੱਤਿਆ। | Sports |
| ਟੀਮ ਇੰਡੀਆ ਦੇ ਤੇਜ਼ ਗੇਂਦਬਾਜ਼ ਦੀ ਸਿਆਸਤ 'ਚ ਐਂਟਰੀ | Sports + Politics (Several topics mode) |

## Technical highlights

- **From-scratch neural network:** Forward propagation, backpropagation, numerical gradient validation, six optimizers, four activation functions, three initialization strategies, and L1/L2 regularization, dropout and early stopping — implemented in NumPy.
- **NLP pipeline:** Gurmukhi text preprocessing, word and character TF-IDF, bag-of-words experiments, and leakage-aware story grouping.
- **Model comparison:** Six classical ML classifiers, a NumPy DNN, and a fine-tuned Punjabi BERT benchmark.
- **Multi-label classification:** A dedicated sigmoid-output neural network predicts multiple topics rather than forcing every article into one category.
- **Client-side inference:** Nine model options run directly in JavaScript with exported trained model artifacts. No external inference API or API key is required.
- **Evaluation:** Held-out article and headline tests, unseen-publisher evaluation, hyperparameter experiments, and Python–JavaScript prediction parity checks.

## Architecture

```mermaid
flowchart LR
    A[Punjabi text] --> B[Text preprocessing]
    B --> C[TF-IDF features]
    C --> D[Single-label models]
    C --> E[Multi-label DNN]
    D --> F[Category and scores]
    E --> G[Multiple topic scores]
    F --> H[Browser interface]
    G --> H
```

## Model performance

Evaluation uses 1,107 held-out articles and 1,002 held-out headlines. The dataset contains 1,200 articles per category, with story groups separated across splits.

| Model | Article accuracy | Headline accuracy |
| --- | ---: | ---: |
| Fine-tuned Punjabi BERT (offline) | **95.6%** | **92.2%** |
| NumPy DNN | **94.0%** | 87.4% |
| Linear SVM | 94.0% | 86.8% |
| Logistic Regression | 93.8% | 86.7% |
| KNN | 93.7% | 86.9% |
| Random Forest | 92.7% | 85.2% |
| Naive Bayes | 92.5% | 87.0% |
| Decision Tree | 84.9% | 73.4% |

The scratch DNN achieves **0.917 macro F1** on articles from unseen publishers and **0.846** on their headlines. The experimental multi-label network obtains 69% exact-match accuracy on joined test articles and 48% on joined test headlines; these examples are synthetic combinations, not independently annotated multi-topic news.

[Explore evaluation results](results/) · [Experiment notebooks](notebooks/)

## Tech stack

Python · NumPy · scikit-learn · Pandas · PyTorch · Hugging Face Transformers · JavaScript · HTML · CSS

## Repository structure

| Directory | Purpose |
| --- | --- |
| [`src/`](src/) | Neural networks, optimizers, preprocessing, evaluation |
| [`notebooks/`](notebooks/) | Data analysis, model training and experiments |
| [`dataset/`](dataset/) | Data, labels and fixed splits |
| [`models/`](models/) | Saved ML and DNN model artifacts |
| [`scripts/`](scripts/) | Data pipeline, training, inference and model export |
| [`results/`](results/) | Metrics, plots and benchmark outputs |
| [`webapp/`](webapp/) | Browser application and tests |
| [`media/`](media/) | Demonstration videos and posters |

## Run locally and verify

```bash
python -m http.server 8000 --directory webapp
```

Open `http://localhost:8000` to use the application locally. For Python experiments, restore large files using `python scripts/restore_large_files.py` and install `requirements.txt`. The BERT training script and saved predictions are included; its full checkpoint is not stored in this repository.

```bash
node webapp/tests/parity.js
python webapp/tests/ui_test.py
```

## Data sources and limitations

Data is drawn from [AI4Bharat IndicNLP News](https://github.com/ai4bharat/indicnlp_corpus) (CC BY-NC-SA 4.0) and [Varta](https://huggingface.co/datasets/rahular/varta) (CC BY 4.0). The transformer benchmark uses [L3Cube Punjabi BERT](https://huggingface.co/l3cube-pune/punjabi-bert) (CC BY 4.0). Newspaper copyright remains with the respective publishers; use the data for non-commercial research and education.

Source labels may contain noise, training data is predominantly historical, and the classifier covers only six topics. Model scores are not calibrated probabilities and the multi-label evaluation is experimental.

[Technical report and contributor credits](report/final_report.pdf)

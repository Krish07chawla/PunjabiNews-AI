# PunjabiNews AI

**Classifies Punjabi news into six sections with a neural network written from scratch in NumPy, compared with six classical models and a fine-tuned Punjabi BERT.**

Mini project for UCS551 (Conversational AI: Accelerated Data Science), Thapar Institute of Engineering and Technology.

**Krish Chawla · Ishaan Jain · Kushagar Pathania** — Thapar Institute of Engineering and Technology

[**Launch the live Vercel website**](https://punjabinews-ai-website.vercel.app) · [**Watch the demo and reel**](https://krish07chawla.github.io/PunjabiNews-AI/) · [**Final academic report**](report/final_report.pdf) · [**Improvement report**](report/improvement_report.pdf) · [**Submission guide**](SUBMISSION_GUIDE.md)

## Watch the project

| Website walkthrough | Use-case reel |
| :--: | :--: |
| [![Actual website captures — demo](media/demo-poster.jpg)](https://krish07chawla.github.io/PunjabiNews-AI/#demo) | [<img src="media/reel-poster.jpg" width="180" alt="Use-case reel">](https://krish07chawla.github.io/PunjabiNews-AI/#reel) |
| [Play walkthrough](https://krish07chawla.github.io/PunjabiNews-AI/#demo) | [Play reel](https://krish07chawla.github.io/PunjabiNews-AI/#reel) |
| [Direct video file](https://raw.githubusercontent.com/Krish07chawla/PunjabiNews-AI/main/media/website-demo.mp4) | [Direct video file](https://raw.githubusercontent.com/Krish07chawla/PunjabiNews-AI/main/media/use-case-reel.mp4) |

The walkthrough is assembled from genuine captures of the updated Vercel site. Both original repository video files are preserved. The GitHub Pages playback companion includes a web-optimized copy of the reel for faster streaming.

## Try the classifier

<details>
<summary><b>Single topic — Sports</b></summary>

Paste: ਭਾਰਤੀ ਕ੍ਰਿਕਟ ਟੀਮ ਨੇ ਮੈਚ ਜਿੱਤਿਆ।

Select **One section**.
</details>

<details>
<summary><b>Several topics — Sports + Politics</b></summary>

Paste: Indian Cricketer: ਟੀਮ ਇੰਡੀਆ ਦੇ ਤੇਜ਼ ਗੇਂਦਬਾਜ਼ ਦੀ ਸਿਆਸਤ 'ਚ ਐਂਟਰੀ, ਇਸ ਪਾਰਟੀ ਦਾ ਬਣੇ ਹਿੱਸਾ, ਜਾਣੋ ਕਿੱਥੋ ਲੜਨਗੇ ਚੋਣ...

Select **Several topics**. In a verified live test this returned Politics (96.6%) and Sports (91.6%). These independent topic scores are not calibrated probabilities.
</details>

Sections: Politics, Sports, Business, Entertainment, Agriculture, Education. Input: a headline or a full article in Gurmukhi script.

## Results
1,107 test articles and 1,002 test headlines, none of them used for training or tuning.

| Model | Accuracy, articles | Accuracy, headlines | Training time |
|---|---|---|---|
| Punjabi BERT, fine-tuned (PyTorch) | 95.6% | 92.2% | 98 min |
| **Neural network from scratch (NumPy)** | 94.0% | 87.4% | 6 s |
| Linear SVM | 94.0% | 86.8% | 1 s |
| Logistic Regression | 93.8% | 86.7% | 2 s |
| KNN | 93.7% | 86.9% | < 1 s |
| Random Forest | 92.7% | 85.2% | 15 s |
| Naive Bayes | 92.5% | 87.0% | < 1 s |
| Decision Tree | 84.9% | 73.4% | 2 s |

- The NumPy network ties with the best classical model. Their difference is not statistically significant.
- Punjabi BERT is significantly better, above all on headlines, but trains about 900 times longer.
- On newspapers that were never in the training data, the NumPy network keeps a macro F1 of 0.917 (articles) and 0.846 (headlines).

## What is in it
- **Data:** 7,200 real articles, 1,200 per section, from two public research datasets. Records retain source metadata and label evidence; article URLs are retained where the source corpus records them. Similar stories are grouped before splitting.
- **Neural network from scratch:** forward pass, backpropagation, four activations, three initializations, six optimizers, L1, L2, dropout and early stopping. NumPy only. Gradients are checked numerically (largest relative error 6e-10).
- **Several topics in one text:** a second scratch network with six sigmoid outputs. It finds exactly the right pair of topics in 69% of joined test articles and 48% of joined test headlines (12% and 13% with a cut-off on the single-label network). It was trained and tested on joined texts, because no Punjabi data with confirmed multiple labels exists in our sources.
- **Experiments:** optimizers, activations, learning rate, batch size, depth, width, epochs, momentum, regularization, and a 40-trial random search.
- **Honest evaluation:** confidence intervals, McNemar tests, unseen publishers, 2026 headlines, and a comparison with version 1 of the project.
- **Website:** nine trained models run in the browser, with a side-by-side comparison and a mode for several topics. Text cleaning, TF-IDF and inference are written again in plain JavaScript and tested against Python.

## Try it
```
python scripts/restore_large_files.py
pip install -r requirements.txt
python scripts/predict.py "ਭਾਰਤੀ ਟੀਮ ਨੇ ਮੈਚ ਜਿੱਤਿਆ"      # one prediction
cd webapp && python -m http.server 8000               # website at http://localhost:8000
```
Opening `webapp/index.html` directly from the disk does not work, because browsers then block loading the model files.

## Run the notebooks
**On your computer:** `jupyter notebook`, then run the notebooks 01 to 07 in order.

**In Google Colab:** open a notebook, run the first cell and upload the project ZIP when it asks for it. Then choose Runtime > Run all. Each notebook can also be run on its own, because the files made by earlier notebooks are included.

| Notebook | Content | Time (2 CPU cores) |
|---|---|---|
| 01_Data_Collection_EDA | sources, labels, data quality | under 1 min |
| 02_Preprocessing_Feature_Extraction | cleaning, splits, leakage tests, BoW, TF-IDF, feature selection | 5 min |
| 03_Traditional_ML | grid search for six models | 15 min |
| 04_DNN_From_Scratch | the network and the gradient check | 1 min |
| 05_Experiments_Evaluation | all experiments, final test, error analysis | 85 min |
| 06_BERT_and_Version_Comparison | evaluates BERT, version 1 against version 2 | 1 min |
| 07_Multilabel_Classification | network for several topics in one text | 2 min |

To collect the data again (3.8 GB download): delete `dataset/raw.csv` and run `python scripts/collect_data.py`.

To train Punjabi BERT again: `pip install torch transformers`, then `python scripts/train_bert.py` (about 100 minutes on a CPU; use a GPU runtime if you can). The weights (about 950 MB) are not in the repository, but the predictions are, so notebook 6 runs without them.

## Project structure
```
dataset/       raw.csv, processed.csv, features.npz, live_test.csv (2026 headlines), label_audit.csv,
               split.csv (fixed split), collection_log.json
notebooks/     01 to 07, already executed
src/           neural_network.py, optimizers.py, regularization.py  (the from-scratch part)
               preprocessing.py, data.py, evaluation.py, multilabel.py
scripts/       collect_data.py, build_dataset.py, collect_live_test.py, train_bert.py, predict.py, export_web.py
models/        dnn_best.npz, dnn_adam.npz, dnn_multilabel.npz, traditional_models.joblib
results/       graphs/, comparison_tables/, BERT predictions and training log
baseline_v1/   files of version 1 that the comparison needs
webapp/        the website (static files) and its tests
media/         original reel, actual website walkthrough and posters
docs/          hosted GitHub Pages playback companion
report/        final_report.pdf, improvement_report.pdf
```

## Tests
```
node webapp/tests/parity.js          # JavaScript and Python give the same answers
python webapp/tests/ui_test.py       # website in a real browser (needs playwright and Chrome)
```

Notebooks 1 to 6 were also run from a clean copy with NumPy 2.1 / scikit-learn 1.6 and with NumPy 2.5 / scikit-learn 1.9. The final results agree to four decimals.

## Deploy the website
The site is static, so any host works. No server or API key is needed.
- **Vercel:** import the GitHub repository, set *Root Directory* to `webapp` and *Framework Preset* to *Other*, then deploy. Or run `npx vercel --prod` inside `webapp`.
- **GitHub Pages:** publish the content of `webapp` as the `gh-pages` branch: `git subtree push --prefix webapp origin gh-pages`, then choose that branch under Settings > Pages.

The GitHub copy stores the two large CSVs as gzip and the traditional model artifact in byte-preserving parts. Run `python scripts/restore_large_files.py` once after cloning to restore the original filenames. The static website does not require restoration.

## Data and licences
| Source | Licence stated by the authors | Paper |
|---|---|---|
| [AI4Bharat IndicNLP News](https://github.com/ai4bharat/indicnlp_corpus), via a [Hugging Face mirror](https://huggingface.co/datasets/Sakshamrzt/IndicNLP-Multilingual) | CC BY-NC-SA 4.0 | arXiv:2005.00085 |
| [Varta](https://huggingface.co/datasets/rahular/varta), Punjabi part | CC BY 4.0 | arXiv:2305.05858 |
| [Punjabi BERT](https://huggingface.co/l3cube-pune/punjabi-bert) | CC BY 4.0 | L3Cube Pune |

The newspapers keep the copyright of their articles. Use this project for non-commercial education only.

## Limitations
Labels come from newspaper sections and contain some noise; independent annotators have not confirmed them. Agriculture comes mainly from two newspapers. Most training articles are from 2018 to 2022. News outside the six sections is still forced into one of them. High confidence does not guarantee a correct answer.

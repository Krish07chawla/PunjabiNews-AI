# Punjabi News Classification Using Machine Learning and Deep Neural Networks from Scratch

Mini project for **UCS551 - Conversational AI: Accelerated Data Science**.

The project classifies Punjabi news articles into **Business, Entertainment, Sports and Politics**. It compares traditional machine learning models with a fully connected Deep Neural Network written from scratch in NumPy.

## Problem statement
Develop a text classification system that takes a Punjabi news article or headline and predicts its category, using traditional machine learning and a DNN implemented without any deep learning framework.

## Main results (399 test articles)
| Model | Accuracy | Macro F1 |
|---|---|---|
| KNN | 0.955 | 0.955 |
| Decision Tree | 0.890 | 0.890 |
| Random Forest | 0.950 | 0.950 |
| Naive Bayes | 0.965 | 0.965 |
| Logistic Regression | 0.965 | 0.965 |
| Linear SVM | 0.970 | 0.970 |
| DNN - Batch GD | 0.496 | 0.449 |
| DNN - SGD | 0.965 | 0.965 |
| DNN - Mini-Batch GD | 0.960 | 0.960 |
| DNN - Momentum | 0.965 | 0.965 |
| DNN - RMSProp | 0.972 | 0.972 |
| DNN - Adam | 0.970 | 0.970 |
| DNN - Best configuration | 0.970 | 0.970 |
The top models are effectively tied. Full table: `results/comparison_tables/05_final_results.csv`.

## Dataset
- **Name:** AI4Bharat IndicNLP News Article Classification, Punjabi subset (2,672 articles, 4 balanced classes)
- **Original source:** https://github.com/ai4bharat/indicnlp_corpus (its download link was dead in December 2026)
- **Download used:** https://huggingface.co/datasets/Sakshamrzt/IndicNLP-Multilingual
- **Labels:** taken by the dataset authors from the news websites' URLs
- **Licence:** CC BY-NC-SA 4.0 (non-commercial use). Please cite Kunchukuttan et al., 2020, arXiv:2005.00085.

| File | Content |
|---|---|
| `dataset/raw.csv` | original data: headline, news, class (0 business, 1 entertainment, 2 sports, 3 politics), source_split |
| `dataset/processed.csv` | cleaned text, label, category and our train/val/test split |
| `dataset/features.npz` | TF-IDF matrices for the DNN, created by notebook 2 |

Train on `clean_text`, not on `headline`: many headlines are website section names that reveal the label.

## Technologies
Python 3, NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, Google Colab. The DNN, optimizers and regularization use **NumPy only**.

## Project structure
```
Punjabi-News-Classification/
    dataset/        raw.csv, processed.csv, features.npz
    notebooks/      01_Data_Collection_EDA.ipynb
                    02_Preprocessing_Feature_Extraction.ipynb
                    03_Traditional_ML.ipynb
                    04_DNN_From_Scratch.ipynb
                    05_Experiments_Evaluation.ipynb
    src/            preprocessing.py     Punjabi text cleaning
                    neural_network.py    DNN: forward, backward, training, gradient check
                    optimizers.py        six optimizers
                    regularization.py    L1, L2, inverted dropout, early stopping
                    evaluation.py        metrics and plots
    results/        graphs/, comparison_tables/, best_ml_params.json, best_dnn_config.json
    report/         final_report.pdf
```

## Run in Google Colab
1. Open https://colab.research.google.com and upload a notebook from `notebooks/`.
2. Run the first cell. It asks for `Punjabi-News-Classification.zip`; upload the project ZIP.
3. Choose **Runtime > Run all**. A CPU runtime is enough; no packages need to be installed.

Each Colab notebook has its own temporary storage. The ZIP already contains the files made by earlier notebooks, so every notebook can be run on its own. To keep your results between notebooks, unzip the project into `MyDrive/Punjabi-News-Classification`, run `from google.colab import drive; drive.mount('/content/drive')` first, and then run the notebooks in order.

## Run on your own computer
```
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook
```
Open the notebooks in the `notebooks` folder and run them in order, 01 to 05.

## Models
- **Traditional:** KNN, Decision Tree, Random Forest, Naive Bayes (plus Logistic Regression and Linear SVM), tuned with 5-fold GridSearchCV.
- **DNN:** configurable layers and neurons; Sigmoid, Tanh, ReLU, Leaky ReLU; Random, Xavier, He initialization; Softmax or Sigmoid output.
- **Optimizers:** Batch GD, SGD, Mini-Batch GD, Momentum, RMSProp, Adam.
- **Regularization:** L1, L2, inverted dropout, early stopping.

## Reproduce the results
Run notebooks 01 to 05 in order. On a 2-core CPU, notebook 5 takes about 12 minutes, notebook 3 about 2 minutes and the others under a minute each. To test the download too, delete `dataset/raw.csv` first. All random seeds are fixed. Times always vary, and scores may differ slightly with other library versions.

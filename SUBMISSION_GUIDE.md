# UCS551 — Punjabi News Classification: submission guide

Group: Krish Chawla (1024030882), Ishaan Jain (1024030884), Kushagar Pathania (1024031159).

Live demonstration: https://punjabinews-ai-website.vercel.app/

## Assignment deliverables
| Assignment item | Where to find it |
|---|---|
| Raw dataset | `dataset/raw.csv`, `dataset/collection_log.json` |
| Processed and annotated dataset | `dataset/processed.csv`, `dataset/split.csv`, `dataset/label_audit.csv` |
| Data collection code | `scripts/collect_data.py`, `scripts/build_dataset.py`, `scripts/collect_live_test.py` |
| Preprocessing notebook | `notebooks/01_Data_Collection_EDA.ipynb`, `notebooks/02_Preprocessing_Feature_Extraction.ipynb` |
| Traditional machine learning notebook | `notebooks/03_Traditional_ML.ipynb` |
| DNN notebook and scratch implementation | `notebooks/04_DNN_From_Scratch.ipynb`, `src/neural_network.py` |
| Optimization module | `src/optimizers.py`, experiments in notebook 05 |
| Experimental results | `results/comparison_tables/`, `results/graphs/`, notebooks 05–07 |
| Project report | `report/final_report.pdf`, `report/improvement_report.pdf` |

Additional files: trained classical and NumPy model artifacts, fixed split, baseline data and comparison, the static website and test scripts, reproduction instructions and requirements. The BERT predictions/log and retraining script are included; its large checkpoint is not bundled. Multi-label results on joined texts are experimental. Newspaper-derived labels are not independently human verified.

## Run
Extract the complete ZIP. From the project root install `requirements.txt`, and open the notebooks in numerical order. To use the web application, run `python -m http.server 8000 --directory webapp` and visit http://localhost:8000. The notebooks include their saved execution outputs.

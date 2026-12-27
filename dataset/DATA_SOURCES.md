# Dataset provenance and research use

**AI4Bharat IndicNLP**: original 2,672 raw rows supplied in the existing project, 2,655 after the original cleaning. Original source: https://github.com/ai4bharat/indicnlp_corpus ; mirror used by existing notebook: https://huggingface.co/datasets/Sakshamrzt/IndicNLP-Multilingual . Citation: Kunchukuttan et al., 2020, arXiv:2005.00085. CC BY-NC-SA 4.0. Original article-level split is frozen.

**L3Cube-IndicNews**: Mirashi et al., 2024, arXiv:2401.02254, https://github.com/l3cube-pune/indic-nlp/tree/0c6014be94385b357e31ce6250da7094e8a7c0fb/L3Cube-IndicNews/Punjabi . The root README licenses resources under CC BY-NC-SA 4.0 and specifies research use. Three SHC source CSVs (Train/Valid/Test) were pooled and normalized; only unique, unambiguous labels from Education, Sports, and Health were selected. Two LDC source CSVs (Test/Valid) had the same row counts and label sequence as their SHC counterparts; available document bodies were attached to matching headlines. Files were read from the project's public GitHub repository. The source release contains repeated rows across supplied splits and was **not** used as-is. The new split is independent of those upstream split names.

L3Cube IDs are derived from normalized text; original source filename/split and (where available) 1-based document data row are retained. The original raw article file is retained separately. See `upgrade/fetch_l3cube.py` for exact pinned commit and Git blob checks, `upgrade/build_dataset.py` for filtering/splits, `dataset/provenance.csv` and `results/upgraded/dataset_audit.json`.

The six classes are Business, Entertainment, Sports, Politics, Education, Health. Agriculture was not provided as a clean label in either source; it is deliberately **not** represented. This is a single-label classification benchmark, not a fact-checker or medical advice system.

Dataset usage: non-commercial academic research only, attribution and share-alike required. Do not publish personal article content or commercialize the data/model without reviewing source terms. License: https://creativecommons.org/licenses/by-nc-sa/4.0/ .

## Annotation guidelines
Assign the principal topic, not a keyword alone. Business: markets, companies, finance; Entertainment: film, music, celebrities; Sports: games, players, competitions; Politics: elected officials, elections, parties, governance; Education: schools, exams, universities, teaching; Health: medicine, public health, illness, healthcare. Cross-topic items should be marked ambiguous and checked by a Punjabi-speaking human annotator. Source labels are inherited, not newly human-annotated. No synthetic article or duplicated training variant is counted as an independent record.

# PunjabiNews AI — Multi-label extension

## Motivation and design
Previously seven single-label classifiers selected exactly one topic per article. A news story about a Punjabi actor running for election is both political and entertainment-related under this project's annotation policy. The new mode uses an independently trained multilabel network, not a second-best softmax output or a keyword rule. The original models, 5,304 unique real records, and original partitions remain unchanged.

The model uses the original training-only TF-IDF + chi-square representation (2,500 features), 48 ReLU hidden units, six sigmoid outputs, binary cross-entropy, small L2 regularization, and Adam. Each category may be selected independently if it reaches its own validation-selected threshold. No label is forced when all scores fall below thresholds. Scores are uncalibrated, not certainty or article reliability.

## Training and data provenance
AI-assisted review of 113 actual corpus headlines: 62 training (34 multiple labels), 23 validation (14 multiple labels), 28 test (15 multiple labels). Each is recorded by original dataset ID and label set in `dataset/multilabel_review.csv`; the original partitions are inherited unchanged. Annotate topical subject matter and salient identity (e.g. an actor entering politics), not incidental mentions (e.g. a minister congratulating an athlete is usually Sports only). Judgments are subjective and not independently reviewed by humans. The original source annotation is retained on other views as a weak target, not proof other categories are absent. 7,930 weak views, 6,000 synthetic combinations of complementary same-partition training headlines, and 62 reviewed headlines repeated 16 times were used. The generated combinations are training augmentation, not new independent news records. Validation chose model epoch and per-class thresholds on the 23 reviewed headlines plus 300 separate constructed validation combinations. Test sets were used only after selection. Training and result scripts preserve separate partitions.

## Actual results
| Evaluation | N | Micro F1 | Macro F1 | Exact label-set match |
|---|---:|---:|---:|---:|
| AI-reviewed actual test headlines | 28 | 75.27% | 71.43% | 46.43% |
| Constructed test headline mixtures | 300 | 81.06% | 80.71% | 48.00% |

The small reviewed sample was deliberately selected for likely overlaps, so these metrics are exploratory, not representative of general Punjabi news. Business has just 2 test positives; Health has 6. Constructed tests are diagnostics only; no natural mixed-topic article benchmark yet. Thresholds: Business 0.30, Entertainment 0.30, Sports 0.30, Politics 0.20, Education 0.40, Health 0.40. Best validation-selected epoch = 1 of 26. Full metrics and predictions are in `results/multilabel`.

## User example and testing
Input: ਪੰਜਾਬੀ ਅਦਾਕਾਰ ਨੇ ਸਿਆਸੀ ਪਾਰਟੀ ਵਿੱਚ ਸ਼ਾਮਲ ਹੋਣ ਤੋਂ ਬਾਅਦ ਵਿਧਾਨ ਸਭਾ ਚੋਣਾਂ ਲੜਨ ਦਾ ਐਲਾਨ ਕੀਤਾ।
Result: Politics 95.9%, Entertainment 31.9%. This exact example was not a training or validation sample. Sports + Education also works in a tested school sports headline. A pure business headline produced Business alone, and a pure cricket sample produced Sports alone. A separate athlete-injury smoke test missed Health, demonstrating that secondary topic recall is still imperfect. The new network passed 33 Python/JavaScript numeric parity cases with maximum absolute error under 1e-7. The prior 84 parity cases and 8 Python unit tests still pass. Desktop browser preview verified both modes and dashboard; no separate phone test.

## Remaining work
Obtain more naturally multi-labeled article-level data and independent Punjabi-speaking annotators, measure inter-annotator agreement, evaluate on an untouched representative external dataset, and calibrate thresholds with a much larger validation set. Punjabi-BERT has not been trained. The previous academic report and improvement report document the earlier seven-model release; this is an addendum, not retrospective rewriting of measurements.

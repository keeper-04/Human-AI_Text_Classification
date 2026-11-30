# Human vs AI Text Classification (EPL499) – Team Kachow

Three binary text-classification challenges. The metric is **macro-F1** (the competition score is the average over A, B and C).

| Challenge | Label 0 | Label 1 |
|---|---|---|
| A | Human-written | AI-polished human text |
| B | Human-written | Machine-humanized AI text |
| C | AI-polished human text | Machine-humanized AI text |

Train sizes: A 10,500, B and C 15,750. Test sizes: A 2,250, B and C 3,375. Classes are balanced in A and 1:2 in B and C. Every CSV has the columns `id, text, label`. The `id` is never used as a feature.

## Repository structure

```
data/                                 A/, B/, C/ each with train.csv and test.csv
member1_baseline_bow_lr_tfidf/         Naive Bayes baseline, Count BoW + LR, TF-IDF + LR
member2_word2vec/                     Word2Vec (mean pooling) + LR
member3_10_features_lr_comp/          10 engineered features + LR, ablations, error analysis
requirements.txt                      Shared dependencies for all implementations
README.md                             Project documentation
```

## Setup

Python 3.12 is recommended. From the repository root install
the required dependencies for all three implementations::

```
python -m pip install -r requirements.txt
```


NLTK data is downloaded automatically on the first run (an internet connection is needed once). To download it by hand:

```
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('averaged_perceptron_tagger_eng')"
```

On Windows, use `python -m pip` (or `py -m pip`) if `pip` is not recognized.

## Member 1 – Baseline, Count BoW, TF-IDF

```
cd member1_baseline_bow_lr_tfidf
python baseline_bow_lr_tfidf.py
```

The script finds the `data/` folder by itself. All three models use `max_features=10000` and `min_df=5`.

Outputs (written in the same folder):
- `results.csv`
- `classification_reports.txt`
- `misclassified_examples.csv`
- `predictions_{A,B,C}.csv`

The written analysis is in `challenge_analysis.txt` and `five_mistakes_MN.txt`.

## Member 2 – Word2Vec + Logistic Regression

`word2vec_model.py` holds the `Word2VecLR` class (tokenize, train Word2Vec, mean-pool the word vectors, then Logistic Regression).

To train and evaluate the final models, run from the repository root:

```
cd member2_word2vec
python train_word2vec_lr.py
```

To reproduce the configuration experiments (optional):

```
python word2vec_experiments.py
```

The experiments use a stratified 80/20 training-validation split.
The best configurations are selected based on validation macro-F1.
The final models are trained on the entire training set and
evaluated on the corresponding test set.

Both scripts use the shared `data/` directory located in the
repository root.

Outputs:
- `predictions_{A,B,C}.csv`
- `word2vec_test_results.csv`
- `word2vec_misclassified_examples.csv`
- `word2vec_validation_results.csv` (configuration experiments)

Selected configurations (CBOW, `min_count=5`, stopwords kept, contractions not expanded):
- A: `vector_size=300`, `window=3`, `epochs=20`
- B: `vector_size=300`, `window=10`, `epochs=20`
- C: `vector_size=200`, `window=10`, `epochs=30`

## Member 3 – 10 engineered features + Logistic Regression

```
cd member3_10_features_lr_comp
python -m pip install -r requirements.txt        # make sure the last line says nltk>=3.9
python prepare_data.py --src ../data             # builds data/{A,B,C}_{train,test}.csv
python run_member3.py                            # about 2 minutes, writes ./results
```

- `features.py` defines the 10 features and the `FeatureLR` class. It takes raw texts, and `predict(texts)` returns labels 0/1.
- `prepare_data.py` rebuilds `B/train.csv` from A (label 0) and C (label 1) if that file is missing.
- `run_member3.py` trains on train only and evaluates on test.

The 10 features:
- avg_word_len
- stopword_ratio
- avg_sent_len
- sent_len_std
- comma_per_sent
- digit_ratio
- newline_ratio
- avg_par_len
- contraction_ratio
- pos_conj (share of conjunctions among the first 400 POS-tagged tokens)

Pipeline: features → log(1+x) → StandardScaler → clip z to ±5 → Logistic Regression (C = 1).

Outputs in `results/`: classification reports, predictions, `summary_macroF1.csv`, ablations, coefficients, correlations, `error_analysis.csv` and `feature_definitions.csv`. The `*_balanced` and `*_plain` files are extra checks (class weights, and no log/clip).

## Results (macro-F1 %, test sets)

| Approach | A | B | C | Average |
|---|---|---|---|---|
| Naive Bayes baseline | 75.06 | 79.83 | 78.63 | 77.84 |
| Count BoW + LR | 84.75 | 96.38 | 86.27 | 89.13 |
| TF-IDF + LR | 85.60 | 95.33 | 86.60 | 89.18 |
| Word2Vec + LR | 84.03 | 95.41 | 85.21 | 88.22 |
| 10 engineered features + LR | 84.75 | 86.90 | 68.88 | 80.18 |

Differences of up to about 0.002 may appear between machines because of library versions.

## Notes

- Only the training CSVs are used for fitting. The test CSVs are used for evaluation only.
- `predictions_*.csv` files have the columns `id, label`.

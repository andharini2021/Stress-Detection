# Keyword bias in Indonesian stress detection – analysis code

Code for the article *How Stress Is Expressed in Indonesian Tweets: Psycholinguistic Markers and Keyword Bias in Stress Detection* (Cahyani, Wulandari, Basuki, Yunitarini, Yusuf).

It implements the CPU analyses of the article: the data split and consistency checks, the six alternative detection methods (Tables 7 and 8), and the psycholinguistic markers on keyword-masked text (Table 4). IndoBERTweet fine-tuning (Section 3.3) was run separately on Google Colab and is not part of this repository.

## Setup

```bash
pip install -r requirements.txt
python src/download_lexicons.py          # InSet + colloquial lexicon -> data/lexicons/
# place the dataset (not distributed) at data/dataset.csv
```

## Run (CPU, about 2 minutes in total)

```bash
python src/build_splits.py   data/dataset.csv   # 70/15/15 split (seed 42), keyword-inconsistent flags, consistency checks
python src/run_models.py     data/dataset.csv   # Tables 7 and 8 -> outputs/split_results.csv, outputs/cv_results.csv
python src/marker_analysis.py data/dataset.csv  # Table 4 -> outputs/table4_markers.csv
```


## Files

| File | Purpose |
| --- | --- |
| `src/feats.py` | Seed keywords, keyword masking, text normalisation, InSet and colloquial-lexicon loading |
| `src/psy.py` | The 22-category lexicon (read from `data/Supplementary_Table_S1.xlsx`, sheet S1b, entries marked Included), suffix rules for *-ku* / *-mu*, laughter rules, stylistic features, scoring |
| `src/build_splits.py` | Deduplication, stratified split, keyword-inconsistent flags, checks against the numbers reported in the article |
| `src/run_models.py` | Keyword rule, InSet lexicon, psycholinguistic model, word and character TF-IDF + SVM, keyword-masked training (with and without psycholinguistic features); single split and 5 × 5-fold cross-validation |
| `src/marker_analysis.py` | Marker prevalence, Cohen's d, Mann-Whitney test with Benjamini-Hochberg correction |

## Notes

* Seeds: split `random_state=42`; cross-validation `RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=7)`.
* The 31 psycholinguistic features are 22 lexical-category rates, five stylistic features (exclamation marks, question marks, elongated words, all-caps words, reply status), token count and three InSet scores.
* Tweet texts, user names and IDs must not be committed (`.gitignore` excludes `data/dataset.csv`).

## Citation

Please cite the article (details will be added after publication).

## Note

Numerical results can differ slightly from the article depending on library versions and on the versions of the third-party lexicons.

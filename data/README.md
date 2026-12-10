# Data folder

* `Supplementary_Table_S1.xlsx` – validated word lists for the 22 categories (S1b) and the processing rules (S1c, S1d). Read by `src/psy.py`.
* `dataset.csv` – **not included**. The tweet texts are not redistributed (see the Ethics and Data Availability statements of the article). The scripts expect a CSV with the columns `full_text` and `label` (`stres` / `non-stres`), plus `id_str` and `created_at` for `build_splits.py`. Access to the data is available under a data use agreement; contact the corresponding author.
* `lexicons/` – created by `python src/download_lexicons.py` (InSet and the colloquial Indonesian lexicon; third-party resources, check their licences).

## Third-party resources

InSet and the colloquial Indonesian lexicon are third-party resources whose GitHub repositories state no licence; they are downloaded by `src/download_lexicons.py` and are not redistributed here.

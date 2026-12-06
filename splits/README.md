# Data splits

All splits use seed 42 and are rebuilt by the notebooks, so the same images land in the same split every time.

| Dataset | How the split is made | Train | Val | Test |
|---|---|---|---|---|
| HAM10000 | Stratified group k-fold on `lesion_id` (10 folds for test, then 9 for val), so no lesion appears in two splits | 8,013 | 1,010 | 992 |
| APTOS 2019 | Fixed files of the Kaggle copy `mariaherrerot/aptos2019`: `train_1.csv`, `valid.csv`, `test.csv` | 2,930 | 366 | 366 |
| Kvasir-v2 | Stratified 80/10/10, saved once in `kvasir_split.csv` (columns `file`, `label`, `split`) | 6,400 | 800 | 800 |

Cross-validation pools train + val of each dataset and re-splits it into k folds (grouped by lesion for HAM10000); the test sets never change.

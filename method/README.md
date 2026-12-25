# Method code, for reading

This is the code that made the results. It shows what was done, but the training does not run here, because it needs the articles.

| Folder | Content |
|---|---|
| `pipeline/split.py` | Splits by outlet. **Runs here** on any table with outlets and labels |
| `pipeline/feature_engineering.py` | The hand-made features of the classical models |
| `modeling/` | Training and evaluation of the five classical models, and leave-one-outlet-out |
| `transformer/folds.py`, `data.py` | The 50 splits, and the cleaning of the text |
| `transformer/december_probe.py` | The transformer of the main table |
| `transformer/experiment_data.py`, `embeddings.py`, `frozen_probe.py`, `finetune.py`, `collect.py` | The second attempt with 38 candidates |
| `transformer/leakage_checks.py` | Search for copies and for signs of the outlet. The function `similar_pairs` **runs here** |
| `transformer/score.py`, `reference_models.py` | Scores, and the classical models on the same splits |
| `scripts/` | The checks behind the limits: `evt_has_cluster`, title length, centring, reshuffled labels |

## Changes from the original

The calculations were not changed. These things were taken out or replaced, because they would reveal the outlets or need private files:

- **Names of outlets.** Lists of media names are empty or hold invented examples.
- **Random seeds of the splits.** With the original seeds and a list of outlets, the codes could be undone. The seeds shown are examples.
- **Names of single splits** in comments and examples.
- **Parts that only read private files:** the comparison of repeated training runs, the report writer, the first transformer version, the
  scraper and the text cleaning before it.

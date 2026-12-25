# METHOD CODE, FOR READING. It needs the article texts, which are not in this repository, so the
# training does not run here. See method/README.md. Changes from the original are listed there.
"""
What source-mean centring does to the 34 hand-crafted features. Thesis split, about 1 minute.

    python scripts/centring_check.py      writes results/limitations/centring_check.json

Two questions, each answered with raw and with centred features:
1. Test AUC of LightGBM with the published settings.
2. How often can a Random Forest name the outlet of a training article (19 outlets, 30% held out)?
   If centring removed the identity of the outlet, this share would fall.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modeling.loso import _center_by_source, _make_lgbm
from transformer.folds import outer_rows
from transformer.reference_models import read_features

OUTPUT = ROOT / "results" / "limitations" / "centring_check.json"


def main() -> None:
    warnings.filterwarnings("ignore")
    d, columns, x, _ = read_features()
    fold = outer_rows("thesis")
    train, test = fold["train"], fold["test"]
    label, source, country = d.label.to_numpy(), d.source.to_numpy(), d.country.to_numpy()
    centred = _center_by_source(x[train], x[test], source[train], source[test], country[train], country[test])

    fit_rows, held_out = train_test_split(np.arange(len(train)), test_size=0.3, random_state=0, stratify=source[train])
    result = {"features": len(columns), "split": "thesis split", "outlets": len(set(source[train]))}
    for name, (a, b) in {"raw": (x[train], x[test]), "centred": centred}.items():
        scaler = StandardScaler().fit(a)
        lgbm = _make_lgbm().set_params(n_jobs=2).fit(scaler.transform(a), label[train])
        forest = RandomForestClassifier(300, random_state=0, n_jobs=2).fit(a[fit_rows], source[train][fit_rows])
        result[name] = {
            "lightgbm_test_auc": float(roc_auc_score(label[test], lgbm.predict_proba(scaler.transform(b))[:, 1])),
            "outlet_named_correctly": float(accuracy_score(source[train][held_out], forest.predict(a[held_out]))),
        }
        print(name, result[name])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

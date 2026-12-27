"""What the final model costs in missed readmissions, next to the previous version (reporting only).

    python scripts/14_ethical_price.py

Reads the saved comparison tables of both versions; no model is run and nothing is chosen here.
Writes outputs/tables/ethical_price.json (shown on the About page).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from readmission_fairness import config as C  # noqa: E402

PREVIOUS = C.OUTPUT_DIR / "archive" / "v3_accuracy_priority" / "tables"


def final_row(folder, split):
    """Confusion counts of the final model, summed over the gender groups (they cover everyone)."""
    sel = json.loads((folder / "selected_final_model.json").read_text())
    g = pd.read_csv(folder / f"mitigation_{split}_by_group.csv")
    g = g[(g["candidate"] == sel["candidate"]) & (g["attribute"] == "gender")]
    n = {k: int(g[k].sum()) for k in ("TP", "FP", "FN", "TN")}
    return {"model": sel["model_type"], **n, "accuracy": (n["TP"] + n["TN"]) / sum(n.values()),
            "recall": n["TP"] / (n["TP"] + n["FN"])}


out = {}
for split in ("validation", "test"):
    a, b = final_row(PREVIOUS, split), final_row(C.TABLE_DIR, split)
    assert a["TP"] + a["FN"] == b["TP"] + b["FN"]
    out[split] = {"readmissions": b["TP"] + b["FN"], "previous": a, "final": b,
                  "more_missed": b["FN"] - a["FN"], "fewer_false_alerts": a["FP"] - b["FP"]}
(C.TABLE_DIR / "ethical_price.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))

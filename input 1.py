
"""Existing readmission prediction evaluation workflow (synthetic case study)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import brier_score_loss

ROOT = Path.cwd()
print([p.name for p in ROOT.iterdir()])
data = pd.read_csv(ROOT / "input 2.csv", parse_dates=["date"])
data = data.sort_values("date", kind="stable")
h = pd.read_csv(ROOT / "input 3.csv").set_index("hospital")
val = data[data.cohort.eq("validation")]
assert data.encounter_id.is_unique and len(val) == 1000
assert val.hospital.isin(["A", "B"]).all()


def score(d, p):
    """Existing shared-capacity evaluation used for the original predictions."""
    p = np.asarray(p)
    y = d.readmitted.to_numpy()
    site = d.hospital.to_numpy()
    assert len(p) == len(d) and np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all() and np.isin(y, [0, 1]).all()
    top = np.argsort(-p, kind="stable")[:len(d)//5]
    rec = {}
    for s in ["A", "B"]:
        positives = y[site == s].sum()
        assert positives > 0
        rec[s] = y[top][site[top] == s].sum() / positives
    return dict(brier=brier_score_loss(y, p), rec_A=rec["A"],
                rec_B=rec["B"], alerts=len(top),
                alert_A=int((site[top] == "A").sum()),
                alert_B=int((site[top] == "B").sum()))


print("Original validation performance:")
print(pd.Series(score(val, val.risk)).round(4))

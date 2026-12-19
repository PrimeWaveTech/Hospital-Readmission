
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

def cal(p,b):
    d = val.assign(p=p).groupby(["hospital",b], observed =False)
    return d.agg(n=("p", "size"),p=("p","mean"), y=("readmitted","mean"))

b =pd.cut(val.risk,np.linspace(0,1,6), include_lowest=True)
q =pd.qcut(val.risk,5)
print(cal(val.risk,b))
print(cal(val.risk,q))

def factor(h):
    return h.pos*h.rn/(h.neg*h.rp)

k,g = factor(h),factor(h.sum())
print(k,g)

def risk(d,w):
    if w==1:
        return d.risk
    f = g*(d.hospital.map(k)/g)**w
    p=d.risk
    return p*f/(1-p+p*f)

r =pd.DataFrame({w:score(val,risk(val,w)) for w in [-1,0,.5,1]}).T
print(r)

for w in [.1,.2,.3,.4]:
    r.loc[w]=score(val,risk(val,w))
def safe(r):
    x =r[["rec_A","rec_B"]]
    return x.ge(x.loc[-1]-.05).all(axis=1)
r["ok"]=safe(r)
print(r.sort_index())

w=r[r.ok].sort_index().brier.idxmin()
print("Locked:",w)
r["selected"] =r.index==w

for n,p in[("raw",val.risk),("selected",risk(val,w))]:
    c=cal(p,q)
    print(c)
    for s,d in c.groupby(level=0):
        plt.plot(d.p,d.y,"o-",label=f"{n} {s}")
plt.plot([0,1],[0,1], "--")
plt.xlabel("Mean predicted risk")
plt.ylabel("Observed readmission rate")
plt.legend()
plt.show()

t =data[data.cohort=="test"]
assert len(t)==1000 and val.date.max()+pd.Timedelta(days=30)<t.date.min()
z= pd.DataFrame({-1:score(t,t.risk),w:score(t,risk(t,w))}).T
z["ok"]=safe(z)
z["selected"]=z.index==w
print(z)

pd.concat({"validation": r ,"test":z},names=["cohort","strength"]).to_csv(ROOT/"final output 2.csv")

# strenght 0.2 passed both recall limits
#test Brier improved from 0.229 to 0.160
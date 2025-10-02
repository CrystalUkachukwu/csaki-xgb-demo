
# Optional: offline trainer to regenerate model.pkl locally
import numpy as np, pickle
USE_XGB = True
try:
    import xgboost as xgb
except Exception:
    USE_XGB = False
    from sklearn.ensemble import GradientBoostingClassifier

rng = np.random.default_rng(42)
n = 4000
preop_creat = rng.normal(1.1, 0.4, n).clip(0.3, 5.0)
chf = rng.integers(0, 2, n)
ckd = rng.integers(0, 2, n)
bypass = rng.normal(110, 35, n).clip(30, 300)
cross = rng.normal(65, 25, n).clip(10, 200)
uo = rng.normal(900, 400, n).clip(0, 4000)
maplow = rng.normal(25, 20, n).clip(0, 180)

X = np.c_[preop_creat, chf, ckd, bypass, cross, uo, maplow]

base = 0.08 + 0.12*(preop_creat>1.3) + 0.10*chf + 0.10*ckd
base += 0.0015*(bypass-90).clip(min=0) + 0.0018*(cross-60).clip(min=0)
base += 0.0009*(maplow-20).clip(min=0)
base += -0.00005*(uo-800)
prob = 1/(1+np.exp(-((base-0.2)*4)))
y = (rng.random(n) < prob).astype(int)

if USE_XGB:
    model = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.08,
                              subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                              eval_metric="logloss", n_jobs=2, random_state=42)
    model.fit(X, y)
else:
    from sklearn.ensemble import GradientBoostingClassifier
    model = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.08, random_state=42)
    model.fit(X, y)

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Saved model.pkl")

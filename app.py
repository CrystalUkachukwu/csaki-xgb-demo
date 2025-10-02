
import os
import numpy as np
import streamlit as st

USE_XGB = True
try:
    import xgboost as xgb
except Exception:
    USE_XGB = False
    from sklearn.ensemble import GradientBoostingClassifier

import pickle

st.set_page_config(page_title="CSA-AKI Risk (XGBoost Demo)", page_icon=":kidney:", layout="centered")

st.title("CSA-AKI Risk Prediction - XGBoost Demo")
st.caption("Educational demo - Not for clinical use")

st.markdown("""This mini-app demonstrates how a gradient-boosted decision tree model (XGBoost-style)
can combine pre-op, intra-op, and early post-op factors to predict the probability
of cardiac surgery-associated AKI.
""")

col1, col2 = st.columns(2)
with col1:
    preop_creat = st.number_input("Pre-op Creatinine (mg/dL)", min_value=0.2, max_value=10.0, value=1.3, step=0.1)
    chf = st.selectbox("Congestive Heart Failure (CHF)?", ["No", "Yes"])
    ckd = st.selectbox("Pre-existing Kidney Disease?", ["No", "Yes"])
with col2:
    bypass_time = st.number_input("Bypass Time (min)", min_value=0, max_value=600, value=120, step=5)
    crossclamp = st.number_input("Cross-clamp Time (min)", min_value=0, max_value=400, value=70, step=5)
    urine_output = st.number_input("Urine Output (mL, intra-op)", min_value=0, max_value=5000, value=800, step=50)

map_low = st.number_input("Minutes with MAP < 65 mmHg (intra-op)", min_value=0, max_value=600, value=20, step=5)

X = np.array([[
    preop_creat,
    1 if chf == "Yes" else 0,
    1 if ckd == "Yes" else 0,
    bypass_time,
    crossclamp,
    urine_output,
    map_low
]], dtype=float)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")

def train_fallback_model():
    rng = np.random.default_rng(42)
    n = 4000
    preop_creat = rng.normal(1.1, 0.4, n).clip(0.3, 5.0)
    chf = rng.integers(0, 2, n)
    ckd = rng.integers(0, 2, n)
    bypass = rng.normal(110, 35, n).clip(30, 300)
    cross = rng.normal(65, 25, n).clip(10, 200)
    uo = rng.normal(900, 400, n).clip(0, 4000)
    maplow = rng.normal(25, 20, n).clip(0, 180)

    Xs = np.c_[preop_creat, chf, ckd, bypass, cross, uo, maplow]

    base = 0.08 + 0.12*(preop_creat>1.3) + 0.10*chf + 0.10*ckd
    base += 0.0015*(bypass-90).clip(min=0) + 0.0018*(cross-60).clip(min=0)
    base += 0.0009*(maplow-20).clip(min=0)
    base += -0.00005*(uo-800)
    prob = 1/(1+np.exp(-((base-0.2)*4)))
    y = (rng.random(n) < prob).astype(int)

    if USE_XGB:
        import xgboost as xgb
        model = xgb.XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.08,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
            eval_metric="logloss", n_jobs=2, random_state=42
        )
        model.fit(Xs, y)
    else:
        from sklearn.ensemble import GradientBoostingClassifier
        model = GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.08, random_state=42
        )
        model.fit(Xs, y)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    return model

if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
else:
    model = train_fallback_model()

if st.button("Predict CSA-AKI Risk"):
    try:
        prob = float(model.predict_proba(X)[0,1])
    except Exception:
        prob = 0.0

    risk_pct = int(round(prob*100))
    if risk_pct < 10:
        band = "Low"; color = "green"
    elif risk_pct < 25:
        band = "Moderate"; color = "orange"
    else:
        band = "High"; color = "red"

    st.subheader(f"Predicted CSA-AKI Risk: {risk_pct}%")
    st.progress(min(risk_pct, 100))
    st.write(f"Risk band: **{band}**")

    with st.expander("What drives this prediction? (demo)"):
        st.write("Higher creatinine, CHF/CKD, longer bypass & cross-clamp, more MAP<65, and low urine output typically increase risk.")

st.markdown('---')
st.caption("Demo only - Not for clinical use.")

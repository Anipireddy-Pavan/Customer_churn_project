
# ======================================
# Customer Churn Prediction App
# Compatible with Streamlit >= 0.84
# ======================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ======================================
# Page Config (must be first)
# ======================================

st.set_page_config(
    page_title="ChurnIQ — Customer Intelligence",
    page_icon="🧠",
    layout="wide"
)

# ======================================
# Load Model & Preprocessors
# ======================================

@st.cache(allow_output_mutation=True)
def load_artifacts():
    model  = joblib.load("customer_churn_gradient_boosting.pkl")
    scaler = joblib.load("scaler.pkl")
    winsor = joblib.load("winsorizer.pkl")
    return model, scaler, winsor

model, scaler, winsor = load_artifacts()

# ======================================
# Custom CSS
# ======================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #0a0e1a;
}

.hero-wrap {
    background: linear-gradient(135deg, #0d1b2a 0%, #0a0e1a 60%, #0d1225 100%);
    border-bottom: 1px solid rgba(99,179,237,0.12);
    padding: 3rem 2rem 2.5rem;
    text-align: center;
    margin-bottom: 2rem;
    border-radius: 0 0 20px 20px;
}

.hero-badge {
    display: inline-block;
    background: rgba(99,179,237,0.10);
    border: 1px solid rgba(99,179,237,0.25);
    color: #63b3ed;
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 2px;
    text-transform: uppercase;
    padding: 5px 16px;
    border-radius: 20px;
    margin-bottom: 1.2rem;
}

.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 3.2rem;
    font-weight: 800;
    color: #f0f4ff;
    line-height: 1.1;
    margin: 0 0 0.6rem;
    letter-spacing: -1px;
}

.hero-title span { color: #63b3ed; }

.hero-sub {
    color: #8899bb;
    font-size: 1rem;
    font-weight: 300;
    max-width: 480px;
    margin: 0 auto;
    line-height: 1.6;
}

.stat-strip {
    display: flex;
    justify-content: center;
    gap: 2.5rem;
    margin-top: 2rem;
    flex-wrap: wrap;
}

.stat-item { text-align: center; }

.stat-num {
    font-family: 'Syne', sans-serif;
    font-size: 1.6rem;
    font-weight: 700;
    color: #63b3ed;
    line-height: 1;
}

.stat-label {
    font-size: 11px;
    color: #556688;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-top: 3px;
}

.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.85rem;
    font-weight: 700;
    color: #556688;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid rgba(99,179,237,0.10);
}

.input-panel {
    background: #0d1422;
    border: 1px solid rgba(99,179,237,0.10);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1.2rem;
}

.panel-label {
    font-size: 11px;
    color: #556688;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 0.8rem;
    font-weight: 500;
}

/* Input widget overrides */
label {
    color: #8899bb !important;
    font-size: 12px !important;
    font-weight: 500 !important;
}

input[type="number"] {
    background: #111827 !important;
    border: 1px solid rgba(99,179,237,0.15) !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
}

/* Button */
.stButton > button {
    background: linear-gradient(135deg, #2b6cb0 0%, #1a4a7a 100%);
    color: #f0f4ff;
    font-family: 'Syne', sans-serif;
    font-size: 1rem;
    font-weight: 700;
    letter-spacing: 1px;
    padding: 0.75rem 2rem;
    border: none;
    border-radius: 12px;
    width: 100%;
    margin-top: 0.8rem;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #3182ce 0%, #2b6cb0 100%);
    box-shadow: 0 8px 30px rgba(49,130,206,0.35);
}

/* Result cards */
.result-card {
    border-radius: 16px;
    padding: 2rem;
    margin-bottom: 1.2rem;
    border: 1px solid;
}

.result-card.high-risk {
    background: linear-gradient(135deg, #1a0a0a 0%, #2d0f0f 100%);
    border-color: rgba(245,101,101,0.30);
}

.result-card.low-risk {
    background: linear-gradient(135deg, #061612 0%, #0a2a20 100%);
    border-color: rgba(72,187,120,0.30);
}

.result-verdict {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    margin-bottom: 0.3rem;
}

.result-verdict.danger { color: #fc8181; }
.result-verdict.safe   { color: #68d391; }

.result-sub {
    color: #8899bb;
    font-size: 0.9rem;
    margin-bottom: 1.2rem;
}

.gauge-wrap { text-align: center; margin: 1rem 0; }

.gauge-label {
    font-family: 'Syne', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    line-height: 1;
}

.gauge-label.danger { color: #fc8181; }
.gauge-label.safe   { color: #68d391; }

.gauge-sub {
    font-size: 11px;
    color: #556688;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-top: 4px;
}

.prob-bar-wrap { margin: 1.2rem 0; }

.prob-bar-labels {
    display: flex;
    justify-content: space-between;
    color: #556688;
    font-size: 11px;
    margin-bottom: 6px;
}

.prob-bar-track {
    background: rgba(255,255,255,0.06);
    border-radius: 999px;
    height: 10px;
    overflow: hidden;
}

.prob-bar-fill {
    height: 100%;
    border-radius: 999px;
}

.prob-bar-fill.danger { background: linear-gradient(90deg, #c53030, #fc8181); }
.prob-bar-fill.safe   { background: linear-gradient(90deg, #276749, #68d391); }

.divider { height: 1px; background: rgba(99,179,237,0.08); margin: 1.2rem 0; }

.chips-row { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 1rem; }

.chip {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 8px;
    padding: 7px 12px;
    font-size: 11px;
    color: #8899bb;
}

.chip span {
    display: block;
    font-family: 'Syne', sans-serif;
    font-size: 0.95rem;
    font-weight: 700;
    color: #e2e8f0;
    margin-top: 2px;
}

.insight-row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 10px;
}

.insight-name { color: #8899bb; font-size: 12px; width: 130px; flex-shrink: 0; }

.insight-track {
    flex: 1;
    background: rgba(255,255,255,0.05);
    border-radius: 999px;
    height: 6px;
    overflow: hidden;
}

.insight-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #2b6cb0, #63b3ed);
}

.insight-val {
    color: #63b3ed;
    font-size: 11px;
    font-family: 'Syne', sans-serif;
    font-weight: 600;
    width: 34px;
    text-align: right;
}

.rec-item {
    padding: 10px 14px;
    margin-bottom: 8px;
    background: rgba(255,255,255,0.03);
    border-left: 3px solid rgba(99,179,237,0.4);
    border-radius: 6px;
    color: #8899bb;
    font-size: 13px;
}

.placeholder-box {
    background: #0d1422;
    border: 1px dashed rgba(99,179,237,0.15);
    border-radius: 16px;
    padding: 3rem 2rem;
    text-align: center;
}

.placeholder-icon { font-size: 3rem; margin-bottom: 1rem; }

.placeholder-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.1rem;
    color: #556688;
    font-weight: 600;
}

.placeholder-sub {
    font-size: 0.85rem;
    margin-top: 0.5rem;
    color: #334466;
}

.footer-wrap {
    text-align: center;
    padding: 2rem 1rem 3rem;
    border-top: 1px solid rgba(99,179,237,0.07);
    margin-top: 3rem;
}

.footer-wrap p { color: #334466; font-size: 12px; letter-spacing: 0.5px; }

#MainMenu { visibility: hidden; }
footer    { visibility: hidden; }
header    { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ======================================
# Hero Header
# ======================================

st.markdown("""
<div class="hero-wrap">
    <div class="hero-badge">🧠 AI-Powered Analytics</div>
    <div class="hero-title">Churn<span>IQ</span></div>
    <div class="hero-sub">
        Predict customer churn risk in real-time using
        Gradient Boosting trained on 440K+ records
    </div>
    <div class="stat-strip">
        <div class="stat-item">
            <div class="stat-num">99.97%</div>
            <div class="stat-label">ROC-AUC</div>
        </div>
        <div class="stat-item">
            <div class="stat-num">440K+</div>
            <div class="stat-label">Training Records</div>
        </div>
        <div class="stat-item">
            <div class="stat-num">GBM</div>
            <div class="stat-label">Model Type</div>
        </div>
        <div class="stat-item">
            <div class="stat-num">Real-time</div>
            <div class="stat-label">Inference</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ======================================
# Two-column layout
# ======================================

col_input, col_result = st.columns([1, 1])

# ── LEFT: Input Form ──

with col_input:

    st.markdown('<div class="section-title">📋 Customer Profile</div>', unsafe_allow_html=True)

    st.markdown('<div class="input-panel"><div class="panel-label">Demographic</div>', unsafe_allow_html=True)
    age               = st.number_input("Age", 18, 100, 30)
    gender            = st.selectbox("Gender", ["Female", "Male"])
    tenure            = st.number_input("Tenure (months)", 0, 120, 12)
    subscription_type = st.selectbox("Subscription Type", ["Basic", "Standard", "Premium"])
    contract_length   = st.selectbox("Contract Length", ["Monthly", "Quarterly", "Yearly"])
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="input-panel"><div class="panel-label">Behaviour & Spend</div>', unsafe_allow_html=True)
    usage_frequency  = st.number_input("Usage Frequency", 0, 100, 10)
    support_calls    = st.number_input("Support Calls", 0, 50, 2)
    payment_delay    = st.number_input("Payment Delay (days)", 0, 60, 0)
    last_interaction = st.number_input("Last Interaction (days)", 0, 365, 30)
    total_spend      = st.number_input("Total Spend ($)", 0.0, 10000.0, 300.0, step=10.0)
    st.markdown('</div>', unsafe_allow_html=True)

    predict_btn = st.button("🔍 Analyse Churn Risk")

# ── RIGHT: Results ──

with col_result:

    st.markdown('<div class="section-title">📊 Risk Analysis</div>', unsafe_allow_html=True)

    if not predict_btn:
        st.markdown("""
        <div class="placeholder-box">
            <div class="placeholder-icon">🎯</div>
            <div class="placeholder-title">Awaiting Input</div>
            <div class="placeholder-sub">
                Fill in the customer profile and click<br>Analyse Churn Risk to see results
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:
        # ── Feature engineering (same as training) ──
        avg_spend_per_month = total_spend / (tenure if tenure > 0 else 1)
        high_support_calls  = int(support_calls > 3)
        late_payment_flag   = int(payment_delay > 0)

        if tenure <= 12:
            tenure_group = "short"
        elif tenure <= 36:
            tenure_group = "Medium"
        else:
            tenure_group = "Long"

        input_df = pd.DataFrame([{
            "age": age,
            "tenure": tenure,
            "usage_frequency": usage_frequency,
            "support_calls": support_calls,
            "payment_delay": payment_delay,
            "total_spend": total_spend,
            "last_interaction": last_interaction,
            "avg_spend_per_month": avg_spend_per_month,
            "high_support_calls": high_support_calls,
            "late_payment_flag": late_payment_flag,
            "gender": gender,
            "subscription_type": subscription_type,
            "contract_length": contract_length,
            "tenure_group": tenure_group
        }])

        input_df = pd.get_dummies(
            input_df,
            columns=["gender", "subscription_type", "contract_length", "tenure_group"],
            drop_first=True
        )

        model_features = model.feature_names_in_
        input_df = input_df.reindex(columns=model_features, fill_value=0)

        winsor_cols = ["support_calls", "payment_delay", "total_spend", "avg_spend_per_month"]
        input_df[winsor_cols] = winsor.transform(input_df[winsor_cols])

        scaled_cols = [
            "age", "tenure", "usage_frequency",
            "support_calls", "payment_delay",
            "total_spend", "last_interaction",
            "avg_spend_per_month"
        ]
        input_df[scaled_cols] = scaler.transform(input_df[scaled_cols])

        churn_prob  = model.predict_proba(input_df)[0][1]
        pct         = churn_prob * 100
        is_risk     = churn_prob > 0.5
        risk_class  = "danger" if is_risk else "safe"
        card_class  = "high-risk" if is_risk else "low-risk"
        verdict     = "⚠️ High Risk" if is_risk else "✅ Low Risk"
        verdict_sub = "This customer is likely to churn soon." if is_risk else "This customer is likely to stay."

        # ── Result card ──
        st.markdown(f"""
        <div class="result-card {card_class}">
            <div class="result-verdict {risk_class}">{verdict}</div>
            <div class="result-sub">{verdict_sub}</div>
            <div class="gauge-wrap">
                <div class="gauge-label {risk_class}">{pct:.1f}%</div>
                <div class="gauge-sub">Churn Probability</div>
            </div>
            <div class="prob-bar-wrap">
                <div class="prob-bar-labels">
                    <span>0% Safe</span>
                    <span>100% Will Churn</span>
                </div>
                <div class="prob-bar-track">
                    <div class="prob-bar-fill {risk_class}" style="width:{pct:.1f}%"></div>
                </div>
            </div>
            <div class="divider"></div>
            <div class="chips-row">
                <div class="chip">Contract<span>{contract_length}</span></div>
                <div class="chip">Tenure<span>{tenure}mo</span></div>
                <div class="chip">Calls<span>{support_calls}</span></div>
                <div class="chip">Spend<span>${total_spend:,.0f}</span></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Key Risk Drivers ──
        st.markdown('<div class="section-title">🔑 Key Risk Drivers</div>', unsafe_allow_html=True)

        drivers = {
            "Support Calls":    min(support_calls / 10, 1.0),
            "Payment Delay":    min(payment_delay / 30, 1.0),
            "Low Usage":        1 - min(usage_frequency / 30, 1.0),
            "Short Tenure":     1 - min(tenure / 60, 1.0),
            "Last Interaction": min(last_interaction / 90, 1.0),
        }

        driver_html = '<div class="input-panel">'
        for name, val in drivers.items():
            driver_html += f"""
            <div class="insight-row">
                <div class="insight-name">{name}</div>
                <div class="insight-track">
                    <div class="insight-fill" style="width:{val*100:.0f}%"></div>
                </div>
                <div class="insight-val">{val*100:.0f}%</div>
            </div>"""
        driver_html += '</div>'

        st.markdown(driver_html, unsafe_allow_html=True)

        # ── Recommendations ──
        st.markdown('<div class="section-title">💡 Recommendations</div>', unsafe_allow_html=True)

        if is_risk:
            recs = [
                "🎁 Offer a loyalty discount or upgrade incentive",
                "📞 Proactive outreach via account manager",
                "📦 Suggest a longer contract with savings",
                "🔧 Review support ticket history for pain points",
            ]
        else:
            recs = [
                "🌟 Candidate for upsell to Premium plan",
                "📣 Enrol in referral or ambassador program",
                "📊 Monitor quarterly for behaviour shifts",
            ]

        rec_html = "".join(f'<div class="rec-item">{r}</div>' for r in recs)
        st.markdown(rec_html, unsafe_allow_html=True)

# ======================================
# Footer
# ======================================

st.markdown("""
<div class="footer-wrap">
    <p>ChurnIQ &nbsp;·&nbsp; Gradient Boosting &nbsp;·&nbsp; Streamlit</p>
    <p style="margin-top:4px;">© 2026 Customer Analytics Platform</p>
</div>
""", unsafe_allow_html=True)

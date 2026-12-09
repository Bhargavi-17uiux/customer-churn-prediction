# app.py : a small web app for the churn model
# Run it with:  streamlit run app.py
#
# What it does:
#   1. Shows a form where you enter one customer's details
#   2. The saved ML pipeline (churn_model.pkl) predicts the churn probability
#   3. An LLM (Google Gemini, free tier) writes a retention suggestion
#      (if there is no API key, a simple rule-based suggestion is used instead, so the app never breaks)
#   4. Every prediction is saved in a SQLite database and shown in the "History" tab

import os                      # read environment variables (for the API key)
import sqlite3                 # SQLite database: built into Python, nothing to install
from datetime import datetime  # time stamp for each saved prediction

import joblib                  # load the trained model file
import pandas as pd            # the model expects a pandas table (DataFrame) as input
import requests                # send an HTTP request to the Gemini API
import streamlit as st         # turns this Python script into a web page

MODEL_PATH = "churn_model.pkl"     # file created by the last phase of the notebook
DB_PATH = "predictions.db"         # SQLite database file (created automatically on first run)
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")  # which Gemini model to call; change it if Google renames it


# ------------------------------------------------------------------ loading the model
@st.cache_resource                 # load the model ONCE and reuse it (Streamlit re-runs the script on every click)
def load_model():
    return joblib.load(MODEL_PATH)  # the whole pipeline: preprocessing + Random Forest


# ------------------------------------------------------------------ database helpers
def init_db():
    """Create the predictions table if it does not exist yet."""
    with sqlite3.connect(DB_PATH) as conn:           # open (or create) the database file
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,  -- unique number for each row
                created_at TEXT,                       -- when the prediction was made
                tenure INTEGER,
                contract TEXT,
                internet_service TEXT,
                payment_method TEXT,
                monthly_charges REAL,
                churn_probability REAL,                -- 0 to 1
                risk TEXT,                             -- High / Medium / Low
                suggestion TEXT                        -- the retention suggestion we showed
            )""")


def save_prediction(row, prob, risk, suggestion):
    """Insert one prediction into the database."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO predictions (created_at, tenure, contract, internet_service, payment_method, "
            "monthly_charges, churn_probability, risk, suggestion) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            # the "?" placeholders keep the query safe from SQL injection
            (datetime.now().strftime("%Y-%m-%d %H:%M"), row["tenure"], row["Contract"],
             row["InternetService"], row["PaymentMethod"], row["MonthlyCharges"],
             round(prob, 4), risk, suggestion))


def load_history():
    """Read all saved predictions, newest first."""
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC", conn)


# ------------------------------------------------------------------ retention suggestion
def get_api_key():
    """Find the Gemini key in Streamlit secrets or an environment variable. Returns None if missing."""
    try:
        if "GEMINI_API_KEY" in st.secrets:            # Streamlit Cloud: set it in the app's "Secrets"
            return st.secrets["GEMINI_API_KEY"]
    except Exception:                                 # no secrets file at all -> that's fine
        pass
    return os.environ.get("GEMINI_API_KEY")           # local: export GEMINI_API_KEY=...


def rule_based_suggestion(row, prob):
    """Simple fallback suggestion built from the main churn drivers found in the notebook."""
    tips = []
    if row["Contract"] == "Month-to-month":
        tips.append("offer a discount for switching to a 1-year contract")
    if row["tenure"] < 12:
        tips.append("add them to a new-customer care programme with a welcome call")
    if row["TechSupport"] == "No" and row["InternetService"] != "No":
        tips.append("give 3 months of free tech support")
    if row["PaymentMethod"] == "Electronic check":
        tips.append("offer a small bonus for switching to automatic payment")
    if row["InternetService"] == "Fiber optic":
        tips.append("check their fiber service quality and review their price plan")
    if not tips:
        tips.append("keep the relationship warm with a loyalty thank-you message")
    return f"Churn risk {prob:.0%}. Suggested actions: " + "; ".join(tips) + "."


def llm_suggestion(row, prob):
    """Ask Gemini for a short retention suggestion. Returns (text, source)."""
    api_key = get_api_key()
    if not api_key:                                   # no key -> graceful fallback, no crash
        return rule_based_suggestion(row, prob), "rule-based (no Gemini API key set)"

    prompt = (                                        # prompt engineering: role + data + clear instructions + format
        "You are a customer retention expert at a telecom company.\n"
        f"Customer details: {row}\n"
        f"Our ML model predicts a {prob:.0%} probability that this customer will leave.\n"
        "Suggest 2-3 specific, practical retention actions for this customer. "
        "Keep it under 80 words, plain English, as bullet points."
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    try:
        resp = requests.post(url, params={"key": api_key},
                             json={"contents": [{"parts": [{"text": prompt}]}]},
                             timeout=20)              # do not wait forever
        resp.raise_for_status()                       # turn HTTP errors (bad key, quota) into exceptions
        text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        return text.strip(), f"Gemini ({GEMINI_MODEL})"
    except Exception as e:                            # any problem -> fall back instead of crashing
        return rule_based_suggestion(row, prob), f"rule-based (Gemini call failed: {type(e).__name__})"


# ------------------------------------------------------------------ the web page
st.set_page_config(page_title="Churn Predictor", page_icon="📞")
st.title("📞 Customer Churn Predictor")
st.caption("Enter a customer's details to see how likely they are to leave, and what to do about it.")

if not os.path.exists(MODEL_PATH):                    # helpful message instead of a crash
    st.error("churn_model.pkl not found. Run the notebook first and put the file next to app.py.")
    st.stop()

model = load_model()
init_db()

tab_predict, tab_history = st.tabs(["🔮 Predict", "🗂 History"])

with tab_predict:
    with st.form("customer_form"):                    # a form: nothing runs until "Predict" is clicked
        st.subheader("Account")
        c1, c2 = st.columns(2)
        tenure = c1.slider("Tenure (months with us)", 0, 72, 5)
        monthly = c2.number_input("Monthly charges ($)", 18.0, 120.0, 80.0, step=0.5)
        contract = c1.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        payment = c2.selectbox("Payment method", ["Electronic check", "Mailed check",
                                                  "Bank transfer (automatic)", "Credit card (automatic)"])
        paperless = c1.selectbox("Paperless billing", ["Yes", "No"])

        st.subheader("Services")
        c3, c4 = st.columns(2)
        phone = c3.selectbox("Phone service", ["Yes", "No"])
        multi = c4.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        internet = c3.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        # the six add-on services all have the same three options
        addon_opts = ["No", "Yes", "No internet service"]
        security = c4.selectbox("Online security", addon_opts)
        backup = c3.selectbox("Online backup", addon_opts)
        protection = c4.selectbox("Device protection", addon_opts)
        support = c3.selectbox("Tech support", addon_opts)
        tv = c4.selectbox("Streaming TV", addon_opts)
        movies = c3.selectbox("Streaming movies", addon_opts)

        st.subheader("Customer")
        c5, c6 = st.columns(2)
        gender = c5.selectbox("Gender", ["Female", "Male"])
        senior = c6.selectbox("Senior citizen", ["No", "Yes"])
        partner = c5.selectbox("Partner", ["No", "Yes"])
        dependents = c6.selectbox("Dependents", ["No", "Yes"])

        submitted = st.form_submit_button("Predict churn", type="primary")

    if submitted:
        # Build ONE row with exactly the same column names the model was trained on
        row = {
            "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0, "Partner": partner,
            "Dependents": dependents, "tenure": tenure, "PhoneService": phone, "MultipleLines": multi,
            "InternetService": internet, "OnlineSecurity": security, "OnlineBackup": backup,
            "DeviceProtection": protection, "TechSupport": support, "StreamingTV": tv,
            "StreamingMovies": movies, "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly,
            "TotalCharges": round(tenure * monthly, 2),   # approximate total = months x monthly charge
        }
        X_new = pd.DataFrame([row])                       # a table with one row
        prob = float(model.predict_proba(X_new)[0, 1])    # probability of class 1 (churn)

        if prob >= 0.6:
            risk, show = "High", st.error
        elif prob >= 0.4:
            risk, show = "Medium", st.warning
        else:
            risk, show = "Low", st.success

        st.metric("Churn probability", f"{prob:.0%}")
        st.progress(prob)
        show(f"**{risk} risk** of leaving")

        with st.spinner("Writing a retention suggestion..."):
            suggestion, source = llm_suggestion(row, prob)
        st.subheader("💡 Retention suggestion")
        st.markdown(suggestion)
        st.caption(f"Source: {source}")

        save_prediction(row, prob, risk, suggestion)      # store it in SQLite
        st.caption("Saved to prediction history.")

with tab_history:
    history = load_history()
    if history.empty:
        st.info("No predictions yet. Make one in the Predict tab.")
    else:
        st.write(f"{len(history)} predictions saved")
        st.dataframe(history, width="stretch", hide_index=True)

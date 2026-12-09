# 📞 Customer Churn Prediction

Predict which telecom customers are likely to leave (churn), so the company can act **before** they go.
An end-to-end ML project: EDA → cleaning → preprocessing pipeline → imbalance handling → 3 models → evaluation →
tuning → a deployed Streamlit web app with LLM-generated retention suggestions and a SQLite prediction history.

## Results (test set, 1,409 unseen customers)

Final model: **tuned Random Forest** (chosen by 5-fold cross-validation F1 on the training data).

| Metric | Score |
|---|---|
| **Recall (churn)** | **0.79**: catches 79% of customers who actually leave |
| Precision (churn) | 0.52 |
| F1 (churn) | 0.63 |
| ROC-AUC | 0.84 |
| Accuracy | 0.75 (an "always says No" model gets 0.73 but catches 0 churners) |

Model comparison (5-fold CV on training data):

| Model | Recall | F1 | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.80 | 0.63 | 0.85 |
| Random Forest | 0.76 | 0.63 | 0.85 |
| XGBoost | 0.77 | 0.63 | 0.84 |

**Top churn drivers:** month-to-month contract, short tenure, no online security, fiber optic internet,
no tech support, electronic check payment.

## Project files

| File | What it is |
|---|---|
| `churn_prediction.ipynb` | The full ML notebook, phases 1–10, every line commented |
| `app.py` | Streamlit web app (prediction + Gemini suggestion + SQLite history) |
| `churn_model.pkl` | The trained pipeline (preprocessing + model), created by the notebook |
| `data/Telco-Customer-Churn.csv` | The dataset (IBM Telco Customer Churn, 7,043 rows) |
| `requirements.txt` | Libraries to install |
| `WALKTHROUGH.md` | Phase-by-phase explanation, project story and interview Q&A |

## Tech stack

Python · pandas · NumPy · Matplotlib/Seaborn · scikit-learn (Pipeline, ColumnTransformer, GridSearchCV) · XGBoost ·
joblib · Streamlit · Google Gemini API · SQLite

---

## How to run

### Option A: Google Colab (easiest, nothing to install)

1. Go to <https://colab.research.google.com> → **File → Upload notebook** → choose `churn_prediction.ipynb`.
2. **Runtime → Run all**. The notebook downloads the data from the internet by itself.
3. The last cell downloads `churn_model.pkl` to your computer.

> If you retrain in Colab, run `import sklearn; print(sklearn.__version__)` and put that version in
> `requirements.txt` (a saved model should be loaded with the same scikit-learn version it was trained with).

### Option B: On your laptop (VS Code)

```bash
# 1. open a terminal inside the project folder
python -m venv venv                 # create an isolated Python environment (optional but clean)
venv\Scripts\activate               # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt     # install the libraries
pip install notebook ipykernel      # only needed to run the notebook

# 2. (optional) re-run the notebook: open churn_prediction.ipynb in VS Code -> "Run All"

# 3. start the web app
streamlit run app.py                # opens http://localhost:8501 in your browser
```

### Turn on the Gemini suggestion (optional, free)

Without a key the app still works and shows a **rule-based** suggestion. To get LLM suggestions:

1. Get a free key at <https://aistudio.google.com/apikey>.
2. Local: copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and paste the key.
   (Or set an environment variable `GEMINI_API_KEY`.)
3. The app calls the `gemini-2.5-flash` model. If Google renames models, set `GEMINI_MODEL` to a current one.

---

## Put it on GitHub

1. Create a free account at <https://github.com>, then **New repository** → name it `customer-churn-prediction` → Public → Create.
2. Easiest way: on the new repo page click **"uploading an existing file"**, drag in all the project files
   (not `secrets.toml`, never upload your key), and click **Commit changes**.
3. Or with git in a terminal:
   ```bash
   git init
   git add .
   git commit -m "Customer churn prediction project"
   git branch -M main
   git remote add origin https://github.com/<your-username>/customer-churn-prediction.git
   git push -u origin main
   ```

## Deploy free on Streamlit Community Cloud

1. Go to <https://share.streamlit.io> and sign in with GitHub.
2. **Create app** → pick your repo, branch `main`, main file `app.py` → **Deploy**.
3. (Optional) In the app's **Settings → Secrets**, paste: `GEMINI_API_KEY = "your-key"`.
4. You get a public link like `https://your-app.streamlit.app`. Put it on your resume and in the repo description.

Note: on Streamlit Cloud the SQLite file resets when the app restarts. That is fine for a demo; a real product would
use a hosted database (e.g. PostgreSQL).

---

## Resume line

> **Customer Churn Prediction** | Python, scikit-learn, XGBoost, Streamlit, Gemini API, SQLite
> - Built an end-to-end churn prediction system on 7,043 telecom customers: EDA, data cleaning, and a leak-free
>   scikit-learn Pipeline (one-hot encoding, scaling, stratified split).
> - Handled 26.5% class imbalance with class weighting; compared Logistic Regression, Random Forest and XGBoost
>   using 5-fold cross-validation and tuned with GridSearchCV, reaching **79% recall and 0.84 ROC-AUC** on unseen data.
> - Deployed as a Streamlit web app that generates LLM-based retention suggestions (Gemini) and logs predictions to SQLite.

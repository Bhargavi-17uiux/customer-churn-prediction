# Customer Churn Prediction: Walkthrough and Interview Prep

This guide explains the project in simple words, phase by phase, so you can explain every decision in an interview.
All numbers below are the real results from running the notebook.

---

## 1. The 2-minute project story (say this out loud until it feels natural)

> "Telecom companies lose customers every month, and getting a new customer costs about five times more than keeping
> one. So I built a model that predicts which customers are likely to leave, so the company can offer them something
> before they go.
>
> I used the IBM Telco dataset: about 7,000 customers with details like tenure, contract type, monthly charges and
> services. In EDA I found that only 26.5% of customers churn, so the data is imbalanced, and that month-to-month
> customers churn at 43% compared with just 3% for two-year contracts. I also found a hidden data problem:
> TotalCharges was stored as text, and 11 rows had a blank space. They were all brand-new customers with zero tenure,
> so I filled them with 0.
>
> For preprocessing I used a scikit-learn Pipeline with one-hot encoding and scaling, and I split the data 80/20 with
> stratify before fitting anything, to avoid data leakage. I handled the imbalance with class weights.
>
> I compared Logistic Regression, Random Forest and XGBoost with 5-fold cross-validation. I focused on recall, because
> missing a customer who leaves is more expensive than giving an unnecessary discount. After tuning with GridSearchCV,
> the final Random Forest catches 79% of churners on unseen data with a ROC-AUC of 0.84. A model that always says
> 'no churn' would be 73% accurate but catch nobody, which is why I didn't use accuracy.
>
> The top drivers were month-to-month contracts, short tenure, no online security, fiber optic internet and no tech
> support. Finally I deployed it as a Streamlit app: you enter a customer's details, get the churn probability, and a
> Gemini LLM writes a retention suggestion. Every prediction is saved in a SQLite database."

---

## 2. Phase by phase, in simple words

### Phase 1: Problem definition
- **What:** predict `Churn` (Yes/No) → **binary classification**, **supervised learning** (we have past labelled examples).
- **Why recall:** there are two kinds of mistakes.
  - **False Negative** (we say "stays" but they leave): we lose the customer. **Expensive.**
  - **False Positive** (we say "leaves" but they would have stayed): we give an unneeded discount. **Cheaper.**
  - Recall measures how many real leavers we catch, so it fights the expensive mistake.

### Phase 2: Data loading
- `pd.read_csv()` reads the file into a **DataFrame** (a table).
- 7,043 rows (customers) × 21 columns. `customerID` is just a label, so it is dropped later.

### Phase 3: EDA (Exploratory Data Analysis)
- `df.info()` → column types. **Spotted:** `TotalCharges` is text, not a number.
- `df.describe()` → mean, min, max etc. Tenure is 0–72 months; monthly charges are $18–$119.
- `value_counts()` on Churn → **73.5% No, 26.5% Yes** → imbalanced.
- Key findings (real numbers):

| Finding | Number |
|---|---|
| Churn rate, month-to-month contract | **42.7%** |
| Churn rate, one-year contract | 11.3% |
| Churn rate, two-year contract | **2.8%** |
| New customers (low tenure) | churn the most |
| Churners | pay higher monthly charges on average |
| Correlation tenure ↔ TotalCharges | ≈ 0.83 (total = monthly × months) |

### Phase 4: Data cleaning
- `pd.to_numeric(..., errors="coerce")` turns text into numbers; anything that is not a number (the `" "`) becomes `NaN`.
- The 11 `NaN` rows all had **tenure = 0** → new customers not billed yet → filled with **0** (business logic, not a guess).
- No duplicates. Dropped `customerID`. Target mapped Yes → 1, No → 0.

### Phase 5: Preprocessing (and no data leakage)
- **One-hot encoding** for text columns (e.g. `Contract` → 3 columns of 0/1). Not label numbers 0/1/2, because the
  model would think "Two year" > "One year" mathematically.
- **StandardScaler** for numbers: mean 0, standard deviation 1, so big numbers (TotalCharges in thousands) don't dominate.
- **`ColumnTransformer`** applies the scaler to number columns and the encoder to text columns.
- **`Pipeline`** = preprocessing → model, as one object.
- **`train_test_split(test_size=0.2, stratify=y)`**: 5,634 train / 1,409 test, both exactly 26.5% churn.
- **Data leakage** = test information sneaking into training. Because the scaler and encoder live inside the
  pipeline, they learn only from the training data (and only from the training folds during cross-validation).

### Phase 6: Class imbalance
- Used **`class_weight="balanced"`** (Logistic Regression, Random Forest): mistakes on churners cost more in training.
- XGBoost: **`scale_pos_weight = 4139 / 1495 ≈ 2.77`** (stayers ÷ churners) does the same thing.
- Did not use SMOTE: not needed, and it adds complexity (it must only be applied inside training folds).
- The **test set is never balanced**: it must look like the real world.

### Phase 7: Models
| Model | Simple idea |
|---|---|
| Logistic Regression | Weighted sum of features → sigmoid → probability between 0 and 1. A baseline, easy to explain. |
| Random Forest | Many decision trees trained on random samples of rows and features; they **vote** (bagging). |
| XGBoost | Trees built **one after another**, each fixing the previous ones' errors (boosting). |

5-fold cross-validation results (training data):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.748 | 0.517 | 0.801 | 0.628 | 0.846 |
| Random Forest | 0.764 | 0.539 | 0.761 | 0.631 | 0.845 |
| XGBoost | 0.758 | 0.530 | 0.773 | 0.629 | 0.844 |

**Honest takeaway:** all three are very close. On this clean, mostly linear dataset, the simple model is as good as
the fancy ones. Saying this in an interview shows maturity.

### Phase 8: Evaluation (test set, 1,409 customers)
| Model (default settings) | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.738 | 0.504 | 0.783 | 0.614 | 0.842 |
| Random Forest | 0.762 | 0.536 | 0.773 | 0.633 | 0.842 |
| XGBoost | 0.754 | 0.525 | 0.765 | 0.622 | 0.842 |
| "Always No" baseline | 0.735 | – | **0.000** | – | – |

**Threshold trade-off** (Logistic Regression):

| Threshold | Precision | Recall | Customers flagged |
|---|---|---|---|
| 0.3 | 0.429 | 0.928 | 808 |
| 0.4 | 0.467 | 0.866 | 694 |
| 0.5 | 0.504 | 0.783 | 581 |
| 0.6 | 0.540 | 0.706 | 489 |
| 0.7 | 0.603 | 0.602 | 373 |

Lower the threshold → catch more churners but send more discounts. The business chooses based on cost.

### Phase 9: Tuning and feature importance
- **GridSearchCV** tried every combination with 5-fold CV, scoring on **F1** (tuning on recall alone would reward
  flagging everyone).
  - Logistic Regression best: `C = 0.1` (CV F1 0.629)
  - Random Forest best: `max_depth = 10, min_samples_leaf = 20` (CV F1 0.634) → **chosen**
- Chose the final model by **CV score, not test score**, so the test set stays an honest final exam.
- **Final model on the test set:** recall **0.791**, precision 0.522, F1 0.629, ROC-AUC **0.843**, accuracy 0.752.
- **Confusion matrix (final):** of 374 real churners, 296 caught and 78 missed; of 1,035 stayers, 764 correct and 271 false alarms.
- **Top features (Random Forest importance):** Contract month-to-month 0.156, tenure 0.118, OnlineSecurity = No 0.083,
  TotalCharges 0.080, Contract two-year 0.077, TechSupport = No 0.063, Fiber optic 0.059, Electronic check 0.043.
- **Direction (Logistic Regression coefficients):** month-to-month (+0.69) and fiber optic (+0.40) push towards
  churn; tenure (−0.97) and two-year contract (−0.65) push towards staying.

### Phase 10: Deployment
- `joblib.dump(final_model, "churn_model.pkl")` saves the **whole pipeline**, so the app can pass raw inputs.
- `app.py` (Streamlit): form → one-row DataFrame → `predict_proba` → risk level (High ≥ 60%, Medium ≥ 40%, Low).
- `@st.cache_resource` loads the model once instead of on every click.

### Phase 11: LLM retention suggestion (AI engineer angle)
- Sends the customer details + churn probability to **Gemini** with a prompt that gives a **role** ("retention
  expert"), the **data**, clear **instructions** and an **output format** (2–3 bullets, under 80 words).
- **Graceful degradation:** no key, a wrong key or a network error → a rule-based suggestion instead of a crash.
- The API key is read from Streamlit secrets or an environment variable, never written in the code.

### Phase 12: SQLite history
- `CREATE TABLE IF NOT EXISTS predictions (...)`, `INSERT ... VALUES (?, ?, ...)`, `SELECT * ... ORDER BY id DESC`.
- `?` placeholders = **parameterized queries** → protects against SQL injection.

---

## 3. Likely interview questions with answers

**Problem and data**

1. **Why is this a classification problem and not regression?**
   The output is a category (churn: yes/no), not a continuous number. Regression would be for something like
   "how much will they spend next month".

2. **What is the class imbalance in your data and why does it matter?**
   26.5% churn vs 73.5% stay. A model can get 73.5% accuracy by always saying "No" and still catch zero churners,
   so accuracy is misleading and the model may ignore the minority class unless we handle it.

3. **Why did you focus on recall?**
   A missed churner (False Negative) means lost revenue; a false alarm (False Positive) only costs a discount.
   Recall = TP / (TP + FN) directly measures how many leavers we catch.

4. **What data-quality issue did you find?**
   TotalCharges was stored as text. 11 rows had a blank space, which pandas doesn't count as missing.
   I converted with `pd.to_numeric(errors="coerce")`, found all 11 had tenure 0, and filled them with 0.

5. **Why fill with 0 and not the mean?**
   Those customers just joined and haven't been billed, so their true total is 0. The mean (≈$2,280) would invent
   money they never paid. Business logic beats a statistical guess.

6. **What did EDA tell you?**
   Month-to-month contracts churn at 42.7% vs 2.8% for two-year. New customers, fiber optic users, electronic check
   payers and customers without tech support churn more. Churners pay higher monthly charges.

**Preprocessing**

7. **Why one-hot encoding instead of label encoding for Contract?**
   Label encoding (0, 1, 2) creates a fake order and fake distances. One-hot creates separate 0/1 columns, so no
   order is implied. Label encoding is fine for a binary Yes/No or for tree models, but one-hot is safer in general.

8. **Why scale features? Do all models need it?**
   Logistic Regression uses weighted sums and regularization, so features on bigger scales would dominate. Tree models
   (Random Forest, XGBoost) split on thresholds and don't need scaling, but it doesn't hurt.

9. **What is data leakage and how did you prevent it?**
   When information from the test set influences training, giving over-optimistic scores. I split the data first and
   put the scaler and encoder inside a Pipeline, so they're fitted only on training data, including inside each
   cross-validation fold. I also chose the final model using CV scores, not test scores.

10. **What does `stratify=y` do?**
    It keeps the same class ratio in train and test (both 26.5% churn), so the test set is representative.

11. **What does `handle_unknown="ignore"` do in OneHotEncoder?**
    If the app sends a category the model never saw in training, it is encoded as all zeros instead of crashing.

**Models**

12. **Explain Logistic Regression simply.**
    It computes a weighted sum of the features and passes it through a sigmoid function, which squeezes it into a
    probability between 0 and 1. Above a threshold (default 0.5) → predict churn.

13. **Random Forest vs XGBoost?**
    Random Forest = bagging: many independent trees on random samples, then a vote; it mainly reduces variance.
    XGBoost = boosting: trees built in sequence, each correcting the previous errors; it mainly reduces bias and is
    often the strongest on tabular data, but has more settings to tune.

14. **How did you handle imbalance?**
    `class_weight="balanced"` for Logistic Regression and Random Forest, and `scale_pos_weight ≈ 2.77` for XGBoost, so
    errors on churners cost more during training. I never balanced the test set.

15. **What is SMOTE and why didn't you use it?**
    SMOTE creates synthetic minority samples by interpolating between neighbours. Class weights gave good recall
    without adding a library, and SMOTE must be applied only inside training folds (with an imblearn pipeline) to
    avoid leakage, which adds complexity.

16. **What is overfitting and how did you control it?**
    The model memorises training data and fails on new data. I used shallow trees / `min_samples_leaf` / `max_depth`,
    subsampling in XGBoost, regularization (`C`) in Logistic Regression, and checked with cross-validation.

**Evaluation**

17. **Explain your confusion matrix.**
    Of 374 real churners in the test set, the final model caught 296 (TP) and missed 78 (FN). Of 1,035 stayers, 764
    were correct (TN) and 271 were false alarms (FP).

18. **Precision vs recall, in one line each?**
    Precision: of the customers we flagged, how many really left (52%). Recall: of the customers who left, how many we
    flagged (79%).

19. **What is ROC-AUC? What does 0.84 mean?**
    The ROC curve plots true positive rate vs false positive rate at every threshold; AUC is the area under it.
    0.84 means: pick a random churner and a random stayer, and 84% of the time the model gives the churner a higher
    churn probability. 0.5 = coin flip, 1.0 = perfect.

20. **Why is your precision only ~0.52? Is that bad?**
    It's a deliberate trade-off: we pushed recall up with class weights. Half of the flagged customers are real
    churners, which is good for a cheap retention offer. If offers were expensive, I'd raise the threshold
    (at 0.7, precision is 0.60 but recall drops to 0.60).

21. **What is cross-validation and why use it?**
    Split training data into 5 folds; train on 4, validate on 1, rotate 5 times, average. It gives a more reliable
    score than one split and shows stability (recall std ≈ 0.03–0.04).

22. **Why were all three models so close?**
    The dataset is small and clean, and the main patterns (contract, tenure) are fairly simple and close to linear,
    so complex models don't add much. In that case I'd prefer the simpler, more explainable model in production.

**Tuning, interpretation, deployment**

23. **How did you tune? Why F1 and not recall?**
    GridSearchCV with 5-fold CV. Tuning only for recall would favour a model that flags everyone (recall 1.0, useless
    precision). F1 balances both; then I control recall further with the threshold.

24. **What drives churn according to your model?**
    Month-to-month contract, short tenure, no online security, high total/monthly charges, no tech support, fiber
    optic and electronic check. Long tenure and two-year contracts keep customers.

25. **How would the business use this model?**
    Score all customers every month, send the high-risk ones to the retention team with targeted offers: contract
    upgrade discount, free tech support, auto-pay bonus, extra care in the first months.

26. **How did you deploy it?**
    Saved the full pipeline with joblib, built a Streamlit app that loads it, and hosted it free on Streamlit Community
    Cloud from GitHub.

27. **What does the LLM add, and what if the API fails?**
    The ML model says *who* is at risk; the LLM turns the numbers into a plain-English action plan for the retention
    team. If there's no key or the call fails, the app falls back to rule-based suggestions, so it never breaks.

28. **Why SQLite?**
    It's built into Python, needs no server, and is enough to log predictions for a demo. In production I'd use
    PostgreSQL or a cloud database, because Streamlit Cloud's disk resets.

29. **What would you improve with more time?**
    Feature engineering (tenure groups, number of services), probability calibration, SHAP values to explain each
    individual prediction, monitoring for data drift, retraining on new data, and A/B testing the retention offers.

30. **What was the hardest part?**
    (Make this your own.) Example: "Understanding why 73% accuracy was actually bad. That changed how I think about
    metrics: the right metric depends on the business cost of each mistake."

---

## 4. Glossary (quick revision)

| Term | Meaning |
|---|---|
| Feature (X) | An input column used to predict |
| Target (y) | The answer column we predict (`Churn`) |
| `fit` | Learn from data |
| `predict` / `predict_proba` | Give the class / the probability |
| Pipeline | Chain of steps treated as one model |
| ColumnTransformer | Applies different steps to different columns |
| Stratify | Keep class proportions the same across splits |
| Hyperparameter | A setting chosen before training (e.g. `max_depth`) |
| Cross-validation | Repeated train/validate on different folds |
| Threshold | Probability cut-off for saying "churn" (default 0.5) |

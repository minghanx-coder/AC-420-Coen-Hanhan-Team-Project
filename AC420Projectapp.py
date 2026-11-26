"""
Financial distress risk estimator (Streamlit app).

Needs model.joblib and requirements.txt in the same GitHub repo.
Run locally with:  streamlit run app.py
"""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Financial Distress Risk", page_icon="📊")

# Must match the column order the model was trained on
FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
]
AVERAGE_RATE = 0.067  # share of people in the training data who went into distress


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


model = load_model()

st.title("Financial distress risk estimator")
st.write(
    "Estimates the chance that someone will be **90+ days late on a payment(Credit card, Mortgage, Student Loan, etc) "
    "within the next 2 years**, using a random forest trained on Kaggle's "
    "*Give Me Some Credit* data."
)

with st.form("inputs"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=18, max_value=110, value=40)
        income = st.number_input(
            "Monthly income ($)", min_value=0, max_value=1_000_000, value=5000, step=100
        )
        debt_payments = st.number_input(
            "Monthly debt payments ($)",
            min_value=0, max_value=1_000_000, value=1500, step=50,
            help="Loan payments, credit card minimums, rent or mortgage, alimony.",
        )
        open_lines = st.number_input(
            "Open loans and credit cards", min_value=0, max_value=60, value=8
        )

    with col2:
        balance = st.number_input(
            "Total credit card balances ($)", min_value=0, max_value=10_000_000, value=2000, step=100
        )
        limit = st.number_input(
            "Total credit card limits ($)", min_value=0, max_value=10_000_000, value=10000, step=100
        )
        late_30 = st.number_input(
            "Times 30–59 days late (last 2 years)", min_value=0, max_value=50, value=0
        )
        late_60 = st.number_input(
            "Times 60–89 days late (last 2 years)", min_value=0, max_value=50, value=0
        )
        late_90 = st.number_input(
            "Times 90+ days late (ever)", min_value=0, max_value=50, value=0
        )

    submitted = st.form_submit_button("Calculate my risk", type="primary")

if submitted:
    # Turn the friendly inputs into the model's features, with the same caps used in training
    if limit > 0:
        utilization = balance / limit
    else:
        utilization = 1.0 if balance > 0 else 0.0
    utilization = min(utilization, 2)

    debt_ratio = debt_payments / income if income > 0 else 5
    debt_ratio = min(debt_ratio, 5)

    row = pd.DataFrame(
        [[utilization, age, late_30, late_60, late_90, debt_ratio, income, open_lines]],
        columns=FEATURES,
    )
    prob = model.predict_proba(row)[0, 1]

    st.divider()
    st.metric(
        "Estimated chance of financial distress",
        f"{prob:.1%}",
        delta=f"{(prob - AVERAGE_RATE) * 100:+.1f} points vs. average borrower",
        delta_color="inverse",
    )
    st.progress(min(float(prob), 1.0))

    if prob < 0.05:
        st.success("Low risk")
    elif prob < 0.15:
        st.warning("Moderate risk")
    else:
        st.error("High risk")

    st.caption(
        f"Credit utilization used: {utilization:.0%} · Debt-to-income ratio used: {debt_ratio:.2f}"
    )

st.divider()
st.caption(
    "Educational project only, not financial advice or a lending decision. "
    "The model was trained on anonymized data from one U.S. lender around 2008 "
    "and may not reflect today's borrowers."
)

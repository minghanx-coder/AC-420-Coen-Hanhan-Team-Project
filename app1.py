"""
Financial distress risk estimator (Streamlit app) with SHAP explanations.

Needs model.joblib and requirements.txt (with shap added) in the same GitHub repo.
Run locally with:  streamlit run app.py
"""
import altair as alt
import joblib
import numpy as np
import pandas as pd
import shap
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

# Plain-English names for the explanation
FRIENDLY = {
    "RevolvingUtilizationOfUnsecuredLines": "Credit card utilization",
    "age": "Age",
    "NumberOfTime30-59DaysPastDueNotWorse": "Times 30–59 days late",
    "NumberOfTime60-89DaysPastDueNotWorse": "Times 60–89 days late",
    "NumberOfTimes90DaysLate": "Times 90+ days late",
    "DebtRatio": "Debt-to-income ratio",
    "MonthlyIncome": "Monthly income",
    "NumberOfOpenCreditLinesAndLoans": "Open loans and credit cards",
}

AVERAGE_RATE = 0.067  # share of people in the training data who went into distress


@st.cache_resource
def load_model_and_explainer():
    model = joblib.load("model.joblib")
    explainer = shap.TreeExplainer(model)
    return model, explainer


def format_value(feature, value):
    """Show each input the way a person would recognize it."""
    if feature == "RevolvingUtilizationOfUnsecuredLines":
        return f"{value:.0%}"
    if feature == "DebtRatio":
        return f"{value:.2f}"
    if feature == "MonthlyIncome":
        return f"${value:,.0f}"
    return f"{value:.0f}"


def positive_class_shap(explainer, row):
    """Return (base value, per-feature contributions) toward the 'distress' class."""
    sv = explainer.shap_values(row)
    if isinstance(sv, list):          # older shap: one array per class
        contributions = np.asarray(sv[1])[0]
    else:
        sv = np.asarray(sv)
        contributions = sv[0, :, 1] if sv.ndim == 3 else sv[0]
    base = np.atleast_1d(explainer.expected_value)
    base = float(base[1] if len(base) > 1 else base[0])
    return base, contributions


model, explainer = load_model_and_explainer()

st.title("Financial distress risk estimator")
st.write(
    "Estimates the chance of **falling 90+ days behind on any loan or credit card "
    "payment within the next 2 years**, using a random forest trained on Kaggle's "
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

    # ---- The score ----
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

    # ---- The explanation ----
    base, contributions = positive_class_shap(explainer, row)

    explain = pd.DataFrame({
        "feature": FEATURES,
        "factor": [FRIENDLY[f] for f in FEATURES],
        "your_value": [format_value(f, row.iloc[0][f]) for f in FEATURES],
        "points": contributions * 100,  # percentage points
    })
    explain["label"] = explain["factor"] + " (" + explain["your_value"] + ")"
    explain["direction"] = np.where(explain["points"] > 0, "Raised your risk", "Lowered your risk")
    explain = explain.reindex(explain["points"].abs().sort_values(ascending=False).index)

    st.subheader("Why you got this score")
    st.write(
        f"Everyone starts at the average risk of **{base:.1%}**. "
        "Each of your answers then pushes your risk up or down:"
    )

    chart = (
        alt.Chart(explain)
        .mark_bar()
        .encode(
            x=alt.X("points:Q", title="Change in risk (percentage points)"),
            y=alt.Y("label:N", sort=None, title=None),
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(
                    domain=["Raised your risk", "Lowered your risk"],
                    range=["#d64545", "#2e9e5b"],
                ),
                legend=alt.Legend(title=None, orient="bottom"),
            ),
            tooltip=[
                alt.Tooltip("factor:N", title="Factor"),
                alt.Tooltip("your_value:N", title="Your value"),
                alt.Tooltip("points:Q", title="Points", format="+.2f"),
            ],
        )
        .properties(height=320)
    )
    st.altair_chart(chart, use_container_width=True)

    # Plain-English summary of the biggest factors
    raisers = explain[explain["points"] > 0.1].head(3)
    lowerers = explain[explain["points"] < -0.1].head(3)

    if not raisers.empty:
        st.markdown("**Biggest factors raising your risk:**")
        for _, r in raisers.iterrows():
            st.markdown(f"- {r['factor']} ({r['your_value']}): **+{r['points']:.1f} points**")
    if not lowerers.empty:
        st.markdown("**Biggest factors lowering your risk:**")
        for _, r in lowerers.iterrows():
            st.markdown(f"- {r['factor']} ({r['your_value']}): **{r['points']:.1f} points**")

    st.caption(
        f"Average risk {base:.1%} + all the pushes above = your score of {prob:.1%}. "
        "Explanations are computed with SHAP values."
    )

st.divider()
st.caption(
    "Educational project only, not financial advice or a lending decision. "
    "The model was trained on anonymized data from one U.S. lender around 2008 "
    "and may not reflect today's borrowers."
)

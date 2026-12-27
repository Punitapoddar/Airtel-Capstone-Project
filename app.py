
from pathlib import Path
import pandas as pd
import streamlit as st


import json
from pathlib import Path

import pandas as pd
import streamlit as st

from mock_llm import FALLBACK, REFUSAL
from rag import load_data as load_rag_data, make_article_chunks, make_window_chunks, retrieve_answer
from guards import guard, RateLimiter

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Airtel Customer Churn Dashboard",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"


# --------------------------------------------------
# LOAD PROJECT DATA
# --------------------------------------------------

@st.cache_data
def load_data():

    features = pd.read_csv(OUTPUT_DIR / "subscriber_features.csv")
    scores = pd.read_csv(OUTPUT_DIR / "churn_scores.csv")
    models = pd.read_csv(OUTPUT_DIR / "model_comparison.csv")
    thresholds = pd.read_csv(OUTPUT_DIR / "threshold_table.csv")
    descriptives = pd.read_csv(OUTPUT_DIR / "descriptives.csv")

    customers = features.merge(
        scores,
        on="subscriber_id",
        how="left"
    )

    return customers, models, thresholds, descriptives


try:
    customers, models, thresholds, descriptives = load_data()

except Exception as e:
    st.error(f"Unable to load project data: {e}")
    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("📊 Airtel Analytics")

st.sidebar.caption("Customer Churn Prediction System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Customer Analytics",
        "Churn Risk Analysis",
        "Model Performance",
        "Customer Explorer",
        "Care Desk (RAG)"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "A data analytics and machine learning "
    "capstone project."
)

# --------------------------------------------------
# RAG DATA CACHE
# --------------------------------------------------

@st.cache_resource
def load_rag_store(strategy):
    articles, questions = load_rag_data()

    if strategy == "article":
        chunks = make_article_chunks(articles)
    else:
        chunks = make_window_chunks(articles)

    return chunks
# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def format_number(value):
    return f"{value:,.0f}"


def show_metric(label, value, help_text=None):
    st.metric(label, value, help=help_text)


# --------------------------------------------------
# PAGE 1: OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.title("📊 Airtel Customer Churn Dashboard")

    st.markdown(
        "### Understand customers. Identify churn risk. "
        "Improve customer retention."
    )

    st.divider()

    total_customers = len(customers)

    actual_churn = customers["churned"].fillna(0).astype(int)

    churned_customers = int(actual_churn.sum())

    active_customers = total_customers - churned_customers

    churn_rate = (
        churned_customers / total_customers * 100
        if total_customers else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        show_metric("Total Customers", format_number(total_customers))

    with col2:
        show_metric("Churned Customers", format_number(churned_customers))

    with col3:
        show_metric("Active Customers", format_number(active_customers))

    with col4:
        show_metric("Actual Churn Rate", f"{churn_rate:.2f}%")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Customer Churn Distribution")

        churn_data = pd.DataFrame({
            "Status": ["Active", "Churned"],
            "Customers": [active_customers, churned_customers]
        })

        st.bar_chart(
            churn_data.set_index("Status")
        )

    with right:
        st.subheader("Predicted Customer Risk")

        risk_data = (
            customers["risk_band"]
            .fillna("Unavailable")
            .value_counts()
        )

        st.bar_chart(risk_data)

    st.divider()

    st.subheader("Project Summary")

    st.write(
        """
        This project analyzes Airtel customer data to understand
        customer behavior and predict potential customer churn.

        The dashboard combines:
        - Data cleaning and database analysis.
        - Statistical analysis.
        - Machine learning model evaluation.
        - Customer churn risk analysis.
        """
    )


# --------------------------------------------------
# PAGE 2: CUSTOMER ANALYTICS
# --------------------------------------------------

elif page == "Customer Analytics":

    st.title("👥 Customer Analytics")

    st.write("Explore customer characteristics and service usage.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Customers by Contract")

        contract_data = customers["contract"].value_counts()

        st.bar_chart(contract_data)

    with col2:
        st.subheader("Customers by Service Type")

        line_data = customers["line"].value_counts()

        st.bar_chart(line_data)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Average Monthly Charges")

        charges = customers.groupby("contract")[
            "monthly_charges_inr"
        ].mean()

        st.bar_chart(charges)

    with col2:
        st.subheader("Average Customer Tenure")

        tenure = customers.groupby("contract")[
            "tenure_months"
        ].mean()

        st.bar_chart(tenure)

    st.divider()

    st.subheader("Actual Churn by Contract")

    churn_by_contract = (
        customers.groupby("contract")["churned"]
        .mean()
        .mul(100)
    )

    st.bar_chart(churn_by_contract)

    st.caption("Values represent actual churn percentages by contract.")


# --------------------------------------------------
# PAGE 3: CHURN RISK ANALYSIS
# --------------------------------------------------

elif page == "Churn Risk Analysis":

    st.title("⚠️ Churn Risk Analysis")

    st.write(
        "Explore customers according to their machine learning "
        "predicted risk categories."
    )

    risk_counts = (
        customers["risk_band"]
        .fillna("Unavailable")
        .value_counts()
    )

    col1, col2, col3 = st.columns(3)

    for col, band in zip(
        [col1, col2, col3],
        ["High", "Medium", "Low"]
    ):
        with col:
            count = int(risk_counts.get(band, 0))
            show_metric(f"{band} Risk Customers", format_number(count))

    st.divider()

    st.subheader("Risk Category Distribution")

    st.bar_chart(risk_counts)

    st.divider()

    st.subheader("High-Risk Customer Details")

    high_risk = customers[
        customers["risk_band"] == "High"
    ].copy()

    display_columns = [
        "subscriber_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "churn_probability",
        "risk_band"
    ]

    available_columns = [
        col for col in display_columns
        if col in high_risk.columns
    ]

    st.dataframe(
        high_risk[available_columns].sort_values(
            "churn_probability",
            ascending=False
        ),
        use_container_width=True
    )

    st.caption(
        "Risk scores are model predictions, not confirmed churn."
    )


# --------------------------------------------------
# PAGE 4: MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.title("🤖 Machine Learning Model Performance")

    st.write(
        "Compare machine learning models using cross-validation metrics."
    )

    st.subheader("Model Comparison")

    st.dataframe(
        models.sort_values(
            "cv_auc_mean",
            ascending=False
        ),
        use_container_width=True
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Model AUC Comparison")

        auc_data = models.set_index("model")[["cv_auc_mean"]]

        st.bar_chart(auc_data)

    with col2:
        st.subheader("Model F1 Score Comparison")

        f1_data = models.set_index("model")[["cv_f1_mean"]]

        st.bar_chart(f1_data)

    st.divider()

    st.subheader("Threshold Analysis")

    st.dataframe(
        thresholds,
        use_container_width=True
    )

    if not thresholds.empty:
        best_row = thresholds.loc[
            thresholds["net_value_inr"].idxmax()
        ]

        st.metric(
            "Best Threshold by Net Value",
            f"{best_row['threshold']:.2f}"
        )

        st.metric(
            "Maximum Net Value",
            f"₹{best_row['net_value_inr']:,.2f}"
        )

    st.caption(
        "AUC measures ranking ability. F1 balances precision and recall. "
        "The selected threshold depends on the project's retention economics."
    )


# --------------------------------------------------
# PAGE 5: CUSTOMER EXPLORER
# --------------------------------------------------

elif page == "Customer Explorer":

    st.title("🔍 Customer Explorer")

    st.write("Search and inspect individual customer records.")

    search_id = st.text_input(
        "Enter Subscriber ID",
        placeholder="Example: S0001"
    )

    if search_id:

        result = customers[
            customers["subscriber_id"].astype(str).str.upper()
            == search_id.strip().upper()
        ]

        if result.empty:

            st.warning("No customer found with this Subscriber ID.")

        else:

            customer = result.iloc[0]

            st.success("Customer found!")

            col1, col2, col3 = st.columns(3)

            with col1:
                show_metric(
                    "Churn Probability",
                    f"{customer['churn_probability'] * 100:.2f}%"
                    if pd.notna(customer["churn_probability"])
                    else "Unavailable"
                )

            with col2:
                show_metric(
                    "Risk Category",
                    str(customer["risk_band"])
                )

            with col3:
                show_metric(
                    "Actual Churn",
                    "Yes" if customer["churned"] == 1 else "No"
                )

            st.divider()

            st.subheader("Customer Information")

            st.dataframe(
                result.T.rename(columns={customer.name: "Value"}),
                use_container_width=True
            )

    else:
        st.info("Enter a Subscriber ID to view customer information.")

# --------------------------------------------------
# PAGE 6: CARE DESK (RAG)
# --------------------------------------------------

elif page == "Care Desk (RAG)":

    st.title("Airtel Care Desk")
    st.write("Ask questions about Airtel plans, billing and support.")

    if "history" not in st.session_state:
        st.session_state.history = []

    question = st.text_input(
        "Ask the care desk",
        key="question"
    )

    if st.button("Ask", key="ask"):

        decision = guard(question)

        if decision != "allow":
            outcome = f"Blocked: {decision}"
            st.warning(outcome)

        else:
            with open(OUTPUT_DIR / "rag_choice.json", "r", encoding="utf-8") as f:
                choice = json.load(f)

            chunks = load_rag_store(choice["strategy"])

            answer, _ = retrieve_answer(
                question,
                chunks,
                int(choice["k"]),
                float(choice["threshold"])
            )

            outcome = answer

            if answer in (FALLBACK, REFUSAL):
                st.error(answer)
            else:
                st.success(answer)

        st.session_state.history.append({
            "question": question,
            "outcome": outcome
        })

    st.sidebar.markdown("### Care Desk History")

    for item in st.session_state.history:
        st.sidebar.markdown(f"**Q:** {item['question']}")
        st.sidebar.markdown(f"**Result:** {item['outcome']}")

    st.sidebar.divider()
# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Airtel Customer Churn Prediction | "
    "BCA Data Science Capstone Project | Part E"
)

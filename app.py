import streamlit as st
import pandas as pd
import joblib

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Marketing Campaign Prediction",
    layout="wide"
)

# =========================
# LOAD MODELS
# =========================
reg_model = joblib.load("revenue_model.pkl")
cls_model = joblib.load("classification_model.pkl")

reg_features = joblib.load("regression_features.pkl")
cls_features = joblib.load("classification_features.pkl")

# =========================
# TITLE
# =========================
st.title("Marketing Campaign Performance Prediction")

# =========================
# SIDEBAR
# =========================
prediction_type = st.sidebar.radio(
    "Select Prediction Type",
    ["Regression", "Classification"]
)

# =========================
# MAIN LAYOUT
# =========================
left_col, right_col = st.columns([1, 1])

# =========================
# INPUTS
# =========================
with left_col:

    st.subheader("Campaign Inputs")

    duration = st.number_input(
        "Duration",
        min_value=1,
        value=10
    )

    impressions = st.number_input(
        "Impressions",
        min_value=0,
        value=50000
    )

    clicks = st.number_input(
        "Clicks",
        min_value=0,
        value=2000
    )

    leads = st.number_input(
        "Leads",
        min_value=0,
        value=1000
    )

    conversions = st.number_input(
        "Conversions",
        min_value=0,
        value=500
    )

    acquisition_cost = st.number_input(
        "Acquisition Cost",
        min_value=0.0,
        value=5000.0
    )

    engagement_score = st.number_input(
        "Engagement Score",
        min_value=0.0,
        value=5.0
    )

    day = st.number_input(
        "Day",
        min_value=1,
        max_value=31,
        value=15
    )

    month = st.number_input(
        "Month",
        min_value=1,
        max_value=12,
        value=6
    )

    year = st.number_input(
        "Year",
        min_value=2020,
        max_value=2035,
        value=2025
    )

    campaign_type = st.selectbox(
        "Campaign Type",
        [
            "Awareness",
            "Conversion",
            "Retention",
            "Promotion"
        ]
    )

    target_audience = st.selectbox(
        "Target Audience",
        [
            "Men",
            "Women",
            "All",
            "Teens"
        ]
    )

    language = st.selectbox(
        "Language",
        [
            "English",
            "Hindi",
            "Tamil"
        ]
    )

    customer_segment = st.selectbox(
        "Customer Segment",
        [
            "Premium Shoppers",
            "Working Women",
            "Youth",
            "Tier 2 City Customers"
        ]
    )

    brand = st.selectbox(
        "Brand",
        [
            "Nykaa",
            "Purplle",
            "Tira"
        ]
    )

    channels = st.multiselect(
        "Channel Used",
        [
            "Email",
            "Google",
            "Instagram",
            "YouTube",
            "Facebook"
        ],
        default=["Google"]
    )

# =========================
# CREATE INPUT DATAFRAME
# =========================
input_data = {
    "Duration": duration,
    "Impressions": impressions,
    "Clicks": clicks,
    "Leads": leads,
    "Conversions": conversions,
    "Acquisition_Cost": acquisition_cost,
    "Engagement_Score": engagement_score,
    "Day": day,
    "Month": month,
    "Year": year
}

# =========================
# CHANNEL ENCODING
# =========================
all_channels = [
    "Email",
    "Google",
    "Instagram",
    "YouTube",
    "Facebook",
    "Unknown"
]

for ch in all_channels:
    input_data[ch] = 1 if ch in channels else 0

# =========================
# ONE HOT ENCODING
# =========================
all_dummy_columns = [
    ("Campaign_Type", campaign_type),
    ("Target_Audience", target_audience),
    ("Language", language),
    ("Customer_Segment", customer_segment),
    ("Brand", brand)
]

for prefix, value in all_dummy_columns:
    col_name = f"{prefix}_{value}"
    input_data[col_name] = 1

# =========================
# CREATE DATAFRAME
# =========================
input_df = pd.DataFrame([input_data])

# =========================
# REGRESSION
# =========================
if prediction_type == "Regression":

    final_df = pd.DataFrame(columns=reg_features)

    for col in reg_features:
        if col in input_df.columns:
            final_df.loc[0, col] = input_df.loc[0, col]
        else:
            final_df.loc[0, col] = 0

    final_df = final_df.fillna(0)

    revenue_prediction = reg_model.predict(final_df)[0]

    profit = revenue_prediction - acquisition_cost

    with right_col:

        st.subheader("Revenue Prediction")

        st.metric(
            "Predicted Revenue",
            f"₹ {revenue_prediction:,.2f}"
        )

        st.metric(
            "Acquisition Cost",
            f"₹ {acquisition_cost:,.2f}"
        )

# =========================
# CLASSIFICATION
# =========================
if prediction_type == "Classification":

    final_df = pd.DataFrame(columns=cls_features)

    for col in cls_features:
        if col in input_df.columns:
            final_df.loc[0, col] = input_df.loc[0, col]
        else:
            final_df.loc[0, col] = 0

    final_df = final_df.fillna(0)

    prediction = cls_model.predict(final_df)[0]

    with right_col:

        st.subheader("Classification Result")

        if prediction == 1:
            st.success("PROFIT")
        else:
            st.error("LOSS")
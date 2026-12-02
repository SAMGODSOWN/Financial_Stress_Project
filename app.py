
"""
Financial Liquidity Stress Prediction Application
==================================================

A professional Streamlit application for:

1. Uploading customer datasets.
2. Validating uploaded customer records.
3. Generating financial stress predictions.
4. Exploring prediction results.
5. Downloading customer-level predictions.

The application uses the previously trained and validated
HistGradientBoosting machine learning pipeline.

No model retraining takes place during deployment.
"""


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path
from io import BytesIO
import hashlib

import pandas as pd
import plotly.express as px
import streamlit as st

from src.prediction import load_model, predict_customers


# ============================================================
# 2. APPLICATION CONFIGURATION
# ============================================================

PROJECT_PATH = Path(__file__).resolve().parent

MODEL_PATH = (
    PROJECT_PATH
    / "outputs"
    / "models"
    / "final_hist_gradient_boosting_model.joblib"
)

# Selected decision threshold from model validation.
FINAL_THRESHOLD = 0.45

# Maximum number of records permitted per upload.
MAX_UPLOAD_ROWS = 100_000


# Streamlit page configuration must be called before
# other Streamlit commands.
st.set_page_config(
    page_title="Financial Stress Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 3. CUSTOM DASHBOARD STYLING
# ============================================================

st.markdown(
    """
    <style>

    /* Main application background */
    .stApp {
        background-color: #F7F9FC;
    }

    /* Main content spacing */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    /* Dashboard title */
    .main-title {
        font-size: 2.2rem;
        font-weight: 750;
        color: #14213D;
        margin-bottom: 0.2rem;
    }

    /* Dashboard subtitle */
    .subtitle {
        color: #64748B;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }

    /* Section headings */
    .section-heading {
        color: #14213D;
        font-weight: 700;
        font-size: 1.3rem;
        margin-bottom: 0.8rem;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background-color: white;
        padding: 16px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #14213D;
    }

    section[data-testid="stSidebar"] * {
        color: white;
    }

    /* Footer */
    .footer {
        color: #64748B;
        text-align: center;
        font-size: 0.85rem;
        padding-top: 2rem;
        line-height: 1.8;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 4. LOAD THE SAVED MODEL
# ============================================================

@st.cache_resource
def get_model(model_path):
    """
    Load and cache the final trained model pipeline.

    The model is loaded once and reused across Streamlit
    reruns. Its preprocessing pipeline remains unchanged.
    """

    return load_model(model_path)


# ============================================================
# 5. INITIALIZE SESSION STATE
# ============================================================

# Session state preserves prediction results across
# Streamlit reruns.

if "predictions" not in st.session_state:
    st.session_state["predictions"] = None

if "prediction_complete" not in st.session_state:
    st.session_state["prediction_complete"] = False

if "uploaded_file_hash" not in st.session_state:
    st.session_state["uploaded_file_hash"] = None

if "source_filename" not in st.session_state:
    st.session_state["source_filename"] = None


# ============================================================
# 6. SIDEBAR
# ============================================================

with st.sidebar:

    st.title("📊 Financial Stress")

    st.caption("Intelligence & Prediction Platform")

    st.divider()

    st.subheader("Application Overview")

    st.write(
        "An end-to-end machine learning platform "
        "designed to identify customers who may "
        "experience financial liquidity stress "
        "within the next 30 days."
    )

    st.divider()

    st.subheader("Model Information")

    st.write("**Algorithm**")
    st.write("HistGradientBoostingClassifier")

    st.write("**Decision Threshold**")
    st.write(f"{FINAL_THRESHOLD:.2f}")

    st.write("**Training Observations**")
    st.write("40,000")

    st.write("**Model Input Features**")
    st.write("232 engineered predictors")

    st.divider()

    st.subheader("How It Works")

    st.write("1. Upload customer data.")

    st.write("2. Validate the dataset.")

    st.write("3. Generate predictions.")

    st.write("4. Explore customer risk.")

    st.write("5. Download prediction results.")

    st.divider()

    st.caption("Financial Liquidity Stress Prediction")
    st.caption("Machine Learning Deployment")


# ============================================================
# 7. MAIN DASHBOARD HEADER
# ============================================================

st.markdown(
    """
    <div class="main-title">
        Financial Liquidity Stress Intelligence
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
        An intelligent machine learning platform for
        identifying customers at risk of financial
        liquidity stress within the next 30 days.
    </div>
    """,
    unsafe_allow_html=True
)

st.info(
    "Upload a customer dataset to validate records, "
    "generate financial stress predictions, explore "
    "customer risk and download the resulting assessment."
)


# ============================================================
# 8. VERIFY MODEL AVAILABILITY
# ============================================================

if not MODEL_PATH.exists():

    st.error(
        "The trained model artifact could not be found. "
        "Please verify the file in outputs/models."
    )

    st.stop()


try:

    model = get_model(str(MODEL_PATH))

except Exception as error:

    st.error(
        "The trained machine learning model could not be loaded."
    )

    with st.expander("Technical error details"):
        st.code(str(error))

    st.stop()


# ============================================================
# 9. CUSTOMER DATA UPLOAD
# ============================================================

st.markdown(
    '<div class="section-heading">Customer Data Upload</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose a customer CSV file",
    type=["csv"],
    help=(
        "Upload the original raw customer dataset "
        "containing the required predictor columns."
    )
)


# ------------------------------------------------------------
# Display instructions when no file has been uploaded.
# ------------------------------------------------------------

if uploaded_file is None:

    st.markdown("### Getting Started")

    st.write(
        "Upload a customer dataset to begin "
        "the financial stress prediction process."
    )

    st.markdown("#### Input Data Requirements")

    st.write(
        "- The original raw customer schema is required."
    )

    st.write(
        "- The dataset must contain the 183 expected "
        "raw columns, including the customer ID."
    )

    st.write(
        "- The target variable is not required."
    )

    st.write(
        "- Missing or unexpected columns will be "
        "rejected during schema validation."
    )

    st.warning(
        "Upload the original raw customer dataset. "
        "Do not upload previously engineered or "
        "preprocessed data."
    )

    st.stop()


# ============================================================
# 10. READ AND VALIDATE THE UPLOADED CSV FILE
# ============================================================

try:

    # Read the uploaded file as bytes.
    uploaded_bytes = uploaded_file.getvalue()

    # Reject a completely empty file.
    if not uploaded_bytes.strip():

        st.error(
            "The uploaded file is empty. "
            "Please upload a CSV containing customer records."
        )

        st.stop()

    # Generate a unique file fingerprint.
    # This distinguishes new uploads from previous uploads.
    current_file_hash = hashlib.sha256(
        uploaded_bytes
    ).hexdigest()

    # Read the CSV data.
    uploaded_data = pd.read_csv(
        BytesIO(uploaded_bytes)
    )

    # Reject files containing headers but no customer records.
    if uploaded_data.empty:

        st.error(
            "No customer records were found in the uploaded CSV. "
            "Please upload a dataset containing at least one row."
        )

        st.stop()

    # Enforce the maximum permitted number of rows.
    if len(uploaded_data) > MAX_UPLOAD_ROWS:

        st.error(
            f"The uploaded dataset exceeds the "
            f"application limit of {MAX_UPLOAD_ROWS:,} rows."
        )

        st.stop()


except pd.errors.EmptyDataError:

    st.error(
        "The uploaded CSV contains no readable columns or records. "
        "Please upload a properly formatted customer dataset."
    )

    st.stop()


except pd.errors.ParserError:

    st.error(
        "The CSV file could not be parsed. "
        "Please check its formatting and try again."
    )

    st.stop()


except UnicodeDecodeError:

    st.error(
        "The uploaded file could not be decoded as a standard CSV. "
        "Please save it using UTF-8 encoding and upload again."
    )

    st.stop()


except Exception as error:

    st.error(
        "Unable to read the uploaded customer dataset."
    )

    with st.expander("Technical error details"):
        st.code(str(error))

    st.stop()


# ============================================================
# 11. CLEAR OLD RESULTS WHEN A NEW FILE IS UPLOADED
# ============================================================

# Previous predictions must never be displayed against
# a different uploaded customer dataset.

if (
    st.session_state["uploaded_file_hash"]
    != current_file_hash
):

    st.session_state["predictions"] = None

    st.session_state["prediction_complete"] = False

    st.session_state["uploaded_file_hash"] = current_file_hash

    st.session_state["source_filename"] = uploaded_file.name


# ============================================================
# 12. UPLOADED DATASET OVERVIEW
# ============================================================

st.success("Customer CSV uploaded successfully.")

st.markdown("### Uploaded Dataset Overview")

overview1, overview2, overview3 = st.columns(3)


with overview1:

    st.metric(
        "Customer Records",
        f"{len(uploaded_data):,}"
    )


with overview2:

    st.metric(
        "Uploaded Columns",
        f"{uploaded_data.shape[1]:,}"
    )


with overview3:

    st.metric(
        "Missing Values",
        f"{int(uploaded_data.isna().sum().sum()):,}"
    )


# Preview the uploaded dataset.
with st.expander("Preview Uploaded Customer Data"):

    st.dataframe(
        uploaded_data.head(10),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 13. GENERATE FINANCIAL STRESS PREDICTIONS
# ============================================================

st.divider()

st.markdown(
    '<div class="section-heading">'
    'Financial Stress Prediction'
    '</div>',
    unsafe_allow_html=True
)

st.write(
    "The prediction engine validates the uploaded data, "
    "applies the established feature engineering process "
    "and generates customer-level predictions using "
    "the saved machine learning pipeline."
)


if st.button(
    "Generate Financial Stress Predictions",
    type="primary",
    use_container_width=True
):

    # Clear previous prediction results before processing.
    st.session_state["predictions"] = None

    st.session_state["prediction_complete"] = False

    with st.spinner(
        "Validating customer records and generating predictions..."
    ):

        try:

            # Generate predictions using the saved model.
            predictions = predict_customers(
                data=uploaded_data,
                model=model,
                threshold=FINAL_THRESHOLD
            )

            # Store successful results in session state.
            st.session_state["predictions"] = predictions

            st.session_state["prediction_complete"] = True

            st.session_state["source_filename"] = uploaded_file.name

        except ValueError as error:

            # Expected validation errors include:
            # - Missing required columns.
            # - Unexpected columns.
            # - Invalid input data.
            # - Invalid customer records.

            st.session_state["predictions"] = None

            st.session_state["prediction_complete"] = False

            st.error(
                "Customer dataset validation failed."
            )

            st.warning(str(error))

            st.info(
                "Please correct the uploaded dataset and try again. "
                "The original customer data schema must be preserved."
            )

        except Exception as error:

            # Handle unexpected prediction errors without
            # displaying a long traceback to the user.

            st.session_state["predictions"] = None

            st.session_state["prediction_complete"] = False

            st.error(
                "An unexpected error occurred while generating "
                "financial stress predictions."
            )

            with st.expander("Technical error details"):

                st.code(str(error))

            st.info(
                "Please check the uploaded dataset and try again. "
                "If the problem continues, inspect the technical error."
            )


# ============================================================
# 14. DISPLAY PREDICTION RESULTS
# ============================================================

if (
    st.session_state["prediction_complete"]
    and st.session_state["predictions"] is not None
    and st.session_state["uploaded_file_hash"] == current_file_hash
):

    predictions = st.session_state["predictions"]

    # --------------------------------------------------------
    # 14.1 VERIFY PREDICTION OUTPUT
    # --------------------------------------------------------

    required_output_columns = {
        "ID",
        "stress_probability",
        "predicted_stress"
    }

    missing_output_columns = (
        required_output_columns - set(predictions.columns)
    )

    if missing_output_columns:

        st.error(
            "The prediction engine returned an unexpected result "
            "format. Missing output columns: "
            + ", ".join(sorted(missing_output_columns))
        )

        st.stop()

    if predictions.empty:

        st.warning(
            "The prediction engine returned no customer predictions."
        )

        st.stop()

    if predictions["stress_probability"].isna().any():

        st.error(
            "The prediction output contains missing stress probabilities."
        )

        st.stop()

    if not predictions["stress_probability"].between(0, 1).all():

        st.error(
            "The prediction output contains probabilities "
            "outside the valid 0–1 range."
        )

        st.stop()


    # --------------------------------------------------------
    # 14.2 CALCULATE SUMMARY STATISTICS
    # --------------------------------------------------------

    total_customers = len(predictions)

    stress_customers = int(
        predictions["predicted_stress"].sum()
    )

    no_stress_customers = (
        total_customers - stress_customers
    )

    stress_percentage = (
        stress_customers / total_customers * 100
    )

    average_probability = (
        predictions["stress_probability"].mean() * 100
    )


    st.success(
        "Financial stress predictions generated successfully."
    )

    st.caption(
        f"Source dataset: {st.session_state['source_filename']}"
    )


    # --------------------------------------------------------
    # 14.3 PREDICTION SUMMARY
    # --------------------------------------------------------

    st.divider()

    st.markdown(
        '<div class="section-heading">'
        'Prediction Summary'
        '</div>',
        unsafe_allow_html=True
    )

    metric1, metric2, metric3, metric4 = st.columns(4)


    with metric1:

        st.metric(
            "Total Customers",
            f"{total_customers:,}"
        )


    with metric2:

        st.metric(
            "Predicted Stress",
            f"{stress_customers:,}"
        )

        st.caption(
            f"{stress_percentage:.2f}% of customers"
        )


    with metric3:

        st.metric(
            "Predicted No Stress",
            f"{no_stress_customers:,}"
        )


    with metric4:

        st.metric(
            "Average Stress Probability",
            f"{average_probability:.2f}%"
        )


    # --------------------------------------------------------
    # 14.4 PREDICTION DISTRIBUTION
    # --------------------------------------------------------

    st.divider()

    st.markdown(
        '<div class="section-heading">'
        'Prediction Analysis'
        '</div>',
        unsafe_allow_html=True
    )

    chart1, chart2 = st.columns(2)


    # Customer classification distribution.
    with chart1:

        distribution = pd.DataFrame({

            "Prediction": [
                "No Stress",
                "Financial Stress"
            ],

            "Customers": [
                no_stress_customers,
                stress_customers
            ]

        })

        fig_distribution = px.pie(
            distribution,
            names="Prediction",
            values="Customers",
            hole=0.55,
            title="Customer Risk Distribution",
            color="Prediction",
            color_discrete_map={
                "No Stress": "#16A34A",
                "Financial Stress": "#DC2626"
            }
        )

        fig_distribution.update_traces(
            textposition="inside",
            textinfo="percent+label"
        )

        fig_distribution.update_layout(
            legend_title_text="Classification"
        )

        st.plotly_chart(
            fig_distribution,
            use_container_width=True
        )


    # Stress probability distribution.
    with chart2:

        fig_probability = px.histogram(
            predictions,
            x="stress_probability",
            nbins=30,
            title="Distribution of Stress Probabilities",
            labels={
                "stress_probability": "Stress Probability",
                "count": "Number of Customers"
            }
        )

        # Display the selected classification threshold.
        fig_probability.add_vline(
            x=FINAL_THRESHOLD,
            line_dash="dash",
            line_color="red",
            annotation_text="Decision threshold (0.45)"
        )

        fig_probability.update_layout(
            bargap=0.08,
            xaxis_title="Predicted Stress Probability",
            yaxis_title="Number of Customers"
        )

        st.plotly_chart(
            fig_probability,
            use_container_width=True
        )


    # --------------------------------------------------------
    # 14.5 CUSTOMER-LEVEL RISK ASSESSMENT
    # --------------------------------------------------------

    st.divider()

    st.markdown(
        '<div class="section-heading">'
        'Customer-Level Risk Assessment'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Explore individual customer predictions and "
        "their estimated financial stress probabilities."
    )


    filter_option = st.selectbox(
        "Filter customers by prediction",
        [
            "All Customers",
            "Predicted Financial Stress",
            "Predicted No Stress"
        ]
    )


    if filter_option == "Predicted Financial Stress":

        filtered_predictions = predictions[
            predictions["predicted_stress"] == 1
        ]

    elif filter_option == "Predicted No Stress":

        filtered_predictions = predictions[
            predictions["predicted_stress"] == 0
        ]

    else:

        filtered_predictions = predictions


    # Create a separate display copy.
    # This prevents percentage formatting from changing
    # the original probability values used for export.

    display_data = filtered_predictions.copy()

    display_data["stress_probability"] = (
        display_data["stress_probability"] * 100
    ).round(2)

    display_data["predicted_stress"] = (
        display_data["predicted_stress"]
        .map({
            0: "No Stress",
            1: "Financial Stress"
        })
    )

    display_data = display_data.rename(
        columns={
            "ID": "Customer ID",
            "stress_probability": "Stress Probability (%)",
            "predicted_stress": "Prediction"
        }
    )


    st.dataframe(
        display_data,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        f"Showing {len(filtered_predictions):,} customer records."
    )


    # --------------------------------------------------------
    # 14.6 DOWNLOAD PREDICTION RESULTS
    # --------------------------------------------------------

    st.divider()

    st.markdown(
        '<div class="section-heading">'
        'Export Prediction Results'
        '</div>',
        unsafe_allow_html=True
    )


    # Preserve probabilities on the original 0–1 scale.
    csv_output = predictions.to_csv(
        index=False
    ).encode("utf-8")


    st.download_button(
        label="Download Customer Predictions (CSV)",
        data=csv_output,
        file_name="financial_stress_predictions.csv",
        mime="text/csv",
        type="primary",
        use_container_width=True
    )

    st.caption(
        "The exported file contains customer ID, "
        "stress probability and predicted classification. "
        "Probabilities are retained on their original 0–1 scale."
    )


# ============================================================
# 15. APPLICATION FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">

        <strong>
            Financial Liquidity Stress Prediction Platform
        </strong>

        <br>

        Powered by Machine Learning

        <br>

        Model: HistGradientBoostingClassifier
        | Decision Threshold: 0.45

    </div>
    """,
    unsafe_allow_html=True
)

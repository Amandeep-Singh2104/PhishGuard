
import streamlit as st
import pandas as pd
import joblib

from scipy.io import arff

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="PhishGuard | Cybersecurity",
    page_icon="🛡️",
    layout="wide"
)

# --------------------------------
# CUSTOM CSS
# --------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
    color: #e2e8f0;
}

section[data-testid="stSidebar"] {
    background-color: #111c30;
}

.block-container {
    padding-top: 2rem;
}

.metric-card {
    background: #162238;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #263650;
}

.main-title {
    color: #60a5fa;
    font-size: 34px;
    font-weight: 800;
}

.subtitle {
    color: #94a3b8;
    font-size: 15px;
}

div.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 22px;
}

div.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------
# LOAD MODEL AND DATASET
# --------------------------------

@st.cache_resource
def load_model():
    return joblib.load("models/phishing_model.pkl")



@st.cache_data
def load_dataset():

    data, metadata = arff.loadarff(
        "dataset/Training Dataset.arff"
    )

    df = pd.DataFrame(data)

    # Convert byte values into strings
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].apply(
            lambda x: x.decode("utf-8")
            if isinstance(x, bytes) else x
        )

    # Convert target column into numeric values
    df["Result"] = pd.to_numeric(df["Result"])

    return df



model = load_model()
df = load_dataset()

X = df.drop("Result", axis=1)

# --------------------------------
# SIDEBAR
# --------------------------------

st.sidebar.title("🛡️ PhishGuard")

st.sidebar.markdown("---")

st.sidebar.subheader("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Website Analysis",
        "Dataset Overview",
        "About Project"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Machine Learning Based Cybersecurity Project"
)

st.sidebar.caption("Built with Python & Streamlit")

# --------------------------------
# DASHBOARD
# --------------------------------

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">🛡️ PhishGuard Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Intelligent Website Security Analysis</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    total_records = len(df)

    phishing_records = int((df["Result"] == -1).sum())

    legitimate_records = int((df["Result"] == 1).sum())

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Dataset Records",
        f"{total_records:,}"
    )

    col2.metric(
        "Phishing Examples",
        f"{phishing_records:,}"
    )

    col3.metric(
        "Legitimate Examples",
        f"{legitimate_records:,}"
    )

    st.markdown("---")

    left, right = st.columns(2)

    with left:

        st.subheader("Dataset Distribution")

        distribution = pd.DataFrame({
            "Category": [
                "Phishing",
                "Legitimate"
            ],
            "Records": [
                phishing_records,
                legitimate_records
            ]
        })

        st.bar_chart(
            distribution.set_index("Category")
        )

    with right:

        st.subheader("Project Information")

        st.write("**Algorithm:** Random Forest")

        st.write("**Input Features:** 30")

        st.write("**Dataset Records:** 11,055")

        st.write("**Model Accuracy:** 97.56%")

        st.info(
            "Accuracy is from the original held-out "
            "test split. It is not a live security guarantee."
        )

    st.markdown("---")

    st.subheader("System Capabilities")

    a, b, c = st.columns(3)

    a.info("🔍 Website Feature Analysis")

    b.info("🤖 Machine Learning Prediction")

    c.info("📊 Security Reports")

# --------------------------------
# WEBSITE ANALYSIS
# --------------------------------

elif page == "Website Analysis":

    st.title("🔍 Website Security Analysis")

    st.write(
        "Analyze website feature records using "
        "the trained Random Forest model."
    )

    mode = st.radio(
        "Choose analysis method",
        [
            "Sample Dataset Record",
            "Upload Feature CSV"
        ],
        horizontal=True
    )

    input_data = None

    if mode == "Sample Dataset Record":

        with st.form("sample_analysis"):

            index = st.slider(
                "Select Dataset Record",
                0,
                len(X) - 1,
                0
            )

            submitted = st.form_submit_button(
                "Analyze Website",
                use_container_width=True
            )

        if submitted:

            input_data = X.iloc[[index]]

            st.write("Selected record:", index)

    else:

        uploaded_file = st.file_uploader(
            "Upload CSV containing 30 website features",
            type=["csv"]
        )

        if uploaded_file is not None:

            if st.button("Analyze Uploaded Data"):

                try:

                    uploaded_data = pd.read_csv(uploaded_file)

                    if set(uploaded_data.columns) != set(X.columns):

                        st.error(
                            "CSV must contain exactly the "
                            "30 expected feature columns."
                        )

                    elif uploaded_data.isnull().any().any():

                        st.error(
                            "CSV contains missing values. "
                            "Please clean the data first."
                        )

                    else:

                        input_data = uploaded_data[X.columns]

                        if not all(
                            pd.api.types.is_numeric_dtype(input_data[c])
                            for c in input_data.columns
                        ):
                            st.error("All feature columns must be numeric.")
                            input_data = None

                except Exception as error:

                    st.error(f"Could not read CSV: {error}")

    # --------------------------------
    # DISPLAY PREDICTIONS
    # --------------------------------

    if input_data is not None:

        predictions = model.predict(input_data)

        probabilities = model.predict_proba(input_data)

        phishing_index = list(model.classes_).index(-1)

        legitimate_index = list(model.classes_).index(1)

        results = []

        for i, prediction in enumerate(predictions):

            if prediction == -1:

                label = "Potentially Phishing"

                confidence = probabilities[i][phishing_index]

            else:

                label = "Legitimate"

                confidence = probabilities[i][legitimate_index]

            results.append({
                "Prediction": label,
                "Confidence (%)": round(confidence * 100, 2)
            })

        result_df = pd.DataFrame(results)

        st.markdown("---")

        st.subheader("Analysis Results")

        st.dataframe(
            result_df,
            use_container_width=True
        )

        phishing_count = int((predictions == -1).sum())

        legitimate_count = int((predictions == 1).sum())

        c1, c2, c3 = st.columns(3)

        c1.metric("Records Analyzed", len(predictions))

        c2.metric("Potentially Phishing", phishing_count)

        c3.metric("Legitimate", legitimate_count)

        st.subheader("Prediction Distribution")

        chart_data = pd.DataFrame({
            "Category": ["Phishing", "Legitimate"],
            "Count": [phishing_count, legitimate_count]
        })

        st.bar_chart(
            chart_data.set_index("Category")
        )

        st.warning(
            "Predictions are based on pre-extracted dataset "
            "features. They do not constitute live website "
            "verification or a guarantee of safety."
        )

        st.download_button(
            "⬇️ Download Analysis Report",
            data=result_df.to_csv(index=False),
            file_name="phishing_analysis_report.csv",
            mime="text/csv"
        )

# --------------------------------
# DATASET OVERVIEW
# --------------------------------

elif page == "Dataset Overview":

    st.title("📊 Dataset Overview")

    st.write("Explore the dataset used to train the model.")

    st.write("Dataset Shape:", df.shape)

    st.write("Number of Features:", len(X.columns))

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(20),
        use_container_width=True
    )

    st.subheader("Feature Names")

    st.write(list(X.columns))

    st.subheader("Target Distribution")

    st.write(df["Result"].value_counts())

# --------------------------------
# ABOUT PROJECT
# --------------------------------

elif page == "About Project":

    st.title("ℹ️ About PhishGuard")

    st.write("""
    PhishGuard is a beginner-level cybersecurity
    and machine learning project.

    It uses a Random Forest classifier to analyze
    pre-extracted website security features.

    The system classifies records into:

    - Potentially Phishing (-1)
    - Legitimate (1)

    Technologies used:

    - Python
    - Pandas
    - Scikit-learn
    - Streamlit
    - SciPy
    - Joblib
    """)

    st.info(
        "This educational prototype analyzes feature records "
        "and does not perform live URL scanning."
    )

# --------------------------------
# FOOTER
# --------------------------------

st.markdown("---")

st.caption(
    "PhishGuard | Educational Cybersecurity Project | Python + Machine Learning"
)

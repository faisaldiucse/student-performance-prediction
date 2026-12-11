
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ====================================================
# PAGE CONFIGURATION
# ====================================================

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

# ====================================================
# PROFESSIONAL LIGHT THEME
# ====================================================

st.markdown("""
<style>

/* Main Application */
.stApp {
    background: #F4F7FB;
}

/* Main Content */
[data-testid="stMain"] {
    background: #F4F7FB;
}

/* Header */
.main-title {
    color: #17365D !important;
    font-size: 32px;
    font-weight: 800;
}

.subtitle {
    color: #526579 !important;
    font-size: 16px;
}

/* Headings */
.stApp h1,
.stApp h2,
.stApp h3 {
    color: #17365D;
}

/* Dashboard Metric Cards */
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #DCE5EF;
    border-radius: 12px;
    padding: 18px;
    box-shadow: 0 2px 6px rgba(0,0,0,0.04);
}

[data-testid="stMetricLabel"] {
    color: #526579 !important;
}

[data-testid="stMetricValue"] {
    color: #17365D !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #17365D;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #FFFFFF !important;
}

/* Sidebar Radio */
[data-testid="stSidebar"] [role="radiogroup"] label {
    color: #FFFFFF !important;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
    background-color: #17365D !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px;
    font-weight: 600;
}

.stButton > button p,
.stDownloadButton > button p,
.stFormSubmitButton > button p {
    color: #FFFFFF !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #285787 !important;
}

/* Inputs */
.stTextInput input,
.stNumberInput input,
.stDateInput input {
    background-color: #FFFFFF !important;
    color: #172B4D !important;
    border: 1px solid #CBD5E1 !important;
}

/* Input Labels */
.stTextInput label,
.stNumberInput label,
.stDateInput label,
.stSlider label,
.stSelectbox label {
    color: #253449 !important;
}

/* Selectbox */
.stSelectbox [data-baseweb="select"] {
    background-color: #FFFFFF;
}

/* Slider */
.stSlider [data-baseweb="slider"] {
    color: #17365D;
}

/* Form */
[data-testid="stForm"] {
    background-color: #FFFFFF;
    border: 1px solid #DCE5EF;
    border-radius: 12px;
    padding: 20px;
}

/* Tables */
[data-testid="stDataFrame"] {
    background-color: #FFFFFF;
    border: 1px solid #DCE5EF;
    border-radius: 8px;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Divider */
hr {
    border-color: #DCE5EF;
}

/* Caption */
.stCaption {
    color: #64748B !important;
}

</style>
""", unsafe_allow_html=True)

# ====================================================
# HEADER
# ====================================================

st.markdown(
    '<p class="main-title">🎓 Student Performance Prediction System</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Machine Learning Based Student Result Prediction</p>',
    unsafe_allow_html=True
)

st.divider()

# ====================================================
# SESSION HISTORY
# ====================================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# ====================================================
# LOAD DATASET
# ====================================================

@st.cache_data
def load_data():
    return pd.read_csv("student_performance.csv")

try:
    df = load_data()

except Exception:
    st.error("Dataset not found! Please upload student_performance.csv to GitHub.")
    st.stop()

# ====================================================
# DATA VALIDATION
# ====================================================

features = [
    "study_hours",
    "attendance",
    "assignment_score",
    "previous_score",
    "sleep_hours"
]

required_columns = features + ["result"]

if not all(col in df.columns for col in required_columns):
    st.error("Dataset columns are incorrect. Please check the CSV file.")
    st.stop()

df = df.copy()

X = df[features]
y = df["result"].astype(str).str.strip().str.lower()

if y.nunique() < 2:
    st.error("The dataset must contain at least two result classes.")
    st.stop()

if y.value_counts().min() < 2:
    st.error("Each result class must have at least two records.")
    st.stop()

# ====================================================
# TRAIN TEST SPLIT
# ====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ====================================================
# MACHINE LEARNING MODEL
# ====================================================

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", DecisionTreeClassifier(
        max_depth=4,
        class_weight="balanced",
        random_state=42
    ))
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# ====================================================
# MODEL EVALUATION
# ====================================================

accuracy = accuracy_score(y_test, y_pred)

positive_label = (
    "pass" if "pass" in y.unique()
    else sorted(y.unique())[0]
)

precision = precision_score(
    y_test, y_pred,
    pos_label=positive_label,
    zero_division=0
)

recall = recall_score(
    y_test, y_pred,
    pos_label=positive_label,
    zero_division=0
)

f1 = f1_score(
    y_test, y_pred,
    pos_label=positive_label,
    zero_division=0
)

# ====================================================
# SIDEBAR
# ====================================================

st.sidebar.title("🎓 Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Predict Student",
        "Prediction History",
        "Model Evaluation",
        "Dataset"
    ]
)

st.sidebar.divider()
st.sidebar.info("Student Performance Prediction System")
st.sidebar.caption("Machine Learning Project")

# ====================================================
# DASHBOARD
# ====================================================

if page == "Dashboard":

    st.header("📊 Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Students", len(df))
    col2.metric("Model Accuracy", f"{accuracy * 100:.2f}%")
    col3.metric("Training Records", len(X_train))
    col4.metric("Testing Records", len(X_test))

    st.divider()

    st.subheader("Model Performance")

    a, b, c = st.columns(3)

    a.metric("Precision", f"{precision * 100:.2f}%")
    b.metric("Recall", f"{recall * 100:.2f}%")
    c.metric("F1 Score", f"{f1 * 100:.2f}%")

    st.divider()

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.info(
        "This system predicts student performance using "
        "a Decision Tree Machine Learning algorithm."
    )

# ====================================================
# STUDENT PREDICTION
# ====================================================

elif page == "Predict Student":

    st.header("🔮 Predict Student Result")

    st.write("Enter student information below.")

    with st.form("student_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            study = st.slider(
                "Study Hours Per Day",
                0.0, 12.0, 5.0
            )

            attendance = st.slider(
                "Attendance (%)",
                0, 100, 85
            )

            assignment = st.slider(
                "Assignment Score",
                0, 100, 80
            )

        with col2:

            previous = st.slider(
                "Previous Score",
                0, 100, 75
            )

            sleep = st.slider(
                "Sleep Hours",
                0.0, 12.0, 7.0
            )

        submitted = st.form_submit_button(
            "🚀 Predict Result",
            use_container_width=True
        )

    if submitted:

        student_data = pd.DataFrame([{
            "study_hours": study,
            "attendance": attendance,
            "assignment_score": assignment,
            "previous_score": previous,
            "sleep_hours": sleep
        }])

        prediction = model.predict(student_data)[0]

        probabilities = model.predict_proba(student_data)[0]

        confidence = max(probabilities) * 100

        history_record = {
            "Date & Time": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "Study Hours": study,
            "Attendance": attendance,
            "Assignment Score": assignment,
            "Previous Score": previous,
            "Sleep Hours": sleep,
            "Prediction": prediction.upper(),
            "Confidence": f"{confidence:.2f}%"
        }

        st.session_state.prediction_history.append(history_record)

        st.divider()

        st.subheader("Prediction Result")

        if prediction == "pass":
            st.success("🎉 Student Result: PASS")
        else:
            st.error("Student Result: FAIL")

        col1, col2 = st.columns(2)

        col1.metric(
            "Model Confidence",
            f"{confidence:.2f}%"
        )

        col2.metric(
            "Total Predictions",
            len(st.session_state.prediction_history)
        )

        st.caption(
            "Model confidence is an estimate, not a guarantee "
            "of the student's actual academic result."
        )

# ====================================================
# PREDICTION HISTORY
# ====================================================

elif page == "Prediction History":

    st.header("📋 Prediction History")

    history = st.session_state.prediction_history

    if len(history) > 0:

        history_df = pd.DataFrame(history)

        col1, col2 = st.columns(2)

        col1.metric("Total Predictions", len(history_df))

        pass_count = (
            history_df["Prediction"] == "PASS"
        ).sum()

        col2.metric("Predicted Pass", int(pass_count))

        st.divider()

        st.subheader("All Prediction Records")

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Download History as CSV",
            data=csv_data,
            file_name="student_prediction_history.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.divider()

        if st.button(
            "🗑️ Clear All History",
            use_container_width=True
        ):
            st.session_state.prediction_history = []
            st.rerun()

    else:

        st.info(
            "No prediction history available. "
            "Please predict a student first."
        )

# ====================================================
# MODEL EVALUATION
# ====================================================

elif page == "Model Evaluation":

    st.header("📈 Model Evaluation")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    col2.metric("Precision", f"{precision * 100:.2f}%")
    col3.metric("Recall", f"{recall * 100:.2f}%")
    col4.metric("F1 Score", f"{f1 * 100:.2f}%")

    st.divider()

    st.subheader("Confusion Matrix")

    labels = sorted(y.unique())

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=labels
    )

    fig, ax = plt.subplots()

    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.imshow(cm, cmap="Blues")

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))

    ax.set_xticklabels(labels, color="#17365D")
    ax.set_yticklabels(labels, color="#17365D")

    ax.set_xlabel("Predicted Result", color="#17365D")
    ax.set_ylabel("Actual Result", color="#17365D")
    ax.set_title("Confusion Matrix", color="#17365D")

    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(
                j, i, cm[i, j],
                ha="center",
                va="center",
                color="#17365D"
            )

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    st.code(report, language="text")

    st.divider()

    st.subheader("Feature Importance")

    importance = model.named_steps[
        "classifier"
    ].feature_importances_

    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": importance
    }).sort_values(
        by="Importance",
        ascending=False
    )

    st.bar_chart(
        importance_df.set_index("Feature")
    )

# ====================================================
# DATASET
# ====================================================

elif page == "Dataset":

    st.header("📁 Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", len(df))
    col2.metric("Training Records", len(X_train))
    col3.metric("Testing Records", len(X_test))

    st.divider()

    st.subheader("Dataset")

    st.dataframe(
        df,
        use_container_width=True
    )

    st.divider()

    st.subheader("Dataset Statistics")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )

    st.subheader("Missing Values")

    missing_values = df.isnull().sum()

    st.dataframe(
        missing_values.rename("Missing Values"),
        use_container_width=True
    )

# ====================================================
# FOOTER
# ====================================================

st.divider()

st.caption(
    "Student Performance Prediction System | "
    "Machine Learning Project"
)


import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

st.set_page_config(page_title="Student Performance Prediction", page_icon="🎓", layout="wide")

st.title("🎓 Student Performance Prediction System")
st.write("Machine Learning Based Student Result Prediction")

@st.cache_data
def load_data():
    return pd.read_csv("student_performance.csv")

try:
    df = load_data()
except Exception as e:
    st.error("Dataset not found. Please upload student_performance.csv to GitHub.")
    st.stop()

features = ["study_hours", "attendance", "assignment_score", "previous_score", "sleep_hours"]

if not all(c in df.columns for c in features + ["result"]):
    st.error("Dataset columns do not match the required format.")
    st.stop()

X = df[features]
y = df["result"].astype(str).str.strip().str.lower()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", DecisionTreeClassifier(
        max_depth=4, class_weight="balanced", random_state=42
    ))
])

model.fit(X_train, y_train)
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, pos_label="pass", zero_division=0)
recall = recall_score(y_test, predictions, pos_label="pass", zero_division=0)
f1 = f1_score(y_test, predictions, pos_label="pass", zero_division=0)

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Predict Student", "Model Evaluation", "Dataset"]
)

if page == "Dashboard":
    st.header("Model Dashboard")
    a, b, c, d = st.columns(4)
    a.metric("Total Students", len(df))
    b.metric("Accuracy", f"{accuracy*100:.2f}%")
    c.metric("Precision", f"{precision*100:.2f}%")
    d.metric("Recall", f"{recall*100:.2f}%")
    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)
    st.info("This project uses a demonstration dataset.")

elif page == "Predict Student":
    st.header("Predict Student Result")
    with st.form("prediction_form"):
        study = st.slider("Study Hours per Day", 0.0, 12.0, 5.0)
        attendance = st.slider("Attendance (%)", 0, 100, 85)
        assignment = st.slider("Assignment Score", 0, 100, 80)
        previous = st.slider("Previous Score", 0, 100, 75)
        sleep = st.slider("Sleep Hours", 0.0, 12.0, 7.0)
        submitted = st.form_submit_button("Predict Result")

    if submitted:
        sample = pd.DataFrame([{
            "study_hours": study,
            "attendance": attendance,
            "assignment_score": assignment,
            "previous_score": previous,
            "sleep_hours": sleep
        }])
        result = model.predict(sample)[0]
        confidence = max(model.predict_proba(sample)[0]) * 100

        if result == "pass":
            st.success(f"Prediction: {result.upper()}")
        else:
            st.error(f"Prediction: {result.upper()}")

        st.metric("Model Confidence", f"{confidence:.2f}%")
        st.caption("Confidence is a model estimate, not a guarantee.")

elif page == "Model Evaluation":
    st.header("Model Performance")
    a, b, c, d = st.columns(4)
    a.metric("Accuracy", f"{accuracy*100:.2f}%")
    b.metric("Precision", f"{precision*100:.2f}%")
    c.metric("Recall", f"{recall*100:.2f}%")
    d.metric("F1 Score", f"{f1*100:.2f}%")

    st.subheader("Confusion Matrix")
    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, predictions, labels=labels)
    fig, ax = plt.subplots()
    ax.imshow(cm)
    ax.set_xticks(range(len(labels)), labels=labels)
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Classification Report")
    st.text(classification_report(y_test, predictions, zero_division=0))

    st.subheader("Feature Importance")
    importance = model.named_steps["classifier"].feature_importances_
    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": importance
    }).sort_values("Importance", ascending=False)
    st.bar_chart(importance_df.set_index("Feature"))

elif page == "Dataset":
    st.header("Dataset Information")
    st.write(f"Total Records: {len(df)}")
    st.write(f"Training Records: {len(X_train)}")
    st.write(f"Testing Records: {len(X_test)}")
    st.dataframe(df, use_container_width=True)

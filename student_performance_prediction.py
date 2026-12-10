"""
Student Performance Prediction System
A beginner-friendly Machine Learning classification project.
Dataset: student_performance.csv (sample demonstration data)
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, ConfusionMatrixDisplay
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "student_performance.csv")

def main():
    print("=" * 58)
    print("       STUDENT PERFORMANCE PREDICTION SYSTEM")
    print("=" * 58)

    # 1. Load dataset
    data = pd.read_csv(DATA_PATH)
    print("\n1. DATASET LOADED")
    print("Total student records:", len(data))
    print("\nFirst five records:")
    print(data.head().to_string(index=False))

    # 2. Separate input features (X) and target (y)
    X = data.drop("result", axis=1)
    y = data["result"]

    # 3. Data preprocessing: fill missing numeric values with median
    imputer = SimpleImputer(strategy="median")
    X_clean = imputer.fit_transform(X)
    print("\n2. DATA PREPROCESSING")
    print("Missing values handled using median imputation.")

    # 4. Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X_clean, y, test_size=0.20, random_state=42, stratify=y
    )
    print("\n3. TRAINING AND TESTING")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    # 5. Train a Decision Tree classification model
    model = DecisionTreeClassifier(
        max_depth=4, random_state=42, class_weight="balanced"
    )
    model.fit(X_train, y_train)
    print("\n4. MODEL TRAINED: Decision Tree Classifier")

    # 6. Evaluate model
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, pos_label="Pass", zero_division=0)
    recall = recall_score(y_test, predictions, pos_label="Pass", zero_division=0)
    f1 = f1_score(y_test, predictions, pos_label="Pass", zero_division=0)

    print("\n5. MODEL EVALUATION")
    print(f"Accuracy : {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall   : {recall * 100:.2f}%")
    print(f"F1-Score : {f1 * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions, zero_division=0))

    # 7. Save confusion matrix
    cm = confusion_matrix(y_test, predictions, labels=["Fail", "Pass"])
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Fail", "Pass"])
    display.plot()
    plt.title("Student Result - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "confusion_matrix.png"))
    plt.close()

    # 8. Save feature importance chart
    importance = pd.Series(model.feature_importances_, index=X.columns).sort_values()
    importance.plot(kind="barh", title="Feature Importance")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "feature_importance.png"))
    plt.close()

    # 9. Predict a new student's result
    print("\n6. TRY A NEW STUDENT")
    print("Enter the student's information below.")
    try:
        study = float(input("Study hours per day (0-12): "))
        attendance = float(input("Attendance percentage (0-100): "))
        assignment = float(input("Assignment score (0-100): "))
        previous = float(input("Previous exam score (0-100): "))
        sleep = float(input("Sleep hours per day (0-24): "))

        if not (0 <= study <= 12 and 0 <= attendance <= 100
                and 0 <= assignment <= 100 and 0 <= previous <= 100
                and 0 <= sleep <= 24):
            print("Invalid input: please enter values within the given ranges.")
            return

        new_student = pd.DataFrame([{
            "study_hours": study,
            "attendance": attendance,
            "assignment_score": assignment,
            "previous_score": previous,
            "sleep_hours": sleep
        }])
        new_clean = imputer.transform(new_student)
        result = model.predict(new_clean)[0]
        probability = model.predict_proba(new_clean)[0]
        confidence = max(probability) * 100

        print("\n" + "=" * 45)
        print("PREDICTION RESULT:", result.upper())
        print(f"Model confidence: {confidence:.2f}%")
        print("=" * 45)
    except ValueError:
        print("Invalid input. Please enter numbers only.")

    print("\nCharts saved: confusion_matrix.png and feature_importance.png")
    print("Project completed successfully!")

if __name__ == "__main__":
    main()

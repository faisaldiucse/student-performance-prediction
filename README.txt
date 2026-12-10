# Student Performance Prediction System

## Project overview
This beginner-friendly Machine Learning project predicts whether a student may Pass or Fail based on study hours, attendance, assignment score, previous exam score, and sleep hours.

## Machine Learning concepts demonstrated
- Supervised Learning
- Classification
- Data preprocessing (missing-value handling)
- Train-test split
- Decision Tree Classifier
- Prediction on new input
- Evaluation: Accuracy, Precision, Recall, F1-score
- Confusion Matrix and Feature Importance

## Requirements
Python 3.9 or newer is recommended.

Install the required libraries:
```bash
python -m pip install pandas numpy matplotlib scikit-learn
```

## How to run
1. Extract the ZIP file.
2. Open the extracted folder in VS Code, PyCharm, or IDLE.
3. Open a terminal in that folder.
4. Run:
```bash
python student_performance_prediction.py
```
5. Enter the requested student information when prompted.

## Files
- `student_performance_prediction.py` - complete project code
- `student_performance.csv` - sample dataset (400 student records)
- `requirements.txt` - required Python libraries
- `confusion_matrix.png` - generated after running the project
- `feature_importance.png` - generated after running the project

## Important note about the dataset
The included CSV is a synthetic sample dataset created for a classroom demonstration. It is not real student academic data. The model learns patterns from this sample, so its predictions are educational demonstrations and should not be used to make real academic decisions.

## Simple explanation for the instructor
This is a Supervised Machine Learning project because the dataset contains input features and known result labels (Pass/Fail). It is a Classification problem because the output belongs to one of two classes. First, we load and preprocess the data, then split it into training and testing sets. We train a Decision Tree Classifier using the training data. Finally, we evaluate it with accuracy, precision, recall, F1-score, and a confusion matrix, and use it to predict the result of a new student.

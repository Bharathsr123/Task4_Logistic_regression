# ==============================
# Task 4: Logistic Regression
# Breast Cancer Classification
# ==============================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    accuracy_score,
    classification_report
)

# ----------------------------------
# Step 1: Load Dataset
# ----------------------------------
data = pd.read_csv("data.csv")

print("\nFirst 5 Rows")
print(data.head())

print("\nDataset Shape")
print(data.shape)

print("\nColumn Names")
print(data.columns)

print("\nDataset Information")
print(data.info())

print("\nMissing Values")
print(data.isnull().sum())

# ----------------------------------
# Step 2: Remove Unnecessary Columns
# ----------------------------------

# Drop ID column
data.drop("id", axis=1, inplace=True)

# Drop empty column
data.drop("Unnamed: 32", axis=1, inplace=True)

# ----------------------------------
# Step 3: Convert Target Column
# ----------------------------------

# M = 1
# B = 0

data["diagnosis"] = data["diagnosis"].map({"M":1, "B":0})

# ----------------------------------
# Step 4: Separate Features & Target
# ----------------------------------

X = data.drop("diagnosis", axis=1)
y = data["diagnosis"]

# ----------------------------------
# Step 5: Train-Test Split
# ----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples :", len(X_test))

# ----------------------------------
# Step 6: Standardize Features
# ----------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# ----------------------------------
# Step 7: Train Logistic Regression
# ----------------------------------

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# ----------------------------------
# Step 8: Predictions
# ----------------------------------

y_pred = model.predict(X_test)

# Probability values
y_prob = model.predict_proba(X_test)[:,1]

# ----------------------------------
# Step 9: Evaluation
# ----------------------------------

print("\nAccuracy")
print(accuracy_score(y_test, y_pred))

print("\nPrecision")
print(precision_score(y_test, y_pred))

print("\nRecall")
print(recall_score(y_test, y_pred))

print("\nROC-AUC Score")
print(roc_auc_score(y_test, y_prob))

print("\nClassification Report")
print(classification_report(y_test, y_pred))

# ----------------------------------
# Step 10: Confusion Matrix
# ----------------------------------

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Benign","Malignant"]
)

disp.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.show()

# ----------------------------------
# Step 11: ROC Curve
# ----------------------------------

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure(figsize=(7,5))
plt.plot(fpr, tpr, label="Logistic Regression")

plt.plot([0,1],[0,1],'r--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")

plt.legend()

plt.savefig("roc_curve.png")

plt.show()

# ----------------------------------
# Step 12: Threshold Demonstration
# ----------------------------------

custom_threshold = 0.60

y_pred_threshold = (y_prob >= custom_threshold).astype(int)

print("\nResults Using Threshold =", custom_threshold)

print("Precision:",
      precision_score(y_test, y_pred_threshold))

print("Recall:",
      recall_score(y_test, y_pred_threshold))

# ----------------------------------
# Step 13: Sigmoid Function Example
# ----------------------------------

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

values = np.linspace(-10, 10, 200)

plt.figure(figsize=(7,5))

plt.plot(values, sigmoid(values))

plt.title("Sigmoid Function")

plt.xlabel("z")

plt.ylabel("Probability")

plt.grid(True)

plt.savefig("sigmoid_curve.png")

plt.show()

print("\nTask Completed Successfully!")
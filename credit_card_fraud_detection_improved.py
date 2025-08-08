import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
credit_card_data = pd.read_csv("creditcard.csv")

# Split legit and fraud
legit = credit_card_data[credit_card_data.Class == 0]
fraud = credit_card_data[credit_card_data.Class == 1]

# Balance dataset
legit_sample = legit.sample(n=len(fraud), random_state=1)
new_data = pd.concat([legit_sample, fraud], axis=0)

# Split features and target
x = new_data.drop(columns='Class', axis=1)
y = new_data['Class']

# Scale features
scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

# Train/test split
x_train, x_test, y_train, y_test = train_test_split(
    x_scaled, y, test_size=0.2, stratify=y, random_state=2)

# Train logistic regression
model = LogisticRegression()
model.fit(x_train, y_train)

# Predictions
train_pred = model.predict(x_train)
test_pred = model.predict(x_test)

# Accuracy scores
print("Training Accuracy:", accuracy_score(y_train, train_pred))
print("Test Accuracy:", accuracy_score(y_test, test_pred))

# Classification metrics
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_pred))
print("\nClassification Report:")
print(classification_report(y_test, test_pred))
print("ROC AUC Score:", roc_auc_score(y_test, test_pred))

# Cross-validation
cv_scores = cross_val_score(model, x_scaled, y, cv=5, scoring='accuracy')
print("Cross-validation scores:", cv_scores)
print("Average CV accuracy:", cv_scores.mean())

# Plot confusion matrix
plt.figure(figsize=(5, 4))
sns.heatmap(confusion_matrix(y_test, test_pred), annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# Save model
joblib.dump(model, "fraud_detection_model.pkl")
print("Model saved as fraud_detection_model.pkl")


# 💳 Credit Card Fraud Detection System

This project implements a **machine learning model** to detect fraudulent credit card transactions using **Logistic Regression**. It handles class imbalance using **under-sampling**, performs scaling, and evaluates the model using multiple metrics like accuracy, confusion matrix, classification report, and ROC AUC score.

---

## 📁 Dataset

- Source: [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- Format: `CSV`
- Shape: `284,807 rows × 31 columns`
- Target Column: `Class` → 0 = Legit, 1 = Fraud

---

## 🛠️ Tech Stack

| Library           | Purpose                            |
|-------------------|------------------------------------|
| pandas, numpy     | Data loading and manipulation      |
| matplotlib, seaborn | Data visualization                |
| scikit-learn      | ML modeling and evaluation         |
| joblib            | Saving trained model               |

---

## 🚀 Features

- Under-sampling for class balance
- Feature scaling using StandardScaler
- Model training with Logistic Regression
- Performance metrics:
  - Accuracy
  - Confusion Matrix
  - Classification Report
  - ROC AUC Score
- Cross-validation
- Model export using `joblib`

---

## 🧪 How to Run

1. Download the dataset from Kaggle and place `creditcard.csv` in the project folder.
2. Install dependencies:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```
3. Run the script:
```bash
python credit_card_fraud_detection_improved.py
```
4. The model will be saved as `fraud_detection_model.pkl`.

---

## 📊 Output Example

- Classification report with precision/recall
- ROC AUC score indicating model quality
- Confusion matrix heatmap
- Trained model file for future use

---

## 📌 Future Enhancements

- Try models like **XGBoost**, **RandomForest**, or **LightGBM**
- Implement **SMOTE** or **ADASYN** oversampling
- Deploy using **Streamlit** or **Flask**
- Add real-time transaction prediction

---

## 👨‍💻 Author

- **Nitesh Solanki**
- Project for educational & FinTech applications

---

## 🔗 License

MIT License — free for personal and academic use.

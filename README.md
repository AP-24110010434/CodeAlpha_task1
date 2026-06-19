# Credit Scoring Model

## Objective

The objective of this project is to predict an individual's creditworthiness using historical financial data.

---

## Approach

This project uses supervised machine learning classification algorithms:

- Logistic Regression
- Decision Tree
- Random Forest

The models analyze financial attributes and classify whether an individual is creditworthy or not.

---

## Dataset

The dataset contains the following features:

- Income
- Debt
- Monthly Payment
- Payment History
- Target (Creditworthy or Not Creditworthy)

---

## Feature Engineering

Additional financial ratio features were created:

- Debt-to-Income Ratio
- Payment-to-Income Ratio

These engineered features help improve model performance.

---

## Tools and Libraries Used

- Python
- Pandas
- NumPy
- Scikit-learn

---

## Project Structure

```
Credit_Scoring_Model/
│
├── CREDIT_SCORING_MODEL.py
├── credit_data.csv
├── requirements.txt
└── README.md
```

---

## Steps Performed

1. Loaded the credit dataset.
2. Performed feature engineering.
3. Preprocessed numeric and categorical features.
4. Split the dataset into training and testing sets.
5. Trained three classification models:
   - Logistic Regression
   - Decision Tree
   - Random Forest
6. Evaluated model performance.

---

## Evaluation Metrics

The following metrics were used:

- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix
- Classification Report

---

## Sample Output

### Logistic Regression

Precision : 1.0

Recall : 1.0

F1-Score : 1.0

ROC-AUC : 1.0

### Decision Tree

Precision : 1.0

Recall : 1.0

F1-Score : 1.0

ROC-AUC : 1.0

### Random Forest

Precision : 1.0

Recall : 1.0

F1-Score : 1.0

ROC-AUC : 1.0

---

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python CREDIT_SCORING_MODEL.py
```

---

## Outcome

The project successfully predicts creditworthiness using machine learning classification algorithms. All models achieved excellent performance on the sample dataset and were evaluated using Precision, Recall, F1-Score, ROC-AUC, and confusion matrix metrics.
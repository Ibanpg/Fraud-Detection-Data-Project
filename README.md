# Fraud Detection Project

## Background and Motivation
Financial fraud is a major challenge for banks and financial institutions, leading to large monetary losses
and erosion of customer trust. Detecting fraudulent activity is difficult because fraudsters adapt quickly,
and fraudulent transactions are often rare compared to legitimate ones. This creates a highly imbalanced
prediction problem.

We chose this topic because it allows us to apply machine learning methods to a real-world and socially
important problem. Fraud detection combines data science concepts such as feature engineering, handling
imbalanced data, and model interpretability. Our project provides a chance to practice classification
tasks, evaluate baseline methods, and extend to more sophisticated approaches, with the possibility of
incorporating causal reasoning to understand feature relationships.

## Data
We use the Bank Account Fraud Dataset (NeurIPS 2022), available on Kaggle:
`https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022`

The dataset was designed for benchmarking fraud detection models and comes from synthetic but realistic
banking transactions.

- **Size**: About 1.1 million rows, with both fraudulent and non-fraudulent samples.
- **Attributes**: Demographic information, financial account details, and behavioral features (e.g.,
  credit scores, income, age, and past account activity). The target variable indicates whether the
  account is fraudulent.

Key attributes include:
- **Income**: Annual income of the applicant in quantiles. Ranges between `[0, 1]`.
- **Employment**: Employment status of the applicant.
- **Velocity attributes**: Velocity of total applications made in last 6, 12 hours.
- **Credit risk score**: Internal score of application risk. Ranges between `-176` and `387`.
- **Session length**: Length of user session in banking website in minutes.

> Note: The dataset is not included in this repository. Download it from Kaggle and place it in the
> project root (or update paths in the notebook).

## Scope
The primary task is classification: distinguishing fraudulent from non-fraudulent accounts. We structure
the project in the following steps:

1. **Preprocess the data** to deal with missing values and categorical encoding.
2. **Exploratory data analysis (EDA)** and **dimensionality reduction** (PCA or similar) to explore
   structure in the data and reduce noise if necessary.
3. **Baseline models** that are easy to interpret (logistic regression, decision trees).
4. **Evaluation** using precision, recall, F1, and ROC-AUC (appropriate for imbalanced data).
5. **Stronger models** such as Random Forest, plus hyperparameter tuning to improve performance.
6. **Regularization and feature selection** to reduce overfitting with high-dimensional features.
7. **Ensemble learning** to improve robustness and compare model performance.
8. **Causal study** to examine whether attributes such as credit score or income have causal effects on
   fraud risk, not just correlations.

## Project Structure
```
.
├── Base.csv
├── MS5.ipynb
└── README.md
```

## Getting Started
1. **Create a virtual environment** (recommended).
2. **Install dependencies** (see notebook for exact versions).
3. **Download the dataset** from Kaggle and place it in the repository root as `Base.csv`.
4. **Run the notebook**:
   - Open `MS5.ipynb` in Jupyter or VS Code.
   - Execute the cells top to bottom.

## Evaluation Metrics
Because fraudulent cases are rare, accuracy is not sufficient. We prioritize:
- **Precision**
- **Recall**
- **F1 score**
- **ROC-AUC**

## Ethical Considerations
- Models can encode or amplify bias present in historical data.
- False positives can harm legitimate customers; false negatives can lead to financial losses.
- We aim for transparency and interpretability, especially in baseline models.

## License
This project is intended for educational and research purposes.

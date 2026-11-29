# Stroke Risk Factors & Clinical Triage App

**Course:** Introduction to Data Science (25AI2104)  
**Project allocation:** No. 49  
**Dataset:** Stroke Prediction Dataset (Kaggle)

## Problem statement
Impute BMI and smoking attributes, investigate hypertension/glucose relationships using Chi-Square analysis and Logistic Regression, and deploy a Streamlit stroke-risk screening application.

## Important medical limitation
This is an educational data-science demonstration using a historical dataset. It is not a medical device, diagnostic system, or substitute for professional medical advice. Predictions are uncertain and may be affected by dataset bias, class imbalance, and limitations in the source data.

## Dataset
Download the allocated dataset from:
https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset

Place the CSV at:
`data/raw/healthcare-dataset-stroke-data.csv`

Do not upload the raw CSV to GitHub. The supplied college Git workflow guide says to exclude CSV/XLSX files and large datasets.

## Ubuntu / VS Code setup
```bash
sudo apt update
sudo apt install python3 python3-venv python3-pip git -y
mkdir -p ~/Stroke-Risk-Project
cd ~/Stroke-Risk-Project
# Copy/extract this project into this folder
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the analysis
```bash
python -m src.data_audit
python -m src.eda
python -m src.statistics
python -m src.train_model
```

Then launch the application:
```bash
streamlit run app.py
```

## Project stages
1. Dataset audit and data dictionary
2. Data cleaning and missing-value analysis
3. Exploratory data analysis
4. Chi-Square statistical tests
5. Feature preprocessing and model training
6. Model evaluation
7. Streamlit application
8. Report, presentation, GitHub and viva

## Interpretation notes
- `stroke` is the binary target (0 = no recorded stroke, 1 = recorded stroke).
- `id` is an identifier and is excluded from model features.
- `Unknown` in `smoking_status` is an explicit category in this dataset, not automatically a null. The pipeline preserves it as a category; actual null values are imputed using the most frequent training category.
- BMI missing values are imputed with the median learned from the training data only.
- The target is imbalanced. Accuracy alone is not an adequate evaluation metric. Report recall, precision, F1, ROC-AUC, average precision and the confusion matrix.
- A Chi-Square test requires categorical variables. For glucose, the analysis script creates data-derived quartile groups for an exploratory independence test. Logistic Regression also models glucose as a continuous predictor.
- Statistical association does not prove causation.

## Folder layout
```text
data/raw/             Original downloaded CSV (not committed)
data/processed/       Optional cleaned data (not committed)
notebooks/            Guided Jupyter notebooks
src/                  Reusable analysis and model code
models/               Trained model artifact (not committed by default)
reports/figures/      Generated charts
docs/                 Final report PDF and PPT
app.py                Streamlit application
```
Project Overview

Stroke Risk Factors & Clinical Triage App

This project explores healthcare data to identify patterns associated with recorded stroke outcomes and develops machine learning models for an educational screening demonstration.

Objectives

- Perform data cleaning and auditing.
- Explore relationships between patient characteristics and recorded stroke outcomes.
- Conduct statistical hypothesis testing.
- Train Logistic Regression and Random Forest classification models.
- Evaluate models using multiple classification metrics.
- Develop an interactive Streamlit application.

Dataset

Dataset: Healthcare Dataset – Stroke Data.

The dataset contains patient demographic information, medical history, lifestyle information, and a binary stroke outcome.

Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn
- Streamlit
- Joblib

Project Structure

Stroke-Risk-Project/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
├── models/
├── notebooks/
│
├── reports/
│   ├── figures/
│   └── model_metrics.json
│
├── src/
│   ├── config.py
│   ├── data_audit.py
│   ├── eda.py
│   ├── statistics.py
│   └── train_model.py
│
├── tests/
│   └── test_model.py
│
├── app.py
├── requirements.txt
└── README.md

Methodology

1. Data collection and loading.
2. Data quality assessment.
3. Exploratory Data Analysis.
4. Statistical hypothesis testing.
5. Data preprocessing.
6. Model training.
7. Model evaluation.
8. Streamlit application development.

Machine Learning Models

Two classification algorithms are implemented:

- Logistic Regression
- Random Forest Classifier

Logistic Regression is saved as the application pipeline.

Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision
- Confusion Matrix

Refer to "reports/model_metrics.json" for the actual evaluation results.

How to Run the Project

1. Clone the repository

git clone YOUR_GITHUB_REPOSITORY_URL
cd Stroke-Risk-Project

2. Create a virtual environment

python3 -m venv .venv
source .venv/bin/activate

3. Install dependencies

pip install -r requirements.txt

4. Place the dataset

Place the dataset at:

data/raw/healthcare-dataset-stroke-data.csv

5. Run data audit

python -m src.data_audit

6. Generate EDA visualizations

python -m src.eda

7. Run statistical analysis

python -m src.statistics

8. Train machine learning models

python -m src.train_model

9. Run tests

pytest -v

10. Launch Streamlit

streamlit run app.py
Disclaimer
This project is developed for educational and research purposes only. It is not a medical diagnostic system and must not be used to make clinical decisions. Model predictions are not medically validated individual risk estimates. Consult qualified healthcare professionals for medical advice.

# Project Name: Titanic Survival Prediction via Risk Regression

### Intern Information
* **Intern ID:** CITS1320
* **Full Name:** Patchigulla Jaya Kumar
* **Project Name:** Titanic Survival Prediction
* **No. of Weeks:** 2 weeks

---

## Project Scope & Overview
This project constructs an automated predictive classification framework designed to calculate passenger survival probabilities from the historic Titanic shipwreck. Utilizing passenger demographic profiles, cabin tiers, and financial metrics, the system implements a Logistic Regression classification pipeline. This pipeline handles automated data imputation for missing continuous age variables, categorical text encoding, statistical factor visualizations, and provides an operational real-time user validation dashboard interface.

## Key Features & Steps Performed
* **Data Cleansing & Extraction:** Loaded records securely from the local subfolder path, filled missing continuous age attributes using dataset medians, mapped text categories (`Sex`, `Embarked`) to numeric keys, and dropped non-predictive features.
* **Exploratory Visual Analysis:** Generated categorical count plots to evaluate survival dynamics across genders, highlighting structural demographic differences in survival distributions.
* **Predictive Risk Modeling:** Implemented a **Logistic Regression** model using an 80/20 train-test split configuration. Evaluated out-of-sample predictions and mapped error rates with an interactive confusion matrix heatmap.
* **Operational Interface Panel:** Programmed a functional, interactive user interface utilizing Streamlit sliders and input selectors to run real-time passenger risk estimations.

## Project Folder Directory Structure
Your project files are cleanly arranged in the repository in the following structural manner:
```text
TITANIC_PREDICTION_PROJECT/
│
├── Titanic-Dataset.csv/        <-- Subfolder dataset container
│   ├── Titanic_test.csv        <-- Kaggle evaluation holdout data table
│   └── Titanic_train.csv       <-- Primary training data source table
│
├── titanic_notebook.ipynb      <-- [NOTEBOOK/CODE] Data preparation & regression training cells
├── app.py                      <-- [NOTEBOOK/CODE] Streamlit Dashboard source code
├── README.md                   <-- [DOCUMENTATION] (This File)
│
└── screenshots/                <-- [GRAPHS & CHARTS / OUTPUT SCREENSHOTS]
    ├── survival_by_gender.png
    ├── titanic_confusion_matrix.png
    └── dashboard_screenshot.png
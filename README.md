# Financial Liquidity Stress Prediction

## 1. Project Overview

Financial liquidity stress can affect a customer's ability to meet near-term financial obligations. Identifying customers who may experience liquidity pressure can help financial service providers develop timely, evidence-based customer support and risk-management strategies.

This project develops a supervised machine learning solution to predict whether a customer is likely to experience financial liquidity stress within the next 30 days.

The project covers the complete machine learning lifecycle, including:

- Business understanding.
- Data understanding and validation.
- Exploratory data analysis.
- Data cleaning and preprocessing.
- Feature engineering.
- Imbalanced classification.
- Model development and comparison.
- Hyperparameter optimisation.
- Model evaluation and threshold selection.
- Model interpretability.
- Final test predictions.
- Deployment through Streamlit.
- Automated testing and reproducibility.

An interactive Streamlit application provides an interface for generating predictions from customer-level input data.

## 2. Business Problem

The target variable is:

`liquidity_stress_next_30d`

Target definitions:

- `0`: No liquidity stress within the next 30 days.
- `1`: Liquidity stress within the next 30 days.

The business objective is to identify customers who may be at elevated risk of near-term liquidity stress.

This is a binary classification problem with an imbalanced target distribution. Consequently, model evaluation considers precision, recall, F1-score, balanced accuracy, ROC-AUC and, particularly, Precision-Recall AUC (PR-AUC).

The decision threshold is selected to balance the identification of stressed customers against false-positive alerts.

## 3. Dataset Description

The project uses separate labelled training and unlabelled test datasets.

| Dataset | Observations | Original columns |
|---|---:|---:|
| Training | 40,000 | 184 |
| Test | 30,000 | 183 |

The training dataset contains the target variable; the test dataset does not.

The original predictor fields cover:

- Customer profile information, including ARPU, age, gender, region, smartphone status, segment and earning pattern.
- Customer activity information.
- Six months of transaction behaviour across seven transaction categories.
- Six months of average balance information.
- A customer identifier, retained for record tracking and excluded from model training.

The target distribution in the labelled training data is:

| Class | Customers | Proportion |
|---|---:|---:|
| No liquidity stress (0) | 34,000 | 85% |
| Liquidity stress (1) | 6,000 | 15% |

The six monthly periods are ordered from M6 (oldest) to M1 (most recent) when chronological analysis is required.

## 4. Project Workflow

### 4.1 Data Understanding and Validation

The initial analysis examined dataset dimensions, data types, target distribution, feature groups and data quality.

Validation checks included:

- Missing values.
- Duplicate records and duplicate identifiers.
- Training and test identifier overlap.
- Target availability and consistency.
- Expected predictor columns and schema alignment.

### 4.2 Exploratory Data Analysis

Exploratory analysis investigated customer profiles, transaction activity, balances, cash flows and differences between stressed and non-stressed customers.

Important observations included:

- The ARPU distribution was strongly right-skewed, with a mean of approximately 24,480.98 and a median of 7,070.80.
- Customers experiencing stress showed lower recent average balances than customers without stress.
- Negative net cash flow occurred in approximately 59.27% of stressed customers, compared with 47.29% of non-stressed customers.
- Recent transaction and balance behaviour provided useful signals for investigating liquidity pressure.

These findings are descriptive associations and should not be interpreted as proof of causation.

### 4.3 Feature Engineering

Fifty additional features were constructed from the original customer-level data.

The engineered features include:

- Monthly transaction volume and value aggregates.
- Monthly inflows, outflows and net cash flow.
- Transaction-category activity across the six-month observation window.
- Category participation rates.
- Six-month balance statistics.
- Net cash flow summary statistics.
- Number of months with negative net cash flow.

The identifier and target were excluded from model predictors.

### 4.4 Preprocessing and Class Imbalance

A leakage-conscious preprocessing workflow was developed using a training and validation split.

The preprocessing pipeline handles numerical and categorical predictors, with transformations fitted within the modelling workflow.

The class imbalance problem was investigated using multiple approaches, including:

- Class weighting.
- Random undersampling.
- SMOTENC for mixed numerical and categorical data.

A separate validation dataset was retained for evaluating model performance and threshold behaviour.

### 4.5 Model Development and Comparison

Five classification algorithms were evaluated using stratified cross-validation:

1. Logistic Regression.
2. Decision Tree.
3. Random Forest.
4. Extra Trees.
5. HistGradientBoosting.

HistGradientBoosting achieved the strongest initial cross-validation results among the compared models.

### 4.6 Hyperparameter Optimisation

RandomizedSearchCV was used to optimise the HistGradientBoosting model.

The selected configuration included:

| Parameter | Selected value |
|---|---:|
| Learning rate | 0.05 |
| Maximum iterations | 400 |
| Maximum leaf nodes | 31 |
| Maximum depth | None |
| Minimum samples per leaf | 50 |
| L2 regularisation | 5.0 |
| Class weight | balanced |
| Random state | 42 |

The search evaluated 15 parameter candidates using five-fold cross-validation.

### 4.7 Model Evaluation and Threshold Selection

PR-AUC was prioritised because the positive class represents only 15% of the labelled training observations.

The selected decision threshold was 0.45, based on out-of-fold threshold analysis.

Out-of-fold results at this threshold:

| Metric | Result |
|---|---:|
| Precision | 0.45 |
| Recall | 0.77 |
| F1-score | 0.57 |
| Balanced accuracy | 0.80 |

Held-out validation results:

| Metric | Result |
|---|---:|
| PR-AUC | 0.63 |
| ROC-AUC | 0.88 |
| Precision | 0.45 |
| Recall | 0.76 |

Validation confusion matrix at the selected threshold:

| | Predicted no stress | Predicted stress |
|---|---:|---:|
| Actual no stress | 5,604 | 1,196 |
| Actual stress | 283 | 917 |

The threshold reflects a deliberate preference for identifying a larger proportion of potentially stressed customers, while accepting additional false-positive classifications.

### 4.8 Model Interpretability

Model interpretation included permutation feature importance and SHAP analysis.

The analysis highlighted the contribution of recent transaction inflows, average balances and net cash flow measures to model predictions.

Feature importance describes model behaviour and predictive associations; it does not establish causal relationships.

### 4.9 Final Model and Test Predictions

After model selection and validation, the selected HistGradientBoosting configuration was refitted using all 40,000 labelled training observations.

The final model was saved as:

`outputs/models/final_hist_gradient_boosting_model.joblib`

It was then applied to the 30,000 unlabelled test observations.

The generated prediction file contains:

- `ID`
- `stress_probability`
- `predicted_stress`

The final classification threshold was 0.45.

The test dataset has no observed target labels available in this project. Therefore, its predictions are not accompanied by test-set accuracy, recall, precision or other ground-truth performance metrics.

## 5. Model Performance Summary

The initial five-fold stratified cross-validation comparison produced the following results:

| Model | PR-AUC (mean) | ROC-AUC (mean) |
|---|---:|---:|
| HistGradientBoosting | 0.64 | 0.88 |
| Random Forest | 0.55 | — |
| Extra Trees | 0.48 | — |
| Logistic Regression | 0.41 | — |
| Decision Tree | 0.22 | — |

The tuned HistGradientBoosting model achieved a best cross-validation PR-AUC of approximately 0.6510 during hyperparameter optimisation.

The cross-validation comparison, tuning results and held-out validation results represent different evaluation stages and should not be treated as interchangeable estimates.

## 6. Deployment Application

The project includes an interactive Streamlit application.

The application supports:

- Uploading customer data in CSV format.
- Input validation.
- Loading the saved machine learning pipeline.
- Generating customer-level stress probabilities and classifications.
- Viewing prediction summaries and probability distributions.
- Filtering prediction results.
- Downloading generated predictions.

The application uses the same data validation, feature engineering and prediction modules used by the automated deployment pipeline.

### Run the application

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the application from the project root:

```bash
streamlit run app.py
```

The application will display a local URL in the terminal. Open that URL in a browser.

Use an authorised CSV file containing the expected raw input schema. The target column is not required for prediction.

## 7. Project Structure

```text
Financial_Stress_Project/
|-- app.py
|-- README.md
|-- requirements.txt
|-- requirements-dev.txt
|-- .gitignore
|-- data/
|   `-- raw/
|       |-- Train (1).csv
|       |-- Test.csv
|       `-- data_dictionary.csv
|-- notebooks/
|   |-- financial_stress_analysis.ipynb
|   `-- financial_stress_analysis.html
|-- outputs/
|   |-- models/
|   |   `-- final_hist_gradient_boosting_model.joblib
|   |-- reports/
|   |   `-- final_test_predictions.csv
|   `-- visualizations/
|-- src/
|   |-- __init__.py
|   |-- data_contract.py
|   |-- feature_engineering.py
|   `-- prediction.py
`-- tests/
    |-- __init__.py
    |-- test_data_contract.py
    |-- test_feature_engineering.py
    |-- test_prediction.py
    `-- test_integration.py
```

## 8. Automated Testing

The project includes four automated test modules using pytest.

| Test module | Tests passed |
|---|---:|
| Data contract | 12 |
| Feature engineering | 13 |
| Prediction engine | 20 |
| Integration | 9 |
| **Total** | **54** |

**Latest test result: 54 passed, 0 failed.**

The tests cover input validation, feature calculations, model loading, prediction logic, probability validation, threshold application, customer-record preservation and prediction parity against the saved reference output.

For the complete testing and notebook environment, install the development dependencies:

```bash
pip install -r requirements-dev.txt
```

This installs the runtime dependencies as well as pytest, Jupyter, SHAP and the notebook visualisation libraries.

Run the complete test suite from the project root:

```bash
python -m pytest -v tests/
```

## 9. Reproducibility

The final prediction workflow is separated into reusable source modules:

- `src/data_contract.py` validates the incoming raw dataset.
- `src/feature_engineering.py` creates the engineered predictors.
- `src/prediction.py` loads the saved model and generates predictions.

The saved model contains the preprocessing and classification pipeline, allowing the prediction workflow to apply the fitted transformations consistently.

The integration tests verify that the deployment pipeline reproduces the previously saved predictions on the original test dataset.

For reproducibility, use the authorised original datasets and project dependency versions. Do not retrain or modify the saved model when attempting to reproduce the existing reference predictions.

## 10. Limitations and Responsible Use

- The test dataset is unlabelled, so its predictive performance cannot be directly measured using ground-truth outcomes.
- The selected threshold reflects a modelling trade-off and may not be optimal for every operational setting.
- Feature importance and SHAP explanations describe predictive associations, not causation.
- The model should be independently validated on future labelled observations before being used for consequential customer decisions.
- Model performance, fairness, data drift and calibration should be monitored if the solution is deployed operationally.
- Predictions should support responsible review and customer assistance rather than serve as the sole basis for adverse financial decisions.

**Data privacy:** The datasets and generated prediction records included in this repository are shared with authorisation for this project. Their publication does not remove the responsibility to protect customer information. Any future redistribution or operational use must comply with applicable data protection requirements, access controls and responsible data-handling practices.

## 11. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn
- Matplotlib
- Plotly
- SHAP
- Joblib
- Streamlit
- Pytest
- Jupyter Notebook

## 12. Conclusion

This project demonstrates an end-to-end machine learning workflow for identifying potential near-term financial liquidity stress.

It combines customer behaviour analysis, engineered financial indicators, imbalanced classification, model optimisation, interpretability and a reusable prediction application.

The completed workflow is supported by a saved model, documented source modules and 54 passing automated tests.

The solution provides a foundation for further validation, monitoring and responsible deployment in an appropriate financial services environment.

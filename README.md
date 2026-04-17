# Crop Production by District (Malaysia)

Machine learning project to model and predict district-level crop production in Malaysia using historical crop, climate, and water-related data.

This repository contains the full analysis and modeling workflow in [WIA1006_MachineLearning.ipynb](WIA1006_MachineLearning.ipynb).

## Project Overview

The notebook builds an end-to-end pipeline that:
- Collects and integrates multiple agriculture-related datasets.
- Cleans and imputes missing values across locations and features.
- Performs exploratory data analysis (EDA) to understand production patterns and data imbalance.
- Engineers domain-informed features (weather interactions, geospatial context, vapour pressure deficit).
- Trains and compares multiple regression models.
- Improves performance using stacking and hyperparameter tuning.

## Problem Statement

Crop production is influenced by multiple interacting factors such as weather, water availability, crop area, and regional characteristics. The objective is to predict crop production more accurately at district/state level by combining these factors in a machine learning framework.

## Data Sources Used in Notebook

The notebook references and integrates these datasets:
- `crops_district_production.csv`
- `water_consumption.csv`
- `water_production.csv`
- `crops_district_area.csv`
- `full_weather.csv`

Core variables include:
- Time and location features (`date`, `state`, `city`)
- Crop and production features (`crop species`, `production`, `area`)
- Weather and water-related measurements

## Workflow Summary

### 1. Data Collection and Cleaning
- Loaded crop, weather, and water datasets.
- Standardized columns and formats.
- Addressed missing values and data gaps for selected states using neighborhood/statistical imputations.

### 2. Data Integration
- Merged climate and water datasets with crop production records.
- Built a unified modeling table for downstream analysis.

### 3. Exploratory Data Analysis (EDA)
- Inspected production distributions by crop species and district.
- Identified skewed distributions and substantial zero values in target-related records.
- Used visual analysis (Seaborn/Matplotlib plots) for trends and relationship checks.

### 4. Feature Engineering
- Created additional predictors including:
  - Vapour Pressure Deficit (VPD)
  - Geospatial features
  - Interaction features between environmental variables
- Applied log transformations (`log1p`) to reduce skewness.
- Applied scaling for model stability where appropriate.

### 5. Modeling and Evaluation
Models explored include:
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor
- MLP Regressor (Neural Network)
- SVR
- KNN Regressor
- Stacking Regressor (ensemble)

Evaluation metrics:
- RMSE (Root Mean Squared Error)
- R2 score

## Key Results

Best-performing configuration from the notebook:
- Tuned Stacking Regressor
- RMSE: **0.9872**
- R2: **0.8439**

Additional reference result:
- Random Forest baseline (strong single model): RMSE ~1.0047, R2 ~0.8383

## Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- XGBoost
- Matplotlib, Seaborn
- Jupyter Notebook

## Repository Structure

- [WIA1006_MachineLearning.ipynb](WIA1006_MachineLearning.ipynb): complete pipeline (data prep, EDA, feature engineering, training, evaluation, stacking)
- [LICENSE](LICENSE)

## How to Run

1. Clone the repository.
2. Create and activate a Python environment.
3. Install dependencies used in the notebook.
4. Place dataset files in accessible paths and update paths in notebook cells if needed.
5. Open and run [WIA1006_MachineLearning.ipynb](WIA1006_MachineLearning.ipynb) sequentially.

## Limitations

- Data quality and missingness handling may influence downstream model behavior.
- Large proportion of zero values can make regression harder and may require specialized two-stage modeling.
- Generalization may vary for underrepresented crop-district combinations.


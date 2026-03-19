# Ferry Fuel Consumption Prediction

Predicting ferry fuel consumption from onboard sensor data using tree-based ensemble models.

## Overview

This project analyzes time-series sensor data collected from a ferry over a two-month period (Feb-Apr 2010). The dataset contains 20 sensor features including GPS coordinates, speed, engine parameters, and fuel density readings recorded as .NET tick timestamps. The goal is to predict fuel consumption based on these operational parameters.

## Approach

1. **Data Loading & Parsing** - Loaded 20 CSV files with raw sensor readings, converted .NET tick timestamps to datetime
2. **Exploratory Data Analysis** - Analyzed temporal coverage, sensor distributions, and correlations
3. **Data Merging** - Evaluated multiple resampling intervals (1min, 2min, 5min) and forecast windows (15min, 30min, 1h) to align asynchronous sensor streams
4. **Feature Engineering** - Created combined features from left/right sensor pairs and removed leakage columns
5. **Modeling** - Trained and compared:
   - **Random Forest** (baseline + tuned)
   - **Gradient Boosting** (baseline + tuned)
6. **Evaluation** - Assessed models using RMSE, parity plots, residual analysis, and learning curves

## Key Findings

- Latitude, longitude, and travel direction were the most important features for predicting fuel consumption
- Both models achieved strong performance, with Gradient Boosting slightly outperforming Random Forest after tuning
- Speed was less important than position-based features

## Tech Stack

- Python, NumPy, Pandas, Matplotlib
- scikit-learn (RandomForestRegressor, GradientBoostingRegressor)

## How to Run

Open and run `Ferry_Fuel_Consumption_Prediction.ipynb` in Jupyter Notebook or Google Colab. The dataset is automatically downloaded when running the notebook.

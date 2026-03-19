# Ferry Fuel Consumption Prediction

Predicting ferry fuel consumption from onboard sensor data using tree-based ensemble models.

## Overview

This project analyzes time-series sensor data collected from a ferry over a two-month period (February 15 - April 12, 2010). The dataset consists of 20 CSV files, each containing a different sensor reading (GPS coordinates, speed, engine parameters, fuel density, wind, rudder angles, pitch, etc.) recorded with .NET tick timestamps. The goal is to predict fuel consumption over 15-minute windows based on these operational parameters.

## Dataset

- **20 sensor files** with two columns each: `.NET tick` timestamp and raw sensor value
- **Time range**: 2010-02-15 to 2010-04-12 (with 2 outage days: Apr 2 and Apr 4)
- **Sensors include**: latitude, longitude, speed (knots and km/h), fuel temperature, fuel density, wind angle, wind speed, rudder angles (port/starboard), draft levels, pitch, track degrees (magnetic and true), true heading
- **Sampling rates vary** across sensors (median gaps from 0.33s to 3.15s), requiring careful alignment

## Process

### 1. Data Loading & Parsing
- Loaded all 20 CSV files and renamed columns to a consistent `time_tick` / `sensor_value_raw` format
- Converted `.NET ticks` to Python datetime timestamps
- Parsed latitude and longitude from `DDMM.MMMM + hemisphere` format into decimal degrees
- Verified all files had 2 columns with no null or duplicate values

### 2. Exploratory Data Analysis
- Computed start/end times, row counts, and time gap statistics per sensor
- Identified that sensor row counts varied widely (548K to 3.9M rows), confirming different sampling frequencies
- Checked daily coverage and found 2 days with no data at all
- Separated numeric and string-containing features for appropriate processing

### 3. Data Merging & Interval Selection
- Since sensors had different sampling rates, exact timestamp matching was not possible
- Ran a grid search over 3 base intervals (1min, 2min, 5min) and 3 forecast windows (15min, 30min, 1h) using a proxy Random Forest model
- **Selected 2-minute base interval with 15-minute forecast window** based on best R2
- Merged all sensors by resampling to the common 2-minute grid using `pd.concat` on timestamp index
- Applied interpolation for short gaps (max 30 minutes) and dropped fully empty rows
- Removed known outage days and trimmed to the common time overlap

### 4. Feature Engineering
- Converted circular features (track degrees magnetic/true, true heading, wind angle) to sin/cos components to avoid the 360/0 discontinuity
- Created combined port/starboard features: average draft, average rudder angle, draft imbalance (difference)
- Computed speed sensor agreement (difference between knots and km/h after unit conversion)
- Built 15-minute window averages from the base-level data
- Created the target variable: **next-window fuel consumption in tons** (shifted fuel amount)
- Removed leakage columns that directly create the target

### 5. Modeling
- Split data temporally: first 80% for training, last 20% for testing (no random shuffle, preserving time order)
- Trained baseline models first, then tuned versions:
  - **Random Forest**: tuned `n_estimators=300`, `max_depth=18`
  - **Gradient Boosting**: tuned `n_estimators=350`, `learning_rate=0.05`, `max_depth=4`

### 6. Evaluation
- Parity plots (predicted vs actual)
- Residual distribution analysis
- Learning curves showing RMSE vs number of boosting iterations
- Feature importance comparison across both models

## Results

### Baseline Models

| Model | R2 | MAE (tons/15min) | RMSE (tons/15min) | sMAPE |
|-------|-----|-------------------|---------------------|-------|
| Gradient Boosting (baseline) | 0.872 | 0.0262 | 0.0355 | 5.96% |
| Random Forest (baseline) | 0.841 | 0.0257 | 0.0397 | 5.76% |

### Tuned Models

| Model | R2 | MAE (tons/15min) | RMSE (tons/15min) | sMAPE |
|-------|-----|-------------------|---------------------|-------|
| **Gradient Boosting (tuned)** | **0.882** | **0.0237** | **0.0342** | **5.38%** |
| Random Forest (tuned) | 0.869 | 0.0245 | 0.0360 | 5.50% |

### Top Features (both models agree)

| Feature | RF Importance | GB Importance |
|---------|--------------|---------------|
| track_deg_true_sin | 0.234 | 0.301 |
| latitude | 0.199 | 0.275 |
| longitude | 0.125 | 0.075 |
| true_heading_sin | 0.121 | 0.065 |
| pitch_avg | 0.038 | 0.048 |
| fuel_temp | 0.034 | 0.056 |

## Key Findings

- **Tuned Gradient Boosting was the best model** with R2 = 0.882, meeting the 85% accuracy requirement
- **Position and direction dominate fuel prediction**: latitude, longitude, and travel direction (track_deg_true_sin) were the most important features across both models. This makes sense because the ferry follows a fixed route and fuel usage depends heavily on where it is along that route
- **Speed was surprisingly unimportant**, likely because the ferry travels at relatively constant speeds
- The learning curve showed that the model converges quickly (~50-60 boosting iterations) and additional trees after that mainly reduce training error without improving test performance
- Residuals were centered near zero and approximately normally distributed, confirming the model was not systematically biased

## Tech Stack

- Python, NumPy, Pandas, Matplotlib
- scikit-learn (RandomForestRegressor, GradientBoostingRegressor)

## How to Run

Open and run `Ferry_Fuel_Consumption_Prediction.ipynb` in Jupyter Notebook or Google Colab. The dataset is automatically downloaded when running the notebook.

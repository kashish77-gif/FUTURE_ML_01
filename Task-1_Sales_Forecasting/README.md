# Sales & Demand Forecasting System

An end-to-end machine learning project that analyzes historical retail sales and generates multi-step demand forecasts using LightGBM and recursive time-series prediction.

## Project Overview

This project forecasts daily sales across multiple stores and product families. It combines historical sales patterns, calendar information, promotional activity, store attributes, and oil prices to generate predictions for a 16-day forecasting horizon.

An interactive Streamlit dashboard presents historical sales insights and forecast results.

## Key Features

- Exploratory Data Analysis of historical retail sales.
- Time-based feature engineering.
- Lag and rolling statistical features.
- Store, product-family, holiday, and oil-price information.
- LightGBM regression model.
- Recursive 16-day sales forecasting.
- Interactive Streamlit dashboard.
- Downloadable forecast results in CSV format.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- LightGBM
- Plotly
- Streamlit
- Jupyter Notebook

## Model Performance

The model was evaluated using a chronological 16-day validation period with recursive forecasting.

| Metric | Validation Result |
|---|---:|
| RMSLE | 0.41666 |
| RMSE | 261.25 |
| MAE | 78.18 |

**Note:** Validation results are from the recursive forecasting procedure. The final test-period predictions do not have ground-truth labels available in this project.

## Project Structure

```text
Task-1_Sales_Forecasting/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── raw/
│   └── processed/
│       └── final_sales_forecast.csv
│
├── notebooks/
│   ├── 01_Data_Understanding.ipynb
│   └── 02_Feature_Engineering.ipynb
│
└── venv/
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/kashish77-gif/FUTURE_ML_01.git
```

### 2. Navigate to the project folder

```bash
cd FUTURE_ML_01/Task-1_Sales_Forecasting
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the dashboard

```bash
streamlit run app.py
```

## Forecast Output

The final predictions are saved in:

`data/processed/final_sales_forecast.csv`

The CSV contains:

- `id`: Test record identifier.
- `sales`: Predicted sales value.

The forecast covers August 16–31, 2017.

## Important Notes

- The raw dataset is required to run the dashboard.
- The processed forecast CSV is required for displaying predictions.
- The virtual environment should not be uploaded to GitHub.
- The model uses recursive forecasting, where each day's predictions are used to update the history for subsequent forecast days.

## Author

**Kashish Vashishta**

B.Tech – Computer Science Engineering

GitHub: [kashish77-gif](https://github.com/kashish77-gif)
# Electricity Consumption Forecasting

A machine learning and deep learning project for forecasting household electricity consumption from historical time-series data. The project compares an XGBoost regression model with a stacked LSTM network and evaluates their performance using MAE and MSE.

## Project overview

Accurate electricity-consumption forecasting can help households and energy providers understand demand patterns and plan energy usage more effectively. This project analyzes historical household power-consumption data, creates time-based and lag-based features, and trains forecasting models to predict future consumption.

The workflow covers:

- Loading and inspecting historical electricity-consumption data.
- Cleaning missing or invalid observations.
- Parsing timestamps and organizing the data chronologically.
- Extracting time-based features such as hour, day, month, and weekday.
- Creating lag and rolling-window features for time-series forecasting.
- Preparing sequential data for the LSTM model.
- Training an XGBoost regression model.
- Training a stacked LSTM neural network.
- Evaluating model performance using MAE and MSE.
- Comparing the forecasting results of both approaches.

## Models

### XGBoost regression

XGBoost is trained on engineered time-series features, including calendar information, lagged consumption values, and rolling statistics. It provides a strong tree-based baseline for nonlinear forecasting problems.

### Stacked LSTM

The LSTM model is designed to learn patterns from sequences of previous electricity-consumption observations. Stacked LSTM layers are used to capture more complex temporal relationships in the data.

## Reported results

The reported evaluation results for the XGBoost model are:

| Metric | Value |
|---|---:|
| Mean Absolute Error (MAE) | 0.0312 |
| Mean Squared Error (MSE) | 0.0024 |

These values depend on the dataset, preprocessing steps, feature engineering, train-test split, and random seeds used during the experiment. Run the project with the same configuration to reproduce the reported results.

## Technologies used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- TensorFlow / Keras
- Matplotlib
- Seaborn
- Jupyter Notebook

## Suggested project structure

```text
Electricity-Consumption-Forecasting/
├── data/
│   └── household_power_consumption.txt
├── notebooks/
│   └── electricity_consumption_forecasting.ipynb
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── train_xgboost.py
│   ├── train_lstm.py
│   └── evaluate_models.py
├── models/
├── results/
├── requirements.txt
└── README.md
```

## Dataset

The project requires a historical household electricity-consumption dataset with a timestamp column and one or more consumption-related target values.

Place the dataset inside the `data/` directory and update the input path in the notebook or Python scripts.

If you are using the UCI Individual Household Electric Power Consumption dataset, keep the original license and citation requirements associated with the dataset.

## Installation

Clone the repository:

```bash
git clone https://github.com/alpha807/Electricity-Consumption-Forecasting.git
cd Electricity-Consumption-Forecasting
```

Create and activate a virtual environment:

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### macOS and Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Running the project

### Using Jupyter Notebook

```bash
jupyter notebook
```

Open the notebook inside the `notebooks/` directory and run the cells in order.

### Using Python scripts

If the project is organized into scripts, run the preprocessing, training, and evaluation steps in this order:

```bash
python src/data_preprocessing.py
python src/feature_engineering.py
python src/train_xgboost.py
python src/train_lstm.py
python src/evaluate_models.py
```

Update the script names or paths if your local project uses a different structure.

## Evaluation metrics

The models are evaluated using:

- **MAE:** Measures the average absolute difference between actual and predicted consumption values.
- **MSE:** Penalizes larger prediction errors more strongly by averaging squared errors.

Lower values indicate better forecasting performance.

## Reproducibility

For more consistent results:

- Keep the data split chronological to avoid using future observations to predict the past.
- Use the same preprocessing and feature-engineering steps for training and testing.
- Set random seeds for NumPy, TensorFlow, and the machine-learning workflow.
- Save the feature schema and preprocessing objects used during training.
- Evaluate the final model on a test period that was not used during training.

## Future improvements

- Add walk-forward or expanding-window validation.
- Tune the XGBoost and LSTM hyperparameters.
- Add weather, holiday, and occupancy features when available.
- Build a Flask API for serving forecasts.
- Add Docker support for reproducible deployment.
- Create a dashboard for visualizing historical consumption and future predictions.

## Author

**Mohamed Tarek Awwad**

- GitHub: https://github.com/alpha807
- LinkedIn: https://www.linkedin.com/in/mohamed-awad-eru

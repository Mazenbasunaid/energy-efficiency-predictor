# Energy Efficiency: Heating Load Predictor

An end-to-end regression project that predicts the heating load of a building from eight shape parameters. It goes from EDA and baseline models to a tuned neural network, tracks the final model with MLflow, and serves predictions through a small Flask web app. Built as a Master's course project (Introduction to Data Science).

## Stack

- Python 3.11, pandas, NumPy, Matplotlib
- scikit-learn (Linear and Ridge regression, StandardScaler, GridSearchCV)
- TensorFlow / Keras, wrapped with SciKeras for grid search
- MLflow for experiment tracking
- Flask for deployment

## Results

Test set (20% hold-out, 154 buildings), target Y1 = heating load:

| Model | MSE | R² |
|---|---|---|
| Linear Regression | 9.153 | 0.912 |
| Ridge Regression | 9.153 | 0.912 |
| Neural Network (64-32-1) | 1.610 | 0.985 |
| Neural Network (tuned with GridSearchCV) | **0.379** | **0.996** |

## Features

- EDA: distributions, boxplots, correlation matrix and feature-vs-target scatterplots
- Linear and Ridge regression baselines
- Feedforward neural network with early stopping and loss curves
- Hyperparameter tuning (layer sizes, learning rate) with 3-fold GridSearchCV
- MLflow logging of parameters, metrics and the final model
- Flask form that takes the eight building parameters and returns a predicted heating load

## Getting started

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Run the web app (uses the trained model in `models/`):

```bash
python app.py
```

Then open http://127.0.0.1:5000.

To retrain, open `energy_efficiency_modeling.ipynb` and run all cells. This overwrites the files in `models/` and creates a local MLflow store (`mlflow.db`, `mlruns/`). To browse the logged runs:

```bash
mlflow ui
```

## Project structure

```
energy-efficiency-predictor/
├── energy_efficiency_modeling.ipynb   # EDA, models, tuning, MLflow logging
├── app.py                             # Flask app serving the trained model
├── data/
│   └── ENB2012_data.xlsx              # UCI Energy Efficiency dataset
├── models/
│   ├── nn_model.keras                 # tuned neural network
│   └── scaler_nn.joblib               # StandardScaler fitted on the training data
├── requirements.txt
└── README.md
```

## Dataset

[Energy Efficiency](https://archive.ics.uci.edu/dataset/242/energy+efficiency) dataset from the UCI Machine Learning Repository (A. Tsanas and A. Xifara, 2012), licensed under CC BY 4.0. It contains 768 simulated building shapes with 8 features (X1–X8) and two targets: heating load (Y1) and cooling load (Y2). This project predicts Y1.

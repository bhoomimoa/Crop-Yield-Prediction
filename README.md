# Crop Yield Prediction

A simple Flask web application for predicting crop yield using pre-trained machine learning models.

## What this project does

- Loads pre-trained models for Linear Regression, Decision Tree, and Random Forest.
- Accepts user input for crop, country, year, rainfall, pesticide usage, and temperature.
- Predicts expected crop yield for each model.
- Calculates model performance metrics on the provided dataset.
- Generates a basic prediction graph saved in `static/graph.png`.

## Files included

- `app.py` - Flask application and model inference logic.
- `crop_yield_prediction.py` - training and evaluation script for the crop yield models.
- `yield_df.csv` - dataset used for prediction and metric calculation.
- `linear_model.pkl`, `decision_tree_model.pkl`, `random_forest_model.pkl` - saved model files.
- `feature_columns.pkl` - saved feature columns used to align input data.
- `templates/index.html` - web interface template.
- `requirements.txt` - Python package dependencies.

## Requirements

- Python 3.11+ recommended
- Flask
- pandas
- scikit-learn
- matplotlib
- joblib

## Setup

1. Create and activate a Python virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the app

```bash
python app.py
```

Then open `http://127.0.0.1:5000` in a browser.

## Notes

- This project uses pre-trained models and assumes the provided `.pkl` files are compatible with the dataset.
- The web app computes metrics on the full dataset loaded from `yield_df.csv`.
- The app is intended for demonstration and prototyping rather than production deployment.

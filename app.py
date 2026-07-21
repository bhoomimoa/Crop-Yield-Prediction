from flask import Flask, render_template, request
import pandas as pd
import matplotlib.pyplot as plt
import os
import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

app = Flask(__name__)

# Load models
linear_model = joblib.load("linear_model.pkl")
decision_tree_model = joblib.load("decision_tree_model.pkl")
random_forest_model = joblib.load("random_forest_model.pkl")

# Load training feature columns
feature_columns = joblib.load("feature_columns.pkl")

df = pd.read_csv("yield_df.csv")

countries = sorted(df["Area"].unique())
crops = sorted(df["Item"].unique())
years = list(range(1990, 2035))


def preprocess_input(year, area, item, rainfall, pesticides, temp):

    input_df = pd.DataFrame([[year, area, item, rainfall, pesticides, temp]],
                            columns=['Year', 'Area', 'Item',
                                     'average_rain_fall_mm_per_year',
                                     'pesticides_tonnes', 'avg_temp'])

    input_df = pd.get_dummies(input_df)

    for col in feature_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[feature_columns]

    return input_df


# UPDATED FUNCTION (prediction + metrics)
def predict_models(input_df):

    # Predictions
    linear_pred = round(linear_model.predict(input_df)[0], 2)
    dt_pred = round(decision_tree_model.predict(input_df)[0], 2)
    rf_pred = round(random_forest_model.predict(input_df)[0], 2)

    # Full dataset for metrics
    X = pd.get_dummies(df[['Year','Area','Item',
                           'average_rain_fall_mm_per_year',
                           'pesticides_tonnes',
                           'avg_temp']])

    X = X.reindex(columns=feature_columns, fill_value=0)
    y = df['hg/ha_yield']

    # Linear Regression metrics
    y_lr = linear_model.predict(X)
    lr_mae = round(mean_absolute_error(y, y_lr), 2)
    lr_mse = round(mean_squared_error(y, y_lr), 2)
    lr_rmse = round(np.sqrt(lr_mse), 2)
    lr_r2 = round(r2_score(y, y_lr), 4)

    # Decision Tree metrics
    y_dt = decision_tree_model.predict(X)
    dt_mae = round(mean_absolute_error(y, y_dt), 2)
    dt_mse = round(mean_squared_error(y, y_dt), 2)
    dt_rmse = round(np.sqrt(dt_mse), 2)
    dt_r2 = round(r2_score(y, y_dt), 4)

    # Random Forest metrics
    y_rf = random_forest_model.predict(X)
    rf_mae = round(mean_absolute_error(y, y_rf), 2)
    rf_mse = round(mean_squared_error(y, y_rf), 2)
    rf_rmse = round(np.sqrt(rf_mse), 2)
    rf_r2 = round(r2_score(y, y_rf), 4)

    return (linear_pred, dt_pred, rf_pred,
            lr_mae, lr_mse, lr_rmse, lr_r2,
            dt_mae, dt_mse, dt_rmse, dt_r2,
            rf_mae, rf_mse, rf_rmse, rf_r2)

def generate_graph():

     X = pd.get_dummies(df[['Year','Area','Item',
                           'average_rain_fall_mm_per_year',
                           'pesticides_tonnes',
                           'avg_temp']])

     X = X.reindex(columns=feature_columns, fill_value=0)
     y = df['hg/ha_yield']

     # Take only 50 rows
     X_sample = X.iloc[:50]
     y_sample = y.iloc[:50]

     # Predict using Linear Regression
     y_pred = linear_model.predict(X_sample)

     # Plot
     plt.figure(figsize=(6,5))
     plt.scatter(y_sample, y_pred)

     plt.plot([y_sample.min(), y_sample.max()],
              [y_sample.min(), y_sample.max()],
              'r--')

     plt.xlabel("Observed Yield")
     plt.ylabel("Predicted Yield")
     plt.title("Linear Regression Graph")

     # Save image in static folder
     plt.savefig("static/graph.png")
     plt.close()  
 




@app.route('/', methods=['GET', 'POST'])
def index():

    linear_pred_val = None
    dt_pred_val = None
    rf_pred_val = None

    # metrics variables
    lr_mae = lr_mse = lr_rmse = lr_r2 = None
    dt_mae = dt_mse = dt_rmse = dt_r2 = None
    rf_mae = rf_mse = rf_rmse = rf_r2 = None

    selected_country = None
    selected_crop = None
    selected_year = None

    if request.method == 'POST':

        year = int(request.form['year'])
        area = request.form['country']
        item = request.form['crop_name']
        rainfall = float(request.form['rainfall'])
        pesticides = float(request.form['pesticides'])
        temp = float(request.form['temp'])

        selected_country = area
        selected_crop = item
        selected_year = year

        input_df = preprocess_input(year, area, item, rainfall, pesticides, temp)

        (linear_pred_val, dt_pred_val, rf_pred_val,
         lr_mae, lr_mse, lr_rmse, lr_r2,
         dt_mae, dt_mse, dt_rmse, dt_r2,
         rf_mae, rf_mse, rf_rmse, rf_r2) = predict_models(input_df)
        
        generate_graph()

    return render_template(
        'index.html',
        countries=countries,
        crops=crops,
        years=years,

        linear_pred=linear_pred_val,
        dt_pred=dt_pred_val,
        rf_pred=rf_pred_val,

        lr_mae=lr_mae, lr_mse=lr_mse, lr_rmse=lr_rmse, lr_r2=lr_r2,
        dt_mae=dt_mae, dt_mse=dt_mse, dt_rmse=dt_rmse, dt_r2=dt_r2,
        rf_mae=rf_mae, rf_mse=rf_mse, rf_rmse=rf_rmse, rf_r2=rf_r2,

        selected_country=selected_country,
        selected_crop=selected_crop,
        selected_year=selected_year
    )


if __name__ == '__main__':
    app.run(debug=True)
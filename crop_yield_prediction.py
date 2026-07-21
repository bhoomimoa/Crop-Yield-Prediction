# crop_yield_prediction.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression 
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

def train_and_predict(df):

    # One-hot encoding
    categorical_cols = ['Area', 'Item']

    x = pd.get_dummies(
        df[['Year','Area','Item',
            'average_rain_fall_mm_per_year',
            'pesticides_tonnes',
            'avg_temp']],
        columns=categorical_cols
    )

    y = df['hg/ha_yield']

    # Train test split
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    print("Training data:", x_train.shape)
    print("Testing data:", x_test.shape)

    # Models
    model = LinearRegression()
    dt_model = DecisionTreeRegressor(random_state=42)
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)

    # Training
    model.fit(x_train, y_train)
    dt_model.fit(x_train, y_train)
    rf_model.fit(x_train, y_train)

    # -----------------
    # Linear Regression Metrics
    # -----------------
    print("\nLinear Regression:")
    y_pred_lr = model.predict(x_test)
    print("MAE:", mean_absolute_error(y_test, y_pred_lr))
    print("MSE:", mean_squared_error(y_test, y_pred_lr))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_lr)))
    print("R2 Score:", r2_score(y_test, y_pred_lr))

    # -----------------
    # Decision Tree Metrics
    # -----------------
    print("\nDecision Tree:")
    y_pred_dt = dt_model.predict(x_test)
    print("MAE:", mean_absolute_error(y_test, y_pred_dt))
    print("MSE:", mean_squared_error(y_test, y_pred_dt))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_dt)))
    print("R2 Score:", r2_score(y_test, y_pred_dt))

    # -----------------
    # Random Forest Metrics
    # -----------------
    print("\nRandom Forest:")
    y_pred_rf = rf_model.predict(x_test)
    print("MAE:", mean_absolute_error(y_test, y_pred_rf))
    print("MSE:", mean_squared_error(y_test, y_pred_rf))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_rf)))
    print("R2 Score:", r2_score(y_test, y_pred_rf))

    # -----------------
    # GRAPH (Linear Regression - 50 rows)
    # -----------------
    obs_yields = y_test[:50].values
    input_features_50 = x_test[:50]
    pred_yields = model.predict(input_features_50)

    plt.figure(figsize=(8,6))

    plt.scatter(obs_yields, pred_yields, color='blue', label='Predicted vs Observed')

    plt.plot([obs_yields.min(), obs_yields.max()],
             [obs_yields.min(), obs_yields.max()],
             'r--', lw=2, label='Perfect Prediction')

    plt.xlabel('Observed Crop Yield (hg/ha)')
    plt.ylabel('Predicted Crop Yield (hg/ha)')
    plt.title('Linear Regression: Observed vs Predicted Crop Yield')

    # Fix label cutting
    plt.subplots_adjust(left=0.2)

    plt.legend()
    plt.grid(True)

    plt.savefig("static/graph.png")
    plt.close()

    return model, dt_model, rf_model, x.columns


# -------------------------------
# MAIN
# -------------------------------
if __name__ == "__main__":

    df = pd.read_csv("yield_df.csv")

    model, dt_model, rf_model, feature_columns = train_and_predict(df)

    # Save models
    joblib.dump(model, "linear_model.pkl")
    joblib.dump(dt_model, "decision_tree_model.pkl")
    joblib.dump(rf_model, "random_forest_model.pkl")

    # Save feature columns
    joblib.dump(feature_columns, "feature_columns.pkl")

    print("\n✅ Models and feature columns saved successfully!")
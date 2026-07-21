import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score 

df = pd.read_csv("cgpa_package_data.csv")

# print(df.head())

plt.scatter(df['CGPA'], df['Package_LPA'])
plt.xlabel('cgpa')
plt.ylabel('package(in lpa)')

x = df.iloc[:,0:1]
y = df.iloc[:,-1]

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size = 0.2, random_state = 2)
lr = LinearRegression()

lr = lr.fit(x_train, y_train)

plt.scatter(df['CGPA'], df['Package_LPA'])
plt.plot(x_train, lr.predict(x_train), color = 'red')
plt.xlabel('cgpa')
plt.ylabel('package(in lpa)')
# plt.show()

y_pred = lr.predict(x_test)

print("MAE", mean_absolute_error(y_test, y_pred))
print("MSE", mean_squared_error(y_test, y_pred))
print("RMSE", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2score", r2_score(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print(1- ((1-r2)*20-1) / (40-1-1))











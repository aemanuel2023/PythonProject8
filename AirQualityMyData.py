"""This project was obtained from GeeksforGeeks, and code, data set and
comments are obtained therefrom. This project was created
for practice and comprehension purposes only. All code was obtained from the
project site, and is not claimed as my work. Only modifications are
original code.
"""


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
import sklearn as sk
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

#using dataset with pollution levels and corresponding AQI (Air Quality Index) values
"""pandas creates a dataframe for data manipulation and analysis in the 
python IDE without altering the data too much"""
data = pd.read_csv('AQI-2025-dataset.csv')
print(data.head(), "\n")

#drop any missing values, rename columns and check datatypes
"""the col.strip().lower() changes the column names from upper case
to lowercase"""
data = data.dropna()
data.columns = [col.strip().lower() for col in data.columns]
print(data.head(), "\n")

"""the sns.pairplot plots each column against all the other 
columns, for a total of 49 charts
seaborn creates statistical graphics"""
sns.pairplot(data)
plt.show()

"""data.corr() is a method in pandas library used to 
calculate the pairwise correlation of all columns in a 
DataFrame; it returns a correlation matrix, a table
showing the correlation coefficient between each pair of 
numerical columns in the DataFrame (The correlation
 coefficient measures the strength and direction of 
 a linear relationship (how closely data points fit a line))
"""
corr = data.corr()
print("This is the correlation coefficient:\n", corr)
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.show()

"""
Choose relevant features for training
"""
X = data[['pm2.5 aqi value', 'so2 aqi value', 'co aqi value', 'no2 aqi value', 'o3 aqi value', 'pm10 aqi value']]
y = data['aqi value']
print("This is X:\n", X.head())
print("This is y:\n", y.head(), "\n")

"""
Train-Test Split
"""
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

"""
Model Training (Random Forest)
"""
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("This is model.score:\n", model.score(X_train, y_train), "\n")

"""
Model Evaluation
"""
y_pred = model.predict(X_test)

print("This is y_pred:\n", y_pred)
print("This is y_test:\n", y_test, "\n")

print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("Root Mean Squared Error:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))


"""
Plotting Results
"""
plt.figure(figsize=(10, 6))
plt.plot(y_test.values, label='Actual AQI')
plt.plot(y_pred, label='Predicted AQI', alpha=0.7)
plt.title('Actual vs Predicted AQI')
plt.legend()
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(y_test.values, label='Actual AQI')
#plt.plot(y_pred, label='Predicted AQI', alpha=0.7)
plt.title('Actual AQI')
plt.legend()
plt.show()

plt.figure(figsize=(10, 6))
#plt.plot(y_test.values, label='Actual AQI')
plt.plot(y_pred, label='Predicted AQI', color='orange')
plt.title('Predicted AQI')
plt.legend()
plt.show()

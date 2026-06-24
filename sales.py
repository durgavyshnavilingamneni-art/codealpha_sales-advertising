import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Sample Dataset
data = {
    'Advertising_Spend': [1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500],
    'Sales': [12000, 15000, 18000, 22000, 25000, 28000, 32000, 35000]
}

df = pd.DataFrame(data)

# Features and Target
X = df[['Advertising_Spend']]
y = df['Sales']

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Predict Future Sales
future_ad_spend = [[5000]]
predicted_sales = model.predict(future_ad_spend)

print("\nPredicted Sales for Advertising Spend 5000:")
print(predicted_sales[0])

# Visualization
plt.scatter(df['Advertising_Spend'], df['Sales'])
plt.plot(df['Advertising_Spend'], model.predict(X))
plt.title("Sales Prediction using Linear Regression")
plt.xlabel("Advertising Spend")
plt.ylabel("Sales")
plt.show()
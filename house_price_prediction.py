import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

data = pd.read_csv('house_prices.csv')
X = data[['SquareFeet', 'Bedrooms', 'Bathrooms']]
y = data['Price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Predicted Prices:", y_pred)
print("Actual Prices:", list(y_test))
print("\nModel Coefficients:", model.coef_)
print("Model Intercept:", model.intercept_)
print("Model Accuracy (R^2 score):", model.score(X_test, y_test))


plt.scatter(y_test, y_pred, color='blue')
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.show()

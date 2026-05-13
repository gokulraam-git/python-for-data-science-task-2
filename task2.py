import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv("house_data.csv")

X = df[["Area"]]
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)

print("Model Accuracy:", r2)

new_data = pd.DataFrame([[1700]], columns=["Area"])
new_price = model.predict(new_data)
print("Predicted Price for 1700 sqft:", new_price[0])

plt.scatter(X, y)
plt.plot(X, model.predict(X), color='red')

plt.xlabel("Area")
plt.ylabel("Price")
plt.title("House Price Prediction")

plt.show()
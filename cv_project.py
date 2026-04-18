import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.pyplot as plt

df = pd.read_csv("data.csv")

print("Dataset Preview:")
print(df.head())

X = df[["Hours"]]
y = df["Marks"]


model = LinearRegression()
model.fit(X, y)

y_pred = model.predict(X)


r2 = r2_score(y, y_pred)
mae = mean_absolute_error(y, y_pred)

print(f"\nModel Performance:")
print(f"R2 Score: {r2:.2f}")
print(f"Mean Absolute Error: {mae:.2f}")

try:
    hours = float(input("\nEnter study hours: "))
    pred = model.predict([[hours]])
    print(f"Predicted Marks: {pred[0]:.2f}")
except:
    print("Invalid input!")

plt.scatter(X, y, label="Actual Data")
plt.plot(X, y_pred, label="Regression Line")
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Student Performance Prediction")
plt.legend()
plt.show()
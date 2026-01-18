import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# ==== FiXED PATH (MOST IMPORTANT) ====
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(BASE_DIR, "data.csv")

print("CSV PATH", csv_path)

# load data
data = pd.read_csv(csv_path) 

x = data[['Day']]
y = data['Price']

# Train model
model = LinearRegression()
model.fit(x, y)

# Predict next day price
next_day = [[11]]
predicted_price = model.predict(next_day)

print("Predicted Stock Price for Day 11:",
predicted_price[0])

# Visualization
plt.scatter(x, y, color='blue')
plt.plot(x, model.predict(x), color='red')
plt.xlabel("Day")
plt.ylabel("Stock price")
plt.title("Stock Price Prediction using Linear Regression")
plt.show()
      


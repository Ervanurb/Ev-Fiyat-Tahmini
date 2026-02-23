import joblib
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
import numpy as np
from data.load_data import load_data

X, y = load_data()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = joblib.load("model.pkl")

pred = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, pred))

print("RMSE:", rmse)

import matplotlib.pyplot as plt

plt.figure()
plt.scatter(y_test, pred)
plt.xlabel("Gerçek Değer")
plt.ylabel("Tahmin")
plt.title("Gerçek vs Tahmin")

plt.show()
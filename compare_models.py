from data.load_data import load_data
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import numpy as np
import matplotlib.pyplot as plt

# veri yükle
X, y = load_data()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Linear Regression Pipeline

linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

linear_pipeline.fit(X_train, y_train)

pred_linear = linear_pipeline.predict(X_test)

rmse_linear = np.sqrt(mean_squared_error(y_test, pred_linear))



# Random Forest Pipeline

rf_pipeline = Pipeline([
    ("scaler", StandardScaler()),  # RandomForest için şart değil ama pipeline standardı için ekliyoruz
    ("model", RandomForestRegressor(n_estimators=100, random_state=42))
])

rf_pipeline.fit(X_train, y_train)

pred_rf = rf_pipeline.predict(X_test)

rmse_rf = np.sqrt(mean_squared_error(y_test, pred_rf))


print("Linear RMSE:", rmse_linear)
print("Random Forest RMSE:", rmse_rf)



# Grafik karşılaştırma

models = ["Linear", "Random Forest"]
scores = [rmse_linear, rmse_rf]

plt.figure()
plt.bar(models, scores)
plt.ylabel("RMSE (düşük daha iyi)")
plt.title("Model Comparison")
plt.show()
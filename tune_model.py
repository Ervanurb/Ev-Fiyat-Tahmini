from data.load_data import load_data
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import pandas as pd


# veri yükle
X, y = load_data()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestRegressor(random_state=42))
])

# parametre arama alanı
param_grid = {
    "model__n_estimators": [50, 100, 200],
    "model__max_depth": [None, 5, 10],
    "model__min_samples_split": [2, 5]
}

grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=3,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("En iyi parametreler:")
print(grid_search.best_params_)

print("\nEn iyi skor:")
print(-grid_search.best_score_)



# GridSearch sonuçlarını dataframe yap
results = pd.DataFrame(grid_search.cv_results_)

# Parametre ve skorları seç
scores = -results["mean_test_score"]
estimators = results["param_model__n_estimators"]

plt.figure()
plt.scatter(estimators, scores)

plt.xlabel("n_estimators")
plt.ylabel("RMSE")
plt.title("n_estimators vs RMSE")

plt.show()


# Feature Importance

best_model = grid_search.best_estimator_

# pipeline içinden modeli al
rf_model = best_model.named_steps["model"]

importances = rf_model.feature_importances_

feature_names = X.columns

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
})

importance_df = importance_df.sort_values(by="importance", ascending=False)

print("\nFeature Importance:")
print(importance_df)

plt.figure()
plt.bar(importance_df["feature"], importance_df["importance"])

plt.xticks(rotation=45)
plt.xlabel("Feature")
plt.ylabel("Importance")
plt.title("Feature Importance")

plt.show()
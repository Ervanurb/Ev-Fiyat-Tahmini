from sklearn.model_selection import train_test_split
from data.load_data import load_data
from pipeline.build_pipeline import build_pipeline
import joblib

X, y = load_data()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

pipeline = build_pipeline()

pipeline.fit(X_train, y_train)

joblib.dump(pipeline, "model.pkl")

print("Model kaydedildi.")
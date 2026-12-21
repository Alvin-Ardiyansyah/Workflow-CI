import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import mlflow
import os
import argparse

def load_data(data_dir):
    train_df = pd.read_csv(os.path.join(data_dir, "train_preprocessing.csv"))
    test_df = pd.read_csv(os.path.join(data_dir, "test_preprocessing.csv"))

    X_train = train_df.drop(columns=["Exam_Score"])
    y_train = train_df["Exam_Score"]
    X_test = test_df.drop(columns=["Exam_Score"])
    y_test = test_df["Exam_Score"]
    return X_train, X_test, y_train, y_test

def run_model():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=20)
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))

    X_train, X_test, y_train, y_test = load_data(base_dir)

    mlflow.sklearn.autolog()

    with mlflow.start_run():
        model = RandomForestRegressor(n_estimators=args.n_estimators,
                                      max_depth=args.max_depth,
                                      random_state=42)
        model.fit(X_train, y_train)
        score = model.score(X_test, y_test)
        mlflow.log_metric("r2_score_test", score)
        print(f"R2 Score (Test): {score:.2f}")

if __name__ == "__main__":
    run_model()
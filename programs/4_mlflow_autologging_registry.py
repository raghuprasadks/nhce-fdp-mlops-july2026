import mlflow
import mlflow.sklearn
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


if __name__ == "__main__":
    mlflow.set_experiment("linear_regression_autologging")
    mlflow.sklearn.autolog()

    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    with mlflow.start_run() as run:
        model = LinearRegression()
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        score = model.score(X_test, y_test)

        model_name = "diabetes-linear-regression"
        mlflow.sklearn.log_model(sk_model=model, artifact_path="model")

        result = mlflow.register_model(
            model_uri=f"runs:/{run.info.run_id}/model",
            name=model_name,
        )

        print("MLflow autologging + model registry demo")
        print("======================================")
        print(f"Run ID: {run.info.run_id}")
        print(f"Registered Model Version: {result.version}")
        print(f"Model Name: {model_name}")
        print(f"Test Score: {score:.4f}")

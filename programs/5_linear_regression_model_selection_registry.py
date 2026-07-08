import mlflow
import mlflow.sklearn
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


if __name__ == "__main__":
    mlflow.set_experiment("linear_regression_model_selection")
    mlflow.sklearn.autolog()

    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "linear_regression": LinearRegression(),
        "ridge_alpha_1": Ridge(alpha=1.0),
        "ridge_alpha_10": Ridge(alpha=10.0),
        "lasso_alpha_0_1": Lasso(alpha=0.1),
        "lasso_alpha_1": Lasso(alpha=1.0),
    }

    best_model_name = None
    best_score = float("-inf")
    best_model = None

    for name, model in models.items():
        with mlflow.start_run(run_name=name) as run:
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            mse = mean_squared_error(y_test, predictions)
            r2 = r2_score(y_test, predictions)

            mlflow.log_param("model_name", name)
            mlflow.log_metric("mse", mse)
            mlflow.log_metric("r2_score", r2)
            mlflow.sklearn.log_model(model, artifact_path="model")

            if r2 > best_score:
                best_score = r2
                best_model_name = name
                best_model = model

    if best_model is not None:
        with mlflow.start_run(run_name=f"best_{best_model_name}") as run:
            mlflow.log_param("best_model", best_model_name)
            mlflow.log_metric("best_r2_score", best_score)
            mlflow.sklearn.log_model(best_model, artifact_path="best_model")

            result = mlflow.register_model(
                model_uri=f"runs:/{run.info.run_id}/best_model",
                name="diabetes-best-linear-regression",
            )

            print("Best model selection completed")
            print("==============================")
            print(f"Best model: {best_model_name}")
            print(f"Best R^2: {best_score:.4f}")
            print(f"Registered model version: {result.version}")

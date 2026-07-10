import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.datasets import fetch_california_housing, load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_regression_dataset():
    """Load a public regression dataset, preferring Boston if available."""
    try:
        from sklearn.datasets import load_boston

        data = load_boston()
        X = pd.DataFrame(data.data, columns=data.feature_names)
        y = data.target
        return X, y, "boston"
    except Exception:
        data = fetch_california_housing(as_frame=True)
        X = data.data
        y = data.target
        return X, y, "california_housing"


def build_models():
    return {
        "linear_regression": Pipeline(
            [("scaler", StandardScaler()), ("model", LinearRegression())]
        ),
        "ridge": Pipeline(
            [("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]
        ),
        "lasso": Pipeline(
            [("scaler", StandardScaler()), ("model", Lasso(alpha=0.01))]
        ),
        "elastic_net": Pipeline(
            [("scaler", StandardScaler()), ("model", ElasticNet(alpha=0.01, l1_ratio=0.5))]
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
    }


if __name__ == "__main__":
    mlflow.set_experiment("end_to_end_mlflow_regression_demo")

    X, y, dataset_name = load_regression_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = build_models()
    best_model_name = None
    best_model = None
    best_metrics = None

    for model_name, model in models.items():
        with mlflow.start_run(run_name=model_name) as run:
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

            mse = mean_squared_error(y_test, predictions)
            rmse = mse ** 0.5
            mae = mean_absolute_error(y_test, predictions)
            r2 = r2_score(y_test, predictions)

            mlflow.log_param("dataset", dataset_name)
            mlflow.log_param("test_size", 0.2)
            mlflow.log_param("random_state", 42)
            mlflow.log_param("model_name", model_name)
            mlflow.log_metric("mse", mse)
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("mae", mae)
            mlflow.log_metric("r2_score", r2)
            mlflow.sklearn.log_model(model, artifact_path="model")

            print(f"{model_name}: R^2={r2:.4f}, RMSE={rmse:.4f}")

            if best_metrics is None or r2 > best_metrics["r2"]:
                best_model_name = model_name
                best_model = model
                best_metrics = {"r2": r2, "rmse": rmse, "mse": mse, "mae": mae}

    if best_model is not None:
        registry_name = f"{dataset_name}-regression-best-model"
        with mlflow.start_run(run_name=f"best_{best_model_name}") as run:
            mlflow.log_param("best_model", best_model_name)
            mlflow.log_param("dataset", dataset_name)
            mlflow.log_metric("best_r2_score", best_metrics["r2"])
            mlflow.log_metric("best_rmse", best_metrics["rmse"])
            mlflow.log_metric("best_mse", best_metrics["mse"])
            mlflow.log_metric("best_mae", best_metrics["mae"])
            mlflow.sklearn.log_model(best_model, artifact_path="best_model")

            registered_model = mlflow.register_model(
                model_uri=f"runs:/{run.info.run_id}/best_model",
                name=registry_name,
            )

            print("\nBest model selection completed")
            print("==============================")
            print(f"Best model: {best_model_name}")
            print(f"Best R^2: {best_metrics['r2']:.4f}")
            print(f"Registered model name: {registry_name}")
            print(f"Registered model version: {registered_model.version}")

            sample_row = X_test.iloc[[0]]
            loaded_model = mlflow.pyfunc.load_model(
                model_uri=f"models:/{registry_name}/{registered_model.version}"
            )
            prediction = loaded_model.predict(sample_row)
            print(f"Sample prediction: {prediction[0]:.4f}")

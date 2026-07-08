import mlflow
import pandas as pd
from mlflow.pyfunc import load_model


if __name__ == "__main__":
    model_name = "diabetes-linear-regression"
    model_version = 1

    model_uri = f"models:/{model_name}/{model_version}"
    model = mlflow.pyfunc.load_model(model_uri)

    sample_input = pd.DataFrame(
        [[0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14]],
        columns=[
            "age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"
        ],
    )

    prediction = model.predict(sample_input)

    print("Prediction from registered model")
    print("===============================")
    print(prediction)

import pandas as pd
import os
from spark_jobs.generate_features import SparkJob
from models.ts_model import SimpleModel
from utils.metrics import metrics
from spark_jobs.config import OUTPUT_PATH

os.getenv("PYSPARK_PYTHON")
os.getenv("PYTSPARK_DRIVER_PYTHON")

spark = SparkJob()
ts_model = SimpleModel()

def main():
    """Основная функция для запуска pipeline"""
    try:
        spark.run_job()

        df_with_features = pd.read_parquet(OUTPUT_PATH)

        X_train, y_train, X_test, y_test, categorical_fts = ts_model.split_train_test(df_with_features)

        ts_model.train(X_train, y_train, categorical_fts)

        prediction = ts_model.predict(X_test)

        mape, mae, rmse = metrics(y_test, prediction)
        print(f"MAPE: {mape:.3f}, MAE: {mae:.3f}, RMSE: {rmse:.3f}")

        prediction.to_csv("../data/result/prediction.csv", index=False)

        return prediction

    except Exception as e:
        print(f"Ошибка при запуске pipeline: {e}")
        raise

if __name__ == "__main__":
    main()
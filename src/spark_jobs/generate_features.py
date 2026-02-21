import pyspark.sql.functions as F
from pyspark.sql import SparkSession, Window
from spark_jobs.config import RAW_DATA_PATH, OUTPUT_PATH


class SparkJob:
    def __init__(self):
        self.app_name = "generate_features"
        self.raw_data_path = RAW_DATA_PATH
        self.output_path = OUTPUT_PATH
    
    def _init_spark(self) -> None:
        """Инициализация Spark"""
        spark = (
            SparkSession.builder
            .config("spark.sql.parquet.binaryAsString", "true")
            .master("local[*]")
            .appName(self.app_name)
            .getOrCreate()
        )
        
        print("Spark успешно инициализирован...")
        
        return spark
        
    def _generate_features(self, df):
        """Генерация фичей"""
        base_window = Window.partitionBy("id").orderBy("ds")
        
        for lag in [1, 2, 3, 4, 7]:
            df = df.withColumn(f"lag_{lag}", F.lag("y", lag).over(base_window))
            
        df = df.withColumn("diff_1", F.col("y") - F.lag("y", 1).over(base_window))
        df = df.withColumn("diff_2", F.col("y") - F.lag("y", 2).over(base_window))
        df = df.withColumn("diff_3", F.col("y") - F.lag("y", 3).over(base_window))

        window_7 = base_window.rowsBetween(-6, 0)
        window_14 = base_window.rowsBetween(-13, 0)

        df = df.withColumn("mavg_7", F.avg("y").over(window_7))
        df = df.withColumn("mavg_14", F.avg("y").over(window_14))
        df = df.withColumn("rolling_std_7", F.stddev("y").over(window_7))
        df = df.withColumn("rolling_max_7", F.max("y").over(window_7))
        df = df.withColumn("rolling_min_7", F.min("y").over(window_7))

        df = df.withColumn("month", F.month("ds"))
        df = df.withColumn("day_of_week", F.dayofweek("ds"))
        df = df.withColumn("day_of_month", F.dayofmonth("ds"))

        feature_cols = [c for c in df.columns if c not in ["id", "ds", "y"]]
        df = df.fillna(0, subset=feature_cols)

        return df
    
    def run_job(self):
        """Метод для запуска Spark job"""
        spark = self._init_spark()
        
        df = spark.read.parquet(self.raw_data_path)
        
        df_features = self._generate_features(df)
        
        df_features.write.mode("overwrite").parquet(self.output_path)
        
        print(f"Фичи успешно расчитаны и сохранены в {self.output_path}")
        
        spark.stop()
        
        return df_features
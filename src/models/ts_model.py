from lightgbm import LGBMRegressor
from utils.config import config

class SimpleModel:
    def __init__(self):
        self.config = config
        self.model = LGBMRegressor(**config)
        self.horizon = 14
        self.eval_metric = "rmse"
    
    def split_train_test(self, df):
        """Разделение данных на тренировочную\тестовую выборки"""
        df = df.sort_values(["id", "ds"])
        
        train = df.iloc[:-self.horizon]
        test = df.iloc[-self.horizon:]

        feature_cols = [c for c in df.columns if c not in ["id", "ds", "y"]]

        categorical_fts = [c for c in feature_cols if c in ["month", "day_of_week", "day_of_month"]]

        X_train = train[feature_cols]
        y_train = train["y"]

        X_test = test[feature_cols]
        y_test = test["y"]

        return X_train, y_train, X_test, y_test, categorical_fts
    
    def train(self, X_train, y_train, categorical_fts):
        """Обучение модели"""
        self.model.fit(
            X_train, y_train,
            eval_metric=self.eval_metric,
            categorical_feature=categorical_fts
        )
        return "Модель успешно обучена!"
    
    def predict(self, X_test):
        """Прогноз"""
        prediction = self.model.predict(X_test)
        return prediction
    
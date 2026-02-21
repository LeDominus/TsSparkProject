from sklearn.metrics import mean_absolute_percentage_error, mean_absolute_error, root_mean_squared_error

def metrics(y_test, y_pred):
    """Расчёт стандартных метрик для оценки качества прогноза"""
    mape = mean_absolute_percentage_error(y_test, y_pred) * 100
    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    
    return mape, mae, rmse
# Created by: Kevin Khuu
# Description: Computes the mean absolute error (MAE) and root mean squared error (RMSE)
# of a model's predictions.

from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# Returns the MAE and RMSE of the predictions
def eval_model(target, prediction):
    mae = mean_absolute_error(target, prediction)
    rmse = np.sqrt(mean_squared_error(target, prediction))
    return mae, rmse

# Created by: Awrron Kavian
# Contributors: Kevin Khuu (model function, test-set predictions); Ana West (day-ahead version)
# Description: Naive baseline that predicts each 15-minute count as the count from the
# same interval on the previous day.

def model_naive_benchmark(X_valid, X_test):
    # Use the previous day's 32 volumes to predict the next day's volumes
    volume_features = [f"previous_volume_{i}" for i in range(32)]

    # Predictions for the validation and test sets
    y_valid = X_valid[volume_features].to_numpy()
    y_test = X_test[volume_features].to_numpy()

    return y_valid, y_test

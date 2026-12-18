# Created by: Kevin Khuu
# Contributors: Awrron Kavian (feature scaling pipeline and documentation)
# Description: Ridge (L2-regularized) linear regression, with alpha chosen by the lowest
# validation MAE.

from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.evaluate import eval_model


def model_l2_ridge(alpha, X_valid, X_train, y_train, X_test=None):
    """
    Ridge (L2-regularized) linear regression.

    Preprocessing:
        StandardScaler on features, fit on X_train only (inside the pipeline).
        Scaling matters here because the L2 penalty is applied equally to all
        coefficients, so features need to be on the same scale.

    Parameters:
        alpha:   Ridge regularization strength. Larger = stronger shrinkage.
        X_valid: Validation features to predict.
        X_train: Training features.
        y_train: Training target.
        X_test:  Test features to predict (optional; None during tuning).

    Returns:
        Predictions for X_valid and X_test (numpy arrays; None for X_test if not given).
    """

    l2_model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    l2_model.fit(X_train, y_train)

    y_valid = l2_model.predict(X_valid)
    y_test = l2_model.predict(X_test) if X_test is not None else None

    return y_valid, y_test

def tune_l2_alpha(X_train, X_valid, y_train, y_valid):
    best_alpha, best_mae = None, float("inf") # set best_mae to infinity to start. first iteration of loop will automatically be the best_mae
    for alpha in [0.01, 0.1, 1, 10, 100, 1000, 10000]:
        y_pred, _ = model_l2_ridge(alpha, X_valid, X_train, y_train)
        mae, _ = eval_model(y_valid, y_pred)
        if mae < best_mae:
            best_alpha, best_mae = alpha, mae

    print(f"Best alpha: {best_alpha}")
    print(f"Best MAE: {best_mae}")

    return best_alpha

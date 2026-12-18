# Created by: Kevin Khuu
# Contributors: Awrron Kavian (grid search tuning and documentation); Ana West (day-ahead update, fixed seed)
# Description: Decision tree regressor tuned with a 5-fold cross-validated grid search over
# 864 settings.

from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GridSearchCV

def model_decision_tree(X_valid, X_train, y_train, X_test):
    """Decision tree regressor tuned with grid search.

    Tuning procedure:
        GridSearchCV, 5-fold cross-validation on the training set only
        (X_valid and X_test are never used for selection). Minimizes mean squared error.
        The best configuration is refit on all of X_train.

    Search grid (864 candidates, 4320 fits):
        max_depth: [3, 5, 7, 10, 15, None] - Max tree depth; None = unlimited
        min_samples_split: [2, 5, 10, 20] - Minimum samples required to split node
        min_samples_leaf: [1, 2, 5, 10] - Minimum samples required per leaf node (smooths our predictions)
        max_features: [None, "sqrt", 0.5] - Number of features to consider when looking for best split
        ccp_alpha: [0.0, 0.001, 0.01] - Complexity parameter for Minimal Cost-Complexity Pruning (MCCP)

    Fixed settings: random_state=42, cv=5, scoring='neg_mean_squared_error'

    Returns:
        Predictions on the validation set (X_valid) and the test set (X_test).
    """

    param_grid = {
        'max_depth': [3, 5, 7, 10, 15, None],
        'min_samples_split': [2, 5, 10, 20],
        'min_samples_leaf': [1, 2, 5, 10],
        'max_features': [None, "sqrt", 0.5],
        'ccp_alpha': [0.0, 0.001, 0.01]
    }

    search = GridSearchCV(
        DecisionTreeRegressor(random_state=42),
        param_grid,
        cv=5,
        scoring='neg_mean_squared_error',
        n_jobs=-1)

    search.fit(X_train, y_train)

    # best_score_ is the negative mean squared error, so convert it to RMSE
    print(f"Best parameters: {search.best_params_}")
    print(f"CV RMSE: {(-search.best_score_) ** 0.5:.4f}")

    y_valid = search.predict(X_valid)
    y_test = search.predict(X_test)
    return y_valid, y_test

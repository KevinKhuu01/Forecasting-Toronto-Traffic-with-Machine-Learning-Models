# Created by: Awrron Kavian
# Contributors: Kevin Khuu (model function, test-set predictions); Ana West (day-ahead update)
# Description: Linear regression model. It has no hyperparameters to tune.

from sklearn.linear_model import LinearRegression

def model_linear_regression(X_valid, X_train, y_train, X_test):
    linear_model = LinearRegression()
    linear_model.fit(X_train, y_train)

    y_valid = linear_model.predict(X_valid)
    y_test = linear_model.predict(X_test)

    return y_valid, y_test

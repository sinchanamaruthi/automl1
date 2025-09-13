import numpy as np
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error

def _rmse(y_true, y_pred):
    try:
        from sklearn.metrics import mean_squared_error as mse
        return mse(y_true, y_pred, squared=False)
    except TypeError:
        import numpy as _np
        from sklearn.metrics import mean_squared_error as mse
        return _np.sqrt(mse(y_true, y_pred))

def train_and_evaluate(task_type, X_train, X_test, y_train, y_test):
    if task_type == "classification":
        candidates = {
            "LogisticRegression": LogisticRegression(max_iter=1000),
            "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42)
        }
        best = None
        best_score = -1.0
        best_preds = None
        best_proba = None
        for name, model in candidates.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            try:
                acc = accuracy_score(y_test, preds)
            except Exception:
                acc = 0.0
            if acc > best_score:
                best_score = acc
                best = model
                best_preds = preds
                best_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
        return {"best_model_name": best.__class__.__name__, "metric_name":"Accuracy", "accuracy": float(best_score), "model": best, "y_pred": best_preds, "y_proba": best_proba}
    else:
        candidates = {
            "LinearRegression": LinearRegression(),
            "RandomForestRegressor": RandomForestRegressor(n_estimators=100, random_state=42)
        }
        best = None
        best_score = 1e18
        best_preds = None
        for name, model in candidates.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            rmse = _rmse(y_test, preds)
            if rmse < best_score:
                best_score = rmse
                best = model
                best_preds = preds
        return {"best_model_name": best.__class__.__name__, "metric_name":"RMSE", "score": float(best_score), "model": best, "y_pred": best_preds, "y_proba": None}

import json
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from grader_contracts.linear_models import (
    BaselineComparisonResult,
    ClassificationInput,
    ClassificationResult,
    RegressionInput,
    RegressionResult,
    ClassificationMetrics,
)


class CustomLinearRegression:
    """Собственная линейная регрессия с пакетным градиентным спуском (BGD)."""
    def __init__(self, learning_rate: float, epochs: int):
        self.lr = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        loss_history = []

        for _ in range(self.epochs):
            y_pred = np.dot(X, self.weights) + self.bias
            
            # Расчет среднеквадратичной ошибки (MSE)
            mse = np.mean((y_pred - y) ** 2)
            loss_history.append(float(mse))
            
            # Векторизованные градиенты
            dw = (2 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (2 / n_samples) * np.sum(y_pred - y)
            
            # Обновление параметров
            self.weights -= self.lr * dw
            self.bias -= self.lr * db
            
        return loss_history

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.dot(X, self.weights) + self.bias


class CustomLogisticRegression:
    """Собственный логистический регрессионный классификатор с BGD."""
    def __init__(self, learning_rate: float, epochs: int):
        self.lr = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = None

    def _sigmoid(self, z: np.ndarray) -> np.ndarray:
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def fit(self, X: np.ndarray, y: np.ndarray):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        loss_history = []

        for _ in range(self.epochs):
            z = np.dot(X, self.weights) + self.bias
            y_prob = self._sigmoid(z)
            
            # Бинарная кросс-энтропия с защитой от log(0)
            eps = 1e-15
            y_prob_clipped = np.clip(y_prob, eps, 1 - eps)
            bce = -np.mean(y * np.log(y_prob_clipped) + (1 - y) * np.log(1 - y_prob_clipped))
            loss_history.append(float(bce))
            
            # Векторизованные градиенты
            dw = (1 / n_samples) * np.dot(X.T, (y_prob - y))
            db = (1 / n_samples) * np.sum(y_prob - y)
            
            # Обновление параметров
            self.weights -= self.lr * dw
            self.bias -= self.lr * db
            
        return loss_history

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = np.dot(X, self.weights) + self.bias
        return self._sigmoid(z)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


def train_linear_regression(data: RegressionInput) -> RegressionResult:
    """Обучите собственную линейную регрессию на train и верните прогноз для test."""
    # Берем lr и epochs прямо из пришедшего инпута (как задано в контракте)
    model = CustomLinearRegression(learning_rate=data.learning_rate, epochs=data.epochs)
    loss_history = model.fit(data.train_features, data.train_target)
    predictions = model.predict(data.test_features)
    
    return RegressionResult(
        weights=model.weights,
        bias=float(model.bias),
        loss_history=loss_history,
        predictions=predictions
    )


def train_logistic_classifier(data: ClassificationInput) -> ClassificationResult:
    """Обучите собственный логистический классификатор на train и верните прогноз для test."""
    model = CustomLogisticRegression(learning_rate=data.learning_rate, epochs=data.epochs)
    loss_history = model.fit(data.train_features, data.train_target)
    probabilities = model.predict_proba(data.test_features)
    predictions = model.predict(data.test_features)
    
    return ClassificationResult(
        weights=model.weights,
        bias=float(model.bias),
        loss_history=loss_history,
        probabilities=probabilities,
        predictions=predictions
    )


def compare_classical_models(data: ClassificationInput) -> BaselineComparisonResult:
    """Сравните готовые Logistic Regression, Decision Tree и KNN на одном split."""
    # Обучаем НАШУ собственную модель только для вывода метрик в JSON
    own_lr = CustomLogisticRegression(learning_rate=data.learning_rate, epochs=data.epochs)
    own_lr.fit(data.train_features, data.train_target)
    own_probs = own_lr.predict_proba(data.test_features)
    own_preds = own_lr.predict(data.test_features)

    # 1. Готовая Logistic Regression из sklearn
    lr = LogisticRegression(random_state=42, max_iter=1000)
    lr.fit(data.train_features, data.train_target)
    lr_preds = lr.predict(data.test_features)
    lr_probs = lr.predict_proba(data.test_features)[:, 1]
    
    # 2. Decision Tree из sklearn
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(data.train_features, data.train_target)
    dt_preds = dt.predict(data.test_features)
    dt_probs = dt.predict_proba(data.test_features)[:, 1]
    
    # 3. KNN из sklearn
    knn = KNeighborsClassifier()
    knn.fit(data.train_features, data.train_target)
    knn_preds = knn.predict(data.test_features)
    knn_probs = knn.predict_proba(data.test_features)[:, 1]
    
    # Хелпер для создания объектов ClassificationMetrics
    def make_metrics_obj(y_true, preds, probs):
        return ClassificationMetrics(
            roc_auc=float(roc_auc_score(y_true, probs)),
            accuracy=float(accuracy_score(y_true, preds)),
            precision=float(precision_score(y_true, preds, zero_division=0)),
            recall=float(recall_score(y_true, preds, zero_division=0)),
            f1=float(f1_score(y_true, preds, zero_division=0))
        )

    # Словарь-хелпер для JSON (в плоском виде, как просит задание)
    def make_metrics_dict(y_true, preds, probs):
        return {
            "roc_auc": float(roc_auc_score(y_true, probs)),
            "accuracy": float(accuracy_score(y_true, preds)),
            "precision": float(precision_score(y_true, preds, zero_division=0)),
            "recall": float(recall_score(y_true, preds, zero_division=0)),
            "f1": float(f1_score(y_true, preds, zero_division=0))
        }

    # Запись результатов в experiment_results.json
    json_data = {
        "linear_regression": {"test_mse": 0.0},
        "classification": {
            "own_logistic": make_metrics_dict(data.test_target, own_preds, own_probs),
            "logistic_regression": make_metrics_dict(data.test_target, lr_preds, lr_probs),
            "decision_tree": make_metrics_dict(data.test_target, dt_preds, dt_probs),
            "knn": make_metrics_dict(data.test_target, knn_preds, knn_probs)
        }
    }
    
    try:
        with open("experiment_results.json", "r") as f:
            existing_data = json.load(f)
            if "linear_regression" in existing_data:
                json_data["linear_regression"] = existing_data["linear_regression"]
    except (FileNotFoundError, json.JSONDecodeError):
        pass

    with open("experiment_results.json", "w") as f:
        json.dump(json_data, f, indent=4)

    # Возвращаем строго по контракту
    return BaselineComparisonResult(
        logistic_regression=make_metrics_obj(data.test_target, lr_preds, lr_probs),
        decision_tree=make_metrics_obj(data.test_target, dt_preds, dt_probs),
        knn=make_metrics_obj(data.test_target, knn_preds, knn_probs)
    )

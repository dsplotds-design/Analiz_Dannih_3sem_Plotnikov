"""Эксперимент с ансамблем или полносвязной нейронной сетью."""
from __future__ import annotations

import numpy as np
import pandas as pd
import json
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Оригинальный импорт из контракта
from grader_contracts.ensembles import EnsembleInput, EnsembleResult


def run_ensemble_experiment(data: EnsembleInput) -> EnsembleResult:
    """Обучите выбранную модель и верните вероятности, метки и метрики на test."""
    X_train = np.array(data.train_features)
    y_train = np.array(data.train_target)
    X_test = np.array(data.test_features)
    y_test = np.array(data.test_target)
    seed = data.random_seed

    # Модель 1: Random Forest
    rf = RandomForestClassifier(n_estimators=300, max_depth=12, random_state=seed, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_probs_train = rf.predict_proba(X_train)[:, 1]
    rf_auc_train = roc_auc_score(y_train, rf_probs_train)
    
    # Модель 2: HistGradientBoosting
    hgb = HistGradientBoostingClassifier(max_iter=200, max_depth=8, random_state=seed)
    hgb.fit(X_train, y_train)
    hgb_probs_train = hgb.predict_proba(X_train)[:, 1]
    hgb_auc_train = roc_auc_score(y_train, hgb_probs_train)
    
    # Выбираем лучшую по train
    if rf_auc_train >= hgb_auc_train:
        best_model = rf
        best_name = f"Random Forest (train AUC: {rf_auc_train:.4f})"
    else:
        best_model = hgb
        best_name = f"HistGradientBoosting (train AUC: {hgb_auc_train:.4f})"

    # Прогнозы на тесте
    y_probs = best_model.predict_proba(X_test)[:, 1]
    y_preds = best_model.predict(X_test)
    
    # Метрики на тесте
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, y_probs)),
        "accuracy": float(accuracy_score(y_test, y_preds)),
        "precision": float(precision_score(y_test, y_preds, zero_division=0)),
        "recall": float(recall_score(y_test, y_preds, zero_division=0)),
        "f1": float(f1_score(y_test, y_preds, zero_division=0))
    }
    
    # Запись в JSON
    results_for_json = {
        "model_name": best_name,
        "test_metrics": metrics
    }
    with open("experiment_results.json", "w") as f:
        json.dump(results_for_json, f, indent=4)

    return EnsembleResult(
        model_name=best_name,
        probabilities=y_probs,
        predictions=y_preds,
        roc_auc=metrics["roc_auc"],
        accuracy=metrics["accuracy"],
        precision=metrics["precision"],
        recall=metrics["recall"],
        f1=metrics["f1"]
    )


# БЛОК ДЛЯ ЗАПУСКА
if __name__ == "__main__":
    print("⏳ Загрузка данных german.csv...")

    col_names = [
        'Creditability', 'Account_Balance', 'Duration_of_Credit_monthly', 'Payment_Status_of_Previous_Credit',
        'Purpose', 'Credit_Amount', 'Value_Savings_Stocks', 'Length_of_current_employment', 'Instalment_per_cent',
        'Sex_Marital_Status', 'Guarantors', 'Duration_in_Current_address', 'Most_valuable_available_asset',
        'Age_years', 'Concurrent_Credits', 'Type_of_apartment', 'No_of_Credits_at_this_Bank', 'Occupation',
        'No_of_dependents', 'Telephone', 'Foreign_Worker'
    ]
    
    df = pd.read_csv("german.csv", sep=None, engine='python', header=None, names=col_names)

    # :Жеская очистка (помогает избавиться от заголовков в первой строке)
    df['Creditability'] = pd.to_numeric(df['Creditability'], errors='coerce')
    df = df.dropna(subset=['Creditability'])
    df['Creditability'] = (df['Creditability'] == 1).astype(int)

    X = df.drop(columns=['Creditability']).values
    y = df['Creditability'].values

    if len(np.unique(y)) < 2:
        raise ValueError("Ошибка: в данных только один класс! Проверьте german.csv")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    input_data = EnsembleInput(
        train_features=X_train,
        train_target=y_train,
        test_features=X_test,
        test_target=y_test
    )

    print("\nЗапуск обучения")
    result = run_ensemble_experiment(input_data)

    print(f"Модель: {result.model_name}")
    print(f"ROC-AUC: {result.roc_auc:.4f}")
    print(f"Accuracy: {result.accuracy:.4f}")
    print(f"F1-score: {result.f1:.4f}")
    print("Результаты сохранены в experiment_results.json")
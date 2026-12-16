import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from linear_models import (
    train_linear_regression,
    train_logistic_classifier,
    compare_classical_models,
)
from grader_contracts.linear_models import RegressionInput, ClassificationInput


def main():

    # ЧАСТЬ 1: ЛИНЕЙНАЯ РЕГРЕССИЯ (Student Performance)
    print("Обработка Student_Performance.csv...")
    try:
        df_stud = pd.read_csv("Student_Performance.csv")
    except FileNotFoundError:
        print("Ошибка: Файл Student_Performance.csv не найден!")
        return

    df_stud['Extracurricular Activities'] = df_stud['Extracurricular Activities'].map({'Yes': 1, 'No': 0})
    X_stud = df_stud.drop(columns=['Performance Index']).values
    y_stud = df_stud['Performance Index'].values

    X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X_stud, y_stud, test_size=0.2, random_state=42)
    
    scaler_s = StandardScaler()
    X_train_s = scaler_s.fit_transform(X_train_s)
    X_test_s = scaler_s.transform(X_test_s)

    # Передаем аргументы строго по новым именам контракта
    reg_input = RegressionInput(
        train_features=X_train_s,
        train_target=y_train_s,
        test_features=X_test_s,
        test_target=y_test_s
    )
    
    print("Запуск train_linear_regression...")
    reg_result = train_linear_regression(reg_input)
    test_mse = float(np.mean((reg_result.predictions - y_test_s) ** 2))
    print(f"Линейная регрессия обучена! Итоговая Test MSE: {test_mse:.4f}\n")

    # ЧАСТЬ 2 И 3: КЛАССИФИКАЦИЯ (German Credit)
    print("Обработка german.csv...")
    print("Обработка german.csv...")
    try:
        # sep=None и engine='python' заставляют pandas автоматически определить разделитель (, или ; или пробелы)
        df_german = pd.read_csv("german.csv", sep=None, engine='python')
    except FileNotFoundError:
        print("Ошибка: Файл german.csv не найден!")
        return

    # На всякий случай проверяем, корректно ли прочитались колонки
    if df_german.shape[1] <= 1:
        # Если разделитель не определился автоматически, принудительно пробуем точку с запятой или пробелы
        df_german = pd.read_csv("german.csv", sep=';')
        if df_german.shape[1] <= 1:
            df_german = pd.read_csv("german.csv", delim_whitespace=True)

    # Целевая переменная — в первом столбце (Creditability)
    target_col = df_german.columns[0]
    y_germ = df_german[target_col].values
    X_germ = df_german.drop(columns=[target_col]).values

    X_train_g, X_test_g, y_train_g, y_test_g = train_test_split(X_germ, y_germ, test_size=0.2, random_state=42)
    
    scaler_g = StandardScaler()
    X_train_g = scaler_g.fit_transform(X_train_g)
    X_test_g = scaler_g.transform(X_test_g)
    # Передаем аргументы строго по новым именам контракта
    clf_input = ClassificationInput(
        train_features=X_train_g,
        train_target=y_train_g,
        test_features=X_test_g,
        test_target=y_test_g
    )

    print("Запуск train_logistic_classifier...")
    _ = train_logistic_classifier(clf_input)
    print("Собственный логистический классификатор успешно проверен")

    print("Запуск compare_classical_models...")
    _ = compare_classical_models(clf_input)
    print("Классические модели сравнены, метрики классификации записаны в файл JSON!")

    # Обновляем сохраненный JSON актуальным значением MSE
    try:
        with open("experiment_results.json", "r") as f:
            final_json = json.load(f)
        
        final_json["linear_regression"]["test_mse"] = test_mse
        
        with open("experiment_results.json", "w") as f:
            json.dump(final_json, f, indent=4)
        print("\nФайл 'experiment_results.json' полностью заполнен данными!")
    except Exception as e:
        print(f"Ошибка при обновлении JSON-файла: {e}")



if __name__ == "__main__":
    main()

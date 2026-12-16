import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Импортируем твои функции и контракты
from linear_models import train_linear_regression
from grader_contracts.linear_models import RegressionInput

# 1. Снова быстро готовим данные, как в main.py
df_stud = pd.read_csv("Student_Performance.csv")
df_stud['Extracurricular Activities'] = df_stud['Extracurricular Activities'].map({'Yes': 1, 'No': 0})

# Сохраняем имена признаков, чтобы понять, какой вес к чему относится!
feature_names = df_stud.drop(columns=['Performance Index']).columns.tolist()

X_stud = df_stud.drop(columns=['Performance Index']).values
y_stud = df_stud['Performance Index'].values

X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X_stud, y_stud, test_size=0.2, random_state=42)
scaler_s = StandardScaler()
X_train_s = scaler_s.fit_transform(X_train_s)
X_test_s = scaler_s.transform(X_test_s)

reg_input = RegressionInput(
    train_features=X_train_s, train_target=y_train_s,
    test_features=X_test_s, test_target=y_test_s
)

# 2. Запускаем обучение
print("Обучаем модель для извлечения весов...")
reg_result = train_linear_regression(reg_input)

# 3. Выводим веса на экран
print("   ВЕСА МОДЕЛИ ЛИНЕЙНОЙ РЕГРЕССИИ")
print(f"Смещение (Bias / Свободный член): {reg_result.bias:.4f}\n")
print("Коэффициенты (Weights) для каждого признака:")

for name, weight in zip(feature_names, reg_result.weights):
    print(f"  • {name:<35} : {weight:+.4f}")


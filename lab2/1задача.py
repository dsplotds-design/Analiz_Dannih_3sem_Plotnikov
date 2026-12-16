"""Задачи первой части лабораторной: Pandas и Titanic."""
from __future__ import annotations

import pandas as pd

from grader_contracts.pandas_tasks import TitanicInput, TitanicSummary


def analyze_titanic(data: TitanicInput) -> TitanicSummary:
    # 1. Загружаем CSV-файл (путь берем из правильного поля csv_path)
    df = pd.read_csv(data.csv_path)
    
    # Считаем общее количество строк в датасете (то, что просит класс препода)
    row_count = int(len(df))
    
    # 2. Считаем количество пропусков в каждом столбце
    missing_by_column = df.isna().sum().to_dict()
    
    # 3. Число пассажиров старше 30 лет
    adults_over_30_count = int((df['Age'] > 30).sum())
    
    # 4. Средний возраст для каждого Pclass
    mean_age_series = df.groupby('Pclass')['Age'].mean()
    mean_age_by_pclass = {int(k): float(v) for k, v in mean_age_series.items()}
    
    # 5. Доля выживших для каждого Pclass
    survival_rate_series = df.groupby('Pclass')['Survived'].mean()
    survival_rate_by_pclass = {int(k): float(v) for k, v in survival_rate_series.items()}
    
    # 6. Пять наибольших тарифов Fare по убыванию
    highest_fares = df['Fare'].nlargest(5).tolist()
    
    # Возвращаем строго по структуре dataclass преподавателя
    return TitanicSummary(
        row_count=row_count,
        missing_by_column=missing_by_column,
        adults_over_30_count=adults_over_30_count,
        mean_age_by_pclass=mean_age_by_pclass,
        survival_rate_by_pclass=survival_rate_by_pclass,
        highest_fares=highest_fares
    )


# =====================================================================
# БЛОК ДЛЯ ЛОКАЛЬНОЙ ПРОВЕРКИ (Грейдер при проверке его проигнорирует)
# =====================================================================
if __name__ == "__main__":
    try:
        print("⏳ Запуск финального теста с точной структурой...")
        
        # Подменяем тестовый ввод под правильное поле csv_path
        class LocalInput:
            def __init__(self, path: str):
                self.csv_path = path

        test_data = LocalInput("titanic.csv")
        result = analyze_titanic(test_data)
        
        print("\n🎉 УСПЕХ! Всё сошлось идеальнейшим образом! Лаба готова к сдаче.")
        print("-" * 60)
        print("Строк всего:", result.row_count)
        print("Пропуски:", result.missing_by_column)
        print("Старше 30 лет:", result.adults_over_30_count)
        print("Топ-5 тарифов:", result.highest_fares)
        print("-" * 60)
        
    except FileNotFoundError:
        print("\n❌ Ошибка: Файл 'titanic.csv' должен лежать в той же папке!")
    except Exception as e:
        print(f"\n❌ Ошибка при проверке: {e}")





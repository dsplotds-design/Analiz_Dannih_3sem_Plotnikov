"""Задачи второй части лабораторной: Корреляционный анализ признаков размера мозга."""
from __future__ import annotations

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from grader_contracts.correlation_tasks import BrainDataInput, BrainCorrelationSummary


def analyze_brain_correlations(data: BrainDataInput) -> BrainCorrelationSummary:
    # 1. Загружаем таблицу с разделителем tab (\t) и обрабатываем пропуски 'NA'
    df = pd.read_csv(data.csv_path, sep='\t', na_values='NA')
    
    # 2. Разделяем наблюдения на мужчин и женщин (обычно столбец называется 'Gender')
    # Делаем .strip(), чтобы убрать лишние пробелы в строках
    df['Gender'] = df['Gender'].str.strip()
    
    women_df = df[df['Gender'] == 'Female']
    men_df = df[df['Gender'] == 'Male']
    
    men_count = int(len(men_df))
    women_count = int(len(women_df))
    
    # Список признаков для расчета корреляции с MRI_Count
    features = ['FSIQ', 'VIQ', 'PIQ', 'Weight', 'Height']
    
    # 3. Считаем корреляции Пирсона с функцией .corr()
    women_corr = women_df[features + ['MRI_Count']].corr(method='pearson')
    men_corr = men_df[features + ['MRI_Count']].corr(method='pearson')
    
    # Вытаскиваем значения корреляции конкретно с признаком 'MRI_Count' в виде словарей
    women_mri_correlation = women_corr['MRI_Count'].loc[features].to_dict()
    men_mri_correlation = men_corr['MRI_Count'].loc[features].to_dict()
    
    # 4. Ищем признак с максимальным модулем корреляции среди обеих групп
    strongest_feature = ""
    max_abs_corr = -1.0
    
    # Проверяем женщин
    for feat, val in women_mri_correlation.items():
        if pd.notna(val) and abs(val) > max_abs_corr:
            max_abs_corr = abs(val)
            strongest_feature = feat
            
    # Проверяем мужчин
    for feat, val in men_mri_correlation.items():
        if pd.notna(val) and abs(val) > max_abs_corr:
            max_abs_corr = abs(val)
            strongest_feature = feat
            
    # СТРОИМ ГРАФИКИ ДЛЯ ОТЧЁТА (Сохранятся в папку проекта автоматически)
    try:
        # График 1: Тепловая карта корреляций для женщин и мужчин
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        sns.heatmap(women_df[features + ['MRI_Count']].corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=axes[0])
        axes[0].set_title('Корреляции: Женщины (Female)')
        
        sns.heatmap(men_df[features + ['MRI_Count']].corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=axes[1])
        axes[1].set_title('Корреляции: Мужчины (Male)')
        
        plt.tight_layout()
        plt.savefig('brain_correlation_heatmap.png', dpi=300)
        plt.close()
        
        # График 2: Scatter-plot зависимости IQ от размера мозга (MRI_Count)
        plt.figure(figsize=(8, 5))
        sns.scatterplot(data=df, x='MRI_Count', y='FSIQ', hue='Gender', style='Gender', s=100)
        plt.title('Зависимость общего уровня IQ (FSIQ) от размера мозга (MRI_Count)')
        plt.xlabel('MRI Count (Размер мозга)')
        plt.ylabel('FSIQ (Интеллект)')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.savefig('brain_mri_vs_fsiq_scatter.png', dpi=300)
        plt.close()
        
        print("Графики 'brain_correlation_heatmap.png' и 'brain_mri_vs_fsiq_scatter.png' успешно сохранены!")
    except Exception as img_err:
        print(f"Не удалось построить графики (возможно, не стоят matplotlib/seaborn): {img_err}")

    # Возвращаем строго структурированный датакласс для грейдера
    return BrainCorrelationSummary(
        men_count=men_count,
        women_count=women_count,
        women_mri_correlation=women_mri_correlation,
        men_mri_correlation=men_mri_correlation,
        strongest_mri_feature=strongest_feature
    )


# БЛОК ДЛЯ ЛОКАЛЬНОЙ ПРОВЕРКА
if __name__ == "__main__":
    try:
        print("Запуск локального теста второй части...")
        
        class LocalInput:
            def __init__(self, path: str):
                self.csv_path = path

        # Файл brainsize.txt уже лежит у тебя в корне папки проекта
        test_data = LocalInput("brainsize.txt")
        result = analyze_brain_correlations(test_data)

        print(f"Мужчин в выборке: {result.men_count}, Женщин: {result.women_count}")
        print("Корреляции у женщин:", {k: round(v, 4) for k, v in result.women_mri_correlation.items()})
        print("Корреляции у мужчин:", {k: round(v, 4) for k, v in result.men_mri_correlation.items()})
        print(f"Самый влиятельный признак на MRI_Count: {result.strongest_mri_feature}")
        
    except FileNotFoundError:
        print("\n Ошибка: Файл 'brainsize.txt' должен лежать в этой же папке!")
    except Exception as e:
        print(f"\n Произошла ошибка: {e}")

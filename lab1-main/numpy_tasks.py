"""Заготовки задач на NumPy."""

import numpy as np
import matplotlib.pyplot as plt
from grader_contracts.numpy_tasks import (
    BinarizeInput, ChessInput, EllipseInput, MatrixInput, MatrixStatistics,
    MatrixVectorBatchInput, OneHotInput, RandomMatrixInput, RectangleInput,
    TimeSeriesInput, TimeSeriesStatistics,
)


# Задача 1. Сумма произведений матриц на векторы
def sum_prod(data: MatrixVectorBatchInput) -> np.ndarray:
    matrices, vectors = data.matrices, data.vectors
    return np.einsum('ijk,ik->ij', matrices, vectors)


# Задача 2. Бинаризация матрицы
def binarize(data: BinarizeInput) -> np.ndarray:
    matrix, threshold = data.matrix, data.threshold
    return (matrix > threshold).astype(int)


# Задача 3. Уникальные элементы строк и столбцов
def unique_rows(data: MatrixInput) -> list[list[float]]:
    matrix = data.matrix
    return np.unique(matrix, axis=0).tolist()


def unique_columns(data: MatrixInput) -> list[list[float]]:
    matrix = data.matrix
    return np.unique(matrix.T, axis=0).T.tolist()


# Задача 4. Статистики случайной матрицы
def matrix_statistics(data: RandomMatrixInput) -> MatrixStatistics:
    rows, columns, mean, std, seed = data.rows, data.columns, data.mean, data.std, data.seed
    
    rng = np.random.default_rng(seed)
    matrix = rng.normal(loc=mean, scale=std, size=(rows, columns))
    
    return MatrixStatistics(
        matrix=matrix,
        row_means=np.mean(matrix, axis=1),
        col_means=np.mean(matrix, axis=0),
        row_vars=np.var(matrix, axis=1),
        col_vars=np.var(matrix, axis=0)
    )


def plot_histograms(stats: MatrixStatistics):
    """Дополнительное требование к задаче 4: построение гистограмм."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Гистограммы статистик случайной матрицы", fontsize=16)

    axes[0, 0].hist(stats.row_means, bins=20, color='skyblue', edgecolor='black')
    axes[0, 0].set_title("Средние по строкам")

    axes[0, 1].hist(stats.col_means, bins=20, color='lightgreen', edgecolor='black')
    axes[0, 1].set_title("Средние по столбцам")

    axes[1, 0].hist(stats.row_vars, bins=20, color='salmon', edgecolor='black')
    axes[1, 0].set_title("Дисперсия по строкам")

    axes[1, 1].hist(stats.col_vars, bins=20, color='plum', edgecolor='black')
    axes[1, 1].set_title("Дисперсия по столбцам")

    plt.tight_layout()
    plt.show()


# Задача 5. Шахматная матрица
def chess(data: ChessInput) -> np.ndarray:
    rows, columns, first, second = data.rows, data.columns, data.first, data.second
    r, c = np.indices((rows, columns))
    return np.where((r + c) % 2 == 0, first, second)


# Задача 6. Прямоугольник и эллипс
def draw_rectangle(data: RectangleInput) -> np.ndarray:
    width, height = data.width, data.height
    image_height, image_width = data.image_height, data.image_width
    shape_color, background_color = data.shape_color, data.background_color
    
    img = np.full((image_height, image_width, 3), background_color, dtype=np.uint8)
    
    center_y, center_x = image_height // 2, image_width // 2
    half_w, half_h = width // 2, height // 2
    
    y1, y2 = center_y - half_h, center_y + (height - half_h)
    x1, x2 = center_x - half_w, center_x + (width - half_w)
    
    img[y1:y2, x1:x2] = shape_color
    return img


def draw_ellipse(data: EllipseInput) -> np.ndarray:
    semi_axis_x, semi_axis_y = data.semi_axis_x, data.semi_axis_y
    image_height, image_width = data.image_height, data.image_width
    shape_color, background_color = data.shape_color, data.background_color
    
    img = np.full((image_height, image_width, 3), background_color, dtype=np.uint8)
    
    x0, y0 = image_width // 2, image_height // 2
    
    y, x = np.ogrid[:image_height, :image_width]
    
    mask = ((x - x0)**2 / semi_axis_x**2) + ((y - y0)**2 / semi_axis_y**2) <= 1
    
    img[mask] = shape_color
    return img


# Задача 7. Анализ временного ряда
def analyze_time_series(data: TimeSeriesInput) -> TimeSeriesStatistics:
    values, window = data.values, data.window
    
    local_max = np.where((values[1:-1] > values[:-2]) & (values[1:-1] > values[2:]))[0] + 1
    local_min = np.where((values[1:-1] < values[:-2]) & (values[1:-1] < values[2:]))[0] + 1
    
    window_arr = np.ones(window) / window
    moving_avg = np.convolve(values, window_arr, mode='valid')
    
    return TimeSeriesStatistics(
        mean=np.mean(values),
        var=np.var(values),
        std=np.std(values),
        local_max=local_max.tolist(),
        local_min=local_min.tolist(),
        moving_avg=moving_avg
    )


# Задача 8. One-hot encoding
def one_hot(data: OneHotInput) -> np.ndarray:
    labels, class_count = data.labels, data.class_count
    
    if class_count is None:
        class_count = np.max(labels) + 1
        
    result = np.zeros((len(labels), class_count), dtype=int)
    result[np.arange(len(labels)), labels] = 1
    
    return result

def matrix_statistics()
def plot_histograms(calculated_stats)

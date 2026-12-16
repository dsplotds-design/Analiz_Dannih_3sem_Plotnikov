"""Заготовки задач на базовый Python."""

from grader_contracts.python_basics import PositiveIntegerInput, TextInput, VectorPairInput


# Задача 1. Подсчёт гласных
def count_vowels(data: TextInput) -> int:
    text = data.value
    vowels = set("aeiou")
    return sum(1 for char in text.lower() if char in vowels)


# Задача 2. Уникальные символы
def has_unique_characters(data: TextInput) -> bool:
    text = data.value
    return len(text) == len(set(text))


# Задача 3. Единичные биты
def count_one_bits(data: PositiveIntegerInput) -> int:
    number = data.value
    return bin(number).count("1")


# Задача 4. Мультипликативная устойчивость
def multiplicative_persistence(data: PositiveIntegerInput) -> int:
    number = data.value
    steps = 0
    while number >= 10:
        product = 1
        for digit in str(number):
            product *= int(digit)
        number = product
        steps += 1
    return steps


# Задача 5. Средняя квадратичная ошибка (MSE)
def mse(data: VectorPairInput) -> float:
    predicted, expected = data.predicted, data.expected
    n = len(predicted)
    if n == 0:
        return 0.0
    return sum((p - e) ** 2 for p, e in zip(predicted, expected)) / n


# Задача 6. Разложение на простые множители
def prime_factorization(data: PositiveIntegerInput) -> str:
    number = data.value
    factors = []
    divisor = 2
    while divisor * divisor <= number:
        count = 0
        while number % divisor == 0:
            number //= divisor
            count += 1
        if count == 1:
            factors.append(f"({divisor})")
        elif count > 1:
            factors.append(f"({divisor}**{count})")
        divisor += 1
    if number > 1:
        factors.append(f"({number})")
    return "".join(factors)


# Задача 7. Пирамида из кубиков
def pyramid(data: PositiveIntegerInput) -> int | str:
    cube_count = data.value
    total = 0
    k = 0
    while total < cube_count:
        k += 1
        total += k * k
    if total == cube_count:
        return k
    return "It is impossible"


# Задача 8. Сбалансированное число
def is_balanced_number(data: PositiveIntegerInput) -> bool:
    number = data.value
    digits = str(number)
    n = len(digits)
    mid = n // 2

    left = sum(int(d) for d in digits[:mid])
    right_start = mid + 1 if n % 2 == 1 else mid
    right = sum(int(d) for d in digits[right_start:])

    return left == right
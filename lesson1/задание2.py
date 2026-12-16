import torch
import math

def task_2_1():
    print("2.1 Простые вычисления с градиентами")
    # Создаем тензоры с requires_grad=True, чтобы PyTorch считал производные
    x = torch.tensor(2.0, requires_grad=True)
    y = torch.tensor(3.0, requires_grad=True)
    z = torch.tensor(4.0, requires_grad=True)
    
    # Функция f(x,y,z) = x^2 + y^2 + z^2 + 2*x*y*z
    f = x**2 + y**2 + z**2 + 2*x*y*z
    
    # Находим градиенты (производные)
    f.backward()
    
    print(f"f({x.item()}, {y.item()}, {z.item()}) = {f.item()}")
    print(f"df/dx = {x.grad.item()}") # Аналитически: 2x + 2yz = 2*2 + 2*3*4 = 4 + 24 = 28
    print(f"df/dy = {y.grad.item()}") # Аналитически: 2y + 2xz = 2*3 + 2*2*4 = 6 + 16 = 22
    print(f"df/dz = {z.grad.item()}") # Аналитически: 2z + 2xy = 2*4 + 2*2*3 = 8 + 12 = 20

def task_2_2():
    print("\n2.2 Градиент функции потерь (MSE)")
    # Данные (например, 3 примера)
    x = torch.tensor([1.0, 2.0, 3.0])
    y_true = torch.tensor([2.0, 4.0, 6.0])
    
    # Параметры, которые мы хотим обучить
    w = torch.tensor(1.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    
    # Предсказание: y_pred = w*x + b
    y_pred = w * x + b
    
    # MSE = (1/n) * sum((y_pred - y_true)^2)
    n = len(x)
    mse = (1/n) * torch.sum((y_pred - y_true)**2)
    
    # Считаем градиенты
    mse.backward()
    
    print(f"MSE = {mse.item()}")
    print(f"Градиент по w: {w.grad.item()}")
    print(f"Градиент по b: {b.grad.item()}")

def task_2_3():
    print("\n2.3 Цепное правило")
    x = torch.tensor(1.5, requires_grad=True)
    
    # Функция f(x) = sin(x^2 + 1)
    # По цепному правилу: df/dx = cos(x^2 + 1) * 2x
    f = torch.sin(x**2 + 1)
    
    f.backward()
    
    # Считаем аналитически для проверки
    analytical_grad = math.cos(x.item()**2 + 1) * 2 * x.item()
    
    print(f"f({x.item()}) = {f.item()}")
    print(f"Градиент из PyTorch: {x.grad.item()}")
    print(f"Аналитический градиент: {analytical_grad}")

if __name__ == "__main__":
    task_2_1()
    task_2_2()
    task_2_3()

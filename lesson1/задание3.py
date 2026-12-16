import torch
import time

def benchmark(device):
    if device == 'cuda' and not torch.cuda.is_available():
        return None
    
    size = 1024
    A = torch.rand(size, size, device=device)
    B = torch.rand(size, size, device=device)
    
    results = {}
    
    def measure_op(func):
        if device == 'cuda':
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            func()
            end_event.record()
            torch.cuda.synchronize()
            return start_event.elapsed_time(end_event) # в миллисекундах
        else:
            start = time.time()
            func()
            return (time.time() - start) * 1000

    # 1. Матричное умножение
    results['matmul'] = measure_op(lambda: torch.matmul(A, B))
    
    # 2. Сложение
    results['add'] = measure_op(lambda: A + B)
    
    # 3. Умножение
    results['mul'] = measure_op(lambda: A * B)
    
    # 4. Транспонирование
    results['transpose'] = measure_op(lambda: A.T)
    
    # 5. Сумма
    results['sum'] = measure_op(lambda: A.sum())
    
    return results

def main():
    print("3. Сравнение производительности CPU vs CUDA")
    print(f"CUDA доступна: {torch.cuda.is_available()}")
    
    cpu_res = benchmark('cpu')
    print(f"\nCPU результаты (мс): {cpu_res}")
    
    gpu_res = benchmark('cuda')
    if gpu_res:
        print(f"GPU результаты (мс): {gpu_res}")
        print("\nУскорение (speedup):")
        for op in cpu_res:
            speedup = cpu_res[op] / gpu_res[op]
            print(f"  {op}: {speedup:.2f}x")
    else:
        print("\nCUDA недоступна. Замер только на CPU.")

if __name__ == "__main__":
    main()
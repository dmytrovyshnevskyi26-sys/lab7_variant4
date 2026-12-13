import numpy as np
import matplotlib.pyplot as plt
import time as time


# Глобальні налаштування стилю звіту
plt.rcParams["figure.figsize"] = (12.5, 8.5)
plt.rcParams["font.size"] = 10
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.linestyle"] = ":"
plt.rcParams["grid.alpha"] = 0.7

# --- Параметри варіанта №4 ---
VARIANT = 4
N = 256
T = 1.0
fs = N / T  # 256.0 Гц
SIGMA = 0.20
M1 = 3
M2 = 15
RMSE_MAX = 0.45


def dft_matrix(x: np.ndarray) -> np.ndarray:
    """Еталон векторизованого прямого ДПФ без циклів (через Broadcasting)."""
    N = x.size
    n = np.arange(N)
    k = n.reshape((N, 1))
    W = np.exp(-2j * np.pi * k * n / N)
    return W @ x


def idft_approx(X: np.ndarray, M: int) -> np.ndarray:
    """Відновлення дійсного сигналу за першими M гармоніками."""
    # TODO: 1. Створити нульовий комплексний масив X_trunc такої ж форми, як X
    X_trunc = np.zeros_like(X, dtype=np.complex128)

    # TODO: 2. Перенести постійну складову X[0] та симетричні гармоніки [1:M+1] і [-M:]
    X_trunc[0] = X[0]
    X_trunc[1 : M + 1] = X[1 : M + 1]
    if M > 0:
        X_trunc[-M:] = X[-M:]

    # TODO: 3. Виконати обернене перетворення і повернути дійсну частину (np.real)
    x_rec = np.fft.ifft(X_trunc)
    return np.real(x_rec)



def fft_recursive(x: np.ndarray) -> np.ndarray:
    """Рекурсивний алгоритм ШПФ (Кулі — Тьюкі) для N = 2^p."""
    # TODO: Реалізувати базовий випадок (N <= 1) та рекурсивне розбиття на x[::2] і x[1::2]
    x_arr = np.asarray(x, dtype=np.complex128)
    n_samples = x_arr.size

    # 1. Базовий випадок: масив із 0 або 1 елемента
    if n_samples <= 1:
        return x_arr

    # 2. Рекурсивне розбиття на парні та непарні відліки
    even = fft_recursive(x_arr[::2])
    odd = fft_recursive(x_arr[1::2])

    # 3. Обчислення поворотних множників і операція «метелика»
    
    factor = np.exp(-2j * np.pi * np.arange(N // 2) / N) * odd
    return np.concatenate([even + factor, even - factor])


def main():
    # 1. Генерація та збереження сигналу (N=256, T=1.0 с, fs=256 Гц, seed=4)
    t = np.linspace(0, T, N, endpoint=False)
    x0 = 3.0 * np.sign(np.sin(2.0 * np.pi * 3.0 * t))

    rng = np.random.default_rng(seed=VARIANT)
    noise = rng.normal(loc=0, scale=SIGMA, size=N)
    x = x0 + noise

    np.savez("signal_data.npz", t=t, x=x, x0=x0)
    loaded = np.load("signal_data.npz")
    t_loaded, x_loaded = loaded["t"], loaded["x"]

    # 2. Спектральний аналіз і перевірка точності через np.allclose
    X_dft = dft_matrix(x_loaded)
    X_fft_rec = fft_recursive(x_loaded)
    X_np_fft = np.fft.fft(x_loaded)

    dft_matches = np.allclose(X_dft, X_np_fft)
    fft_matches = np.allclose(X_fft_rec, X_np_fft)
    print(f"Збіг dft_matrix з np.fft.fft: {dft_matches}")
    print(f"Збіг fft_recursive з np.fft.fft: {fft_matches}")

    # 3. Бенчмарк швидкодії для N = 1024
    N_bench = 1024
    t_bench = np.linspace(0.0, T, N_bench, endpoint=False)
    x_bench = 3.0 * np.sign(np.sin(2.0 * np.pi * 3.0 * t_bench))

    t0 = time.perf_counter()
    _ = dft_matrix(x_bench)
    dft_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    _ = fft_recursive(x_bench)
    fft_ms = (time.perf_counter() - t0) * 1000.0

    speedup = dft_ms / fft_ms
    print(f"N={N_bench}: ДПФ = {dft_ms:.2f} мс, ШПФ = {fft_ms:.2f} мс, прискорення = {speedup:.2f}x")

    
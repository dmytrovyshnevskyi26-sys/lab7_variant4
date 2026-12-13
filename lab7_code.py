import numpy as np
import matplotlib.pyplot as plt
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



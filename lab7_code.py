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
    
    factor = np.exp(-2j * np.pi * np.arange(n_samples // 2) / n_samples) * odd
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

    # 4. Дослідження похибки апроксимації для M = 1..N//2 та пошук M_opt
    max_M = N // 2
    M_values = np.arange(1, max_M + 1)
    rmse_values = np.zeros(M_values.size, dtype=np.float64) 
    for idx, m in enumerate(M_values):
        x_rec_m = idft_approx(X_dft, int(m))
        rmse_values[idx] = np.sqrt(np.mean((x_loaded - x_rec_m) ** 2))
    valid_indices = np.where(rmse_values <= RMSE_MAX)[0]
    m_opt = int(M_values[valid_indices[0]]) if valid_indices.size > 0 else max_M
    rmse_opt = float(rmse_values[m_opt - 1])

    x_rec_m1 = idft_approx(X_dft, M1)
    x_rec_m2 = idft_approx(X_dft, M2)
    x_rec_opt = idft_approx(X_dft, m_opt)
    residuals = x_loaded - x_rec_opt

    # 5. Інженерна візуалізація (4 панелі) та збереження звіту
    fig, axes = plt.subplots(2, 2, layout="constrained")
    ax_time, ax_spec, ax_rmse, ax_hist = axes.flat

    # 5.1. Осцилограма: зашумлений сигнал і наближення для M1, M2, M_opt
    ax_time.plot(t_loaded, x_loaded, "o", markersize=2.5, alpha=0.55, label="Виміри датчика (з шумом)")
    ax_time.plot(t_loaded, x_rec_m1, "--", linewidth=1.3, label=f"M1 = {M1} (RMSE = {rmse_values[M1 - 1]:.2f} В)")
    ax_time.plot(t_loaded, x_rec_m2, "-.", linewidth=1.3, label=f"M2 = {M2} (RMSE = {rmse_values[M2 - 1]:.2f} В)")
    ax_time.plot(t_loaded, x_rec_opt, "-", linewidth=1.6, label=f"M_opt = {m_opt} (RMSE = {rmse_opt:.2f} В)")
    ax_time.set_title("Часова область: сигнал та апроксимація рядом Фур'є")
    ax_time.set_xlabel("Час t, с")
    ax_time.set_ylabel("Амплітуда / Напруга, В")
    ax_time.legend(loc="upper right", fontsize=8.5)

    # 5.2. Амплітудний спектр на [0, fs / 2] з анотацією та текстом верифікації/бенчмарку
    half_n = N // 2
    freqs = np.arange(half_n) * (fs / N)
    amp = np.zeros(half_n, dtype=np.float64)
    amp[0] = np.abs(X_dft[0]) / N
    amp[1:] = (2.0 / N) * np.abs(X_dft[1:half_n])

    ax_spec.bar(freqs, amp, width=0.8)
    ax_spec.set_xlim(0.0, fs / 2.0)
    ax_spec.set_title("Амплітудний спектр сигналу")
    ax_spec.set_xlabel("Частота f, Гц")
    ax_spec.set_ylabel("Амплітуда A, В")

    peak_idx = int(np.argmax(amp[1:]) + 1)
    ax_spec.annotate(
        f"f = {freqs[peak_idx]:.1f} Гц\n(A = {amp[peak_idx]:.2f} В)",
        xy=(freqs[peak_idx], amp[peak_idx]),
        xytext=(freqs[peak_idx] + 15, amp[peak_idx] * 0.85),
        arrowprops={"arrowstyle": "->"},
    )

    info_text = (
        f"Верифікація (N={N}):\n"
        f"• ДПФ == np.fft.fft: {dft_matches}\n"
        f"• ШПФ == np.fft.fft: {fft_matches}\n"
        f"Бенчмарк (N={N_bench}):\n"
        f"• ДПФ: {dft_ms:.1f} мс | ШПФ: {fft_ms:.1f} мс\n"
        f"• Прискорення: {speedup:.1f}x"
    )
    ax_spec.text(
        0.97,
        0.95,
        info_text,
        transform=ax_spec.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
    )

    # 5.3. Похибка RMSE(M) у логарифмічній шкалі з порогом і точкою M_opt
    ax_rmse.plot(M_values, rmse_values, linewidth=1.6, label="RMSE(M)")
    ax_rmse.axhline(RMSE_MAX, linestyle="--", color="red", label=f"Поріг ({RMSE_MAX:.2f} В)")
    ax_rmse.plot(m_opt, rmse_opt, "o", color="red")
    ax_rmse.annotate(
        f"M_opt = {m_opt}\n(RMSE = {rmse_opt:.3f} В)",
        xy=(m_opt, rmse_opt),
        xytext=(min(m_opt + 15, max_M - 20), rmse_opt * 1.8),
        arrowprops={"arrowstyle": "->"},
    )
    ax_rmse.set_yscale("log")
    ax_rmse.set_title("Похибка апроксимації залежно від M")
    ax_rmse.set_xlabel("Кількість гармонік M")
    ax_rmse.set_ylabel("RMSE, В (log)")
    ax_rmse.legend()

    # 5.4. Гістограма залишків e = x - x_rec_opt і нормальна крива
    ax_hist.hist(residuals, bins=18, density=True, alpha=0.75, label="Залишки e")
    mu = float(np.mean(residuals))
    std = float(np.std(residuals, ddof=1))
    grid_e = np.linspace(np.min(residuals), np.max(residuals), 200)
    pdf_normal = (1.0 / (std * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((grid_e - mu) / std) ** 2)
    ax_hist.plot(grid_e, pdf_normal, linewidth=1.8, label=f"N({mu:.2f}, {std:.2f}²)")
    ax_hist.set_title(f"Розподіл залишків при M_opt = {m_opt}")
    ax_hist.set_xlabel("Залишок e, В")
    ax_hist.set_ylabel("Щільність")
    ax_hist.legend()

    fig.savefig("fourier_analysis_report.png", dpi=300, bbox_inches="tight")
    plt.show()

if __name__ == "__main__":
    main()
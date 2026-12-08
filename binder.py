"""
Поиск критической температуры двумерной модели Изинга по кумулянту Биндера.

    U4 = 1 - <M^4> / (3 <M^2>^2)

На конечной решётке пики c(T) и chi(T) сдвинуты относительно истинной T_c,
причём сдвиг зависит от размера L. Кумулянт U4 почти не зависит от L
в самой точке перехода, поэтому кривые U4(T) для разных L пересекаются
в одной точке — она и даёт оценку T_c.

Проверка метода: квадратная решётка с периодическими граничными условиями,
J = 1, k_B = 1, h = 0. Точный ответ Онсагера: T_c = 2 / ln(1 + sqrt(2)) ≈ 2.2692.

Алгоритм — тот же Метрополис, что в stage2.py, но векторизованный (NumPy):
решётка раскрашена в шахматном порядке, и все «белые» спины обновляются
одновременно (их соседи только «чёрные», поэтому обновления независимы),
затем все «чёрные». Один такой двойной шаг — один проход по решётке (sweep).
"""

import math
import numpy as np
import matplotlib.pyplot as plt

T_C = 2 / math.log(1 + math.sqrt(2))   # ≈ 2.2692


def simulate(L, T, n_therm, n_meas, rng):
    """Возвращает временной ряд намагниченности на спин m = M/N длиной n_meas."""
    spins = rng.choice(np.array([-1, 1], dtype=np.int8), size=(L, L))
    ii, jj = np.indices((L, L))
    masks = [(ii + jj) % 2 == 0, (ii + jj) % 2 == 1]
    # exp(-dE/T) для dE = 4 и 8 (как в stage2.py); при dE <= 0 переворот принимается всегда
    boltz = {4: math.exp(-4 / T), 8: math.exp(-8 / T)}

    def sweep():
        for mask in masks:
            nbr = (np.roll(spins, 1, 0) + np.roll(spins, -1, 0)
                   + np.roll(spins, 1, 1) + np.roll(spins, -1, 1))
            dE = 2 * spins * nbr                      # значения -8, -4, 0, 4, 8
            p_acc = np.where(dE == 4, boltz[4], np.where(dE == 8, boltz[8], 1.0))
            flip = mask & (rng.random((L, L)) < p_acc)
            spins[flip] *= -1

    for _ in range(n_therm):
        sweep()
    m = np.empty(n_meas)
    for k in range(n_meas):
        sweep()
        m[k] = spins.sum() / (L * L)
    return m


def binder(m):
    """U4 по выборке намагниченностей (нормировка на N сокращается)."""
    m2 = np.mean(m ** 2)
    m4 = np.mean(m ** 4)
    return 1 - m4 / (3 * m2 ** 2)


def binder_with_error(m, n_blocks=20):
    """U4 и его погрешность методом «складного ножа» (jackknife) по блокам.
    Блоки длинные (n_meas / 20 проходов), поэтому автокорреляция между ними мала."""
    blocks = np.array_split(m, n_blocks)
    u_full = binder(m)
    u_jack = np.array([binder(np.concatenate(blocks[:k] + blocks[k + 1:])) for k in range(n_blocks)])
    err = math.sqrt((n_blocks - 1) * np.mean((u_jack - u_jack.mean()) ** 2))
    return u_full, err


def crossing(T, u_a, u_b):
    """Температура пересечения двух кривых U4(T) (линейная интерполяция разности)."""
    d = np.asarray(u_a) - np.asarray(u_b)
    for k in range(len(T) - 1):
        if d[k] == 0:
            return T[k], u_a[k]
        if d[k] * d[k + 1] < 0:
            t = d[k] / (d[k] - d[k + 1])
            T_x = T[k] + t * (T[k + 1] - T[k])
            U_x = u_a[k] + t * (u_a[k + 1] - u_a[k])
            return T_x, U_x
    return None, None


def setup_axes(ax):
    """Основная и мелкая сетка, чтобы по графику можно было снять значения."""
    ax.minorticks_on()
    ax.grid(which="major", color="0.70", linewidth=0.8)
    ax.grid(which="minor", color="0.88", linewidth=0.5, linestyle=":")
    ax.set_axisbelow(True)


if __name__ == "__main__":
    rng = np.random.default_rng(67)
    sizes = [8, 16, 32]
    temps = [2.15, 2.18, 2.20, 2.22, 2.24, 2.25, 2.26, 2.27, 2.28, 2.29, 2.30, 2.32, 2.35, 2.38]
    n_therm, n_meas = 5000, 100000

    U, dU = {}, {}
    for L in sizes:
        U[L], dU[L] = [], []
        for T in temps:
            m = simulate(L, T, n_therm, n_meas, rng)
            u, err = binder_with_error(m)
            U[L].append(u)
            dU[L].append(err)
            print(f"L = {L:2d}  T = {T:.3f}  <m^2> = {np.mean(m**2):.4f}  "
                  f"<m^4> = {np.mean(m**4):.4f}  U4 = {u:.4f} ± {err:.4f}")

    print("\nПересечения кривых U4(T):")
    crossings = []
    for La, Lb in [(8, 16), (16, 32), (8, 32)]:
        T_x, U_x = crossing(temps, U[La], U[Lb])
        crossings.append((La, Lb, T_x, U_x))
        print(f"  L = {La} и {Lb}:  T = {T_x:.4f}  (отклонение от T_c: {T_x - T_C:+.4f}),  U4* = {U_x:.4f}")
    print(f"Точное значение Онсагера: T_c = {T_C:.4f}")

    # ---------- график ----------
    colors = {8: "tab:blue", 16: "tab:green", 32: "tab:red"}
    fig, ax = plt.subplots(figsize=(10, 6.5))
    for L in sizes:
        ax.errorbar(temps, U[L], yerr=dU[L], fmt="o-", color=colors[L], linewidth=1,
                    markersize=5, capsize=3, label=f"Монте-Карло, решётка {L}×{L}")
    ax.axvline(T_C, color="gray", linestyle="--",
               label=r"точное значение $T_\mathrm{c}=2/\ln(1+\sqrt{2})\approx 2.269$")
    ax.axhline(2 / 3, color="gray", linestyle=":", linewidth=1,
               label=r"предел упорядоченной фазы $U_4=2/3$")
    T_16_32, U_16_32 = crossings[1][2], crossings[1][3]
    ax.plot([T_16_32], [U_16_32], marker="*", markersize=16, color="black", linestyle="none",
            label=f"пересечение 16×16 и 32×32: T ≈ {T_16_32:.3f}")
    ax.set_xlabel(r"Температура $T$, $J/k_\mathrm{B}$")
    ax.set_ylabel(r"Кумулянт Биндера $U_4 = 1-\langle M^4\rangle/(3\langle M^2\rangle^2)$")
    ax.set_title("Определение критической температуры по пересечению кумулянтов Биндера")
    ax.legend(loc="lower left", fontsize=9)
    setup_axes(ax)
    fig.tight_layout()
    fig.savefig("binder_square.png", dpi=200)
    plt.show()

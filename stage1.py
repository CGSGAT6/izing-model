import random
import math
import matplotlib.pyplot as plt

N = 100          # число спинов в цепочке
n_therm = 1000   # проходов разогрева
n_meas = 10000   # проходов, по которым усредняем

# энергия цепочки, замкнутой в кольцо
def energy(spins):
    E = 0
    for i in range(len(spins)):
        E = E - spins[i] * spins[(i + 1) % len(spins)]
    return E

# один проход алгоритма Метрополиса
def sweep(spins, T):
    size = len(spins)
    for k in range(size):
        i = random.randrange(size)
        left = spins[i - 1]
        right = spins[(i + 1) % size]

        dE = 2 * spins[i] * (left + right)

        if dE <= 0 or random.random() < math.exp(-dE / T):
            spins[i] = -spins[i]

# возвращает энергию и теплоёмкость на один спин
def run(T):
    spins = [random.choice([-1, 1]) for i in range(N)]

    # даём системе прийти в равновесие
    for step in range(n_therm):
        sweep(spins, T)

    sum_E = 0
    sum_E2 = 0
    for step in range(n_meas):
        sweep(spins, T)
        E = energy(spins)
        sum_E = sum_E + E
        sum_E2 = sum_E2 + E * E

    mean_E = sum_E / n_meas
    mean_E2 = sum_E2 / n_meas
    e = mean_E / N
    c = (mean_E2 - mean_E ** 2) / (N * T ** 2)
    return e, c

# решение для длинной цепочки
def e_exact(T):
    return -math.tanh(1 / T)

def c_exact(T):
    return (1 / T) ** 2 / math.cosh(1 / T) ** 2

# расчёт для набора температур
if __name__ == "__main__":
    random.seed(67)
    temps = [0.6 + 0.2 * k for k in range(18)]      # 0.6, 0.8, ..., 4.0
    e_mc = []
    c_mc = []
    for T in temps:
        e, c = run(T)
        e_mc.append(e)
        c_mc.append(c)
        print(f"T = {T:.1f}   e = {e:.4f} (точно {e_exact(T):.4f})   "
              f"c = {c:.4f} (точно {c_exact(T):.4f})")

    # графики
    # Единицы: J = 1, k_B = 1, поэтому T измеряется в J/k_B, энергия в J,
    # теплоёмкость на спин в k_B.
    T_fine = [0.5 + 0.01 * k for k in range(351)]   # 0.50 ... 4.00
    T_peak = max(T_fine, key=c_exact)                 # максимум точной c(T), ≈ 0.83


    def setup_axes(ax):
        """Основная и мелкая сетка, чтобы по графику можно было снять значения."""
        ax.minorticks_on()
        ax.grid(which="major", color="0.70", linewidth=0.8)
        ax.grid(which="minor", color="0.88", linewidth=0.5, linestyle=":")
        ax.set_axisbelow(True)


    fig, (ax_e, ax_c) = plt.subplots(1, 2, figsize=(12, 4.6))

    # энергия
    ax_e.plot(T_fine, [e_exact(T) for T in T_fine], "-", color="tab:orange",
              label=r"точное решение ($N\to\infty$): $e=-\tanh(J/k_\mathrm{B}T)$")
    ax_e.plot(temps, e_mc, "o", color="tab:blue",
              label=f"Монте-Карло, кольцо из N = {N} спинов")
    ax_e.axhline(-1, color="gray", linestyle="--", linewidth=1,
                 label=r"основное состояние: $e_0=-J$")
    ax_e.set_xlabel(r"Температура $T$, $J/k_\mathrm{B}$")
    ax_e.set_ylabel(r"Энергия на спин $e=\langle E\rangle/N$, $J$")
    ax_e.set_title("а) Удельная энергия одномерной цепочки")
    ax_e.set_ylim(-1.05, -0.2)
    ax_e.legend(loc="lower right")
    setup_axes(ax_e)

    # теплоёмкость
    ax_c.plot(T_fine, [c_exact(T) for T in T_fine], "-", color="tab:orange",
              label=r"точное решение ($N\to\infty$): "
                    r"$c=\dfrac{(J/k_\mathrm{B}T)^2}{\cosh^2(J/k_\mathrm{B}T)}$")
    ax_c.plot(temps, c_mc, "o", color="tab:blue",
              label=f"Монте-Карло, кольцо из N = {N} спинов")
    ax_c.axvline(T_peak, color="gray", linestyle="--", linewidth=1,
                 label=f"максимум точной кривой, T ≈ {T_peak:.2f}")
    ax_c.set_xlabel(r"Температура $T$, $J/k_\mathrm{B}$")
    ax_c.set_ylabel(r"Теплоёмкость на спин $c$, $k_\mathrm{B}$")
    ax_c.set_title("б) Удельная теплоёмкость одномерной цепочки")
    ax_c.legend(loc="upper right")
    setup_axes(ax_c)

    fig.tight_layout()
    fig.savefig("ising_simple.png", dpi=200)
    plt.show()

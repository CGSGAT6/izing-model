import random
import math
import matplotlib.pyplot as plt

random.seed(67)

# Инициализация решётки размером m строк на n столбцов
def init_lattice(m, n, mode="random"):
    if mode == "up":
        return [[1 for _ in range(n)] for _ in range(m)]
    return [[random.choice([-1, 1]) for _ in range(n)] for _ in range(m)]

# Полная энергия и намагниченность
def calc_observables(spins, m, n):
    E = 0
    M = 0
    for i in range(m):
        for j in range(n):
            s = spins[i][j]
            M += s
            right = spins[i][(j + 1) % n]
            down = spins[(i + 1) % m][j]
            E -= s * (right + down)
    return E, M

# Один проход Метрополиса m * n попыток переворота
def sweep(spins, m, n, exp_table):
    N = m * n
    for _ in range(N):
        i = random.randrange(m)
        j = random.randrange(n)
        s = spins[i][j]

        neighbors = (
                spins[(i - 1) % m][j] +
                spins[(i + 1) % m][j] +
                spins[i][(j - 1) % n] +
                spins[i][(j + 1) % n]
        )
        dE = 2 * s * neighbors

        if dE <= 0 or random.random() < exp_table[dE]:
            spins[i][j] = -s

# Основной запуск для заданных размеров (m, n) и температуры T
def run(m, n, T, n_therm=1000, n_meas=5000):
    N = m * n
    spins = init_lattice(m, n, mode="random")

    exp_table = {4: math.exp(-4.0 / T), 8: math.exp(-8.0 / T)}

    # 1. разогрев
    for _ in range(n_therm):
        sweep(spins, m, n, exp_table)

    # 2. Измерения
    E_series = []
    M_series = []
    for _ in range(n_meas):
        sweep(spins, m, n, exp_table)
        E, M = calc_observables(spins, m, n)
        E_series.append(E)
        M_series.append(M)

    # 3. Расчёт средних и флуктуаций
    mean_E = sum(E_series) / n_meas
    mean_E2 = sum(x * x for x in E_series) / n_meas

    # берём модуль намагниченности M
    abs_M = [abs(x) for x in M_series]
    mean_M = sum(abs_M) / n_meas
    mean_M2 = sum(x * x for x in M_series) / n_meas

    e = mean_E / N
    mag = mean_M / N
    c = (mean_E2 - mean_E ** 2) / (N * T ** 2)
    chi = (mean_M2 - mean_M ** 2) / (N * T)

    return {
        "e": e,
        "mag": mag,
        "c": c,
        "chi": chi,
        "E_series": E_series,
        "M_series": M_series
    }

# для сбора произвольных метрик

# Основной запуск для заданных размеров (m, n) и температуры T
DEFAULT_N_THERM = 1000
DEFAULT_N_MEAS = 5000


def run_metrics(config, metr):
    n_therm = config.get("n_therm", DEFAULT_N_THERM)
    n_meas = config.get("n_meas", DEFAULT_N_MEAS)
    
    n = config["n"]
    m = config["m"]
    T = config["T"]
    spins = init_lattice(m, n, mode="random")
    metr.init_lattice(spins, m, n)

    exp_table = {4: math.exp(-4.0 / T), 8: math.exp(-8.0 / T)}

    # 1. разогрев
    for _ in range(n_therm):
        sweep(spins, m, n, exp_table)

    # 2. Измерения

    for step in range(n_meas):
        sweep(spins, m, n, exp_table)
        metr.record_step(step)

    return metr.get_stage_results()


# --- точное решение Онсагера для бесконечной квадратной решётки (J = 1, k_B = 1) ---
T_C = 2 / math.log(1 + math.sqrt(2))   # ≈ 2.269


def ellipk(k):
    """Полный эллиптический интеграл 1-го рода K(k) через среднее арифметико-геометрическое."""
    a, b = 1.0, math.sqrt(1 - k * k)
    while abs(a - b) > 1e-15:
        a, b = (a + b) / 2, math.sqrt(a * b)
    return math.pi / (2 * a)


def e_onsager(T):
    """Энергия на спин бесконечной решётки (Онсагер, 1944)."""
    K2 = 2 / T
    k = 2 * math.sinh(K2) / math.cosh(K2) ** 2
    k = min(k, 1 - 1e-15)               # в самой точке T_c интеграл расходится логарифмически
    return -(1 / math.tanh(K2)) * (1 + (2 / math.pi) * (2 * math.tanh(K2) ** 2 - 1) * ellipk(k))


def c_onsager(T, h=1e-4):
    """Теплоёмкость на спин как численная производная de/dT."""
    return (e_onsager(T + h) - e_onsager(T - h)) / (2 * h)


def m_onsager(T):
    """Спонтанная намагниченность на спин (Онсагер — Янг); ноль при T >= T_c."""
    if T >= T_C:
        return 0.0
    return (1 - math.sinh(2 / T) ** -4) ** (1 / 8)


def setup_axes(ax):
    """Основная и мелкая сетка, чтобы по графику можно было снять значения."""
    ax.minorticks_on()
    ax.grid(which="major", color="0.70", linewidth=0.8)
    ax.grid(which="minor", color="0.88", linewidth=0.5, linestyle=":")
    ax.set_axisbelow(True)


# квадратная решетка m = n
if __name__ == "__main__":
    m = n = 16
    temps = [1.5, 1.8, 2.0, 2.1, 2.2, 2.27, 2.35, 2.5, 2.8, 3.2, 3.6]

    e_list, mag_list, c_list, chi_list = [], [], [], []

    print(f"Моделирование решётки {m}x{n} (N = {m * n}):")
    for T in temps:
        res = run(m, n, T, n_therm=1500, n_meas=4000)
        e_list.append(res["e"])
        mag_list.append(res["mag"])
        c_list.append(res["c"])
        chi_list.append(res["chi"])
        print(
            f"T = {T:.2f} | e = {res['e']:.4f} | |m| = {res['mag']:.4f} | c = {res['c']:.4f} | chi = {res['chi']:.4f}")

    # Графики. Единицы: J = 1, k_B = 1, магнитный момент спина mu = 1:
    # T — в J/k_B, e — в J, |m| — безразмерная (в mu на спин), c — в k_B, chi — в mu^2/J.
    T_fine = [1.4 + 0.0025 * k for k in range(921)]     # 1.40 ... 3.70
    mc_label = f"Монте-Карло, решётка {m}×{n}"
    tc_label = r"$T_\mathrm{c}=2/\ln(1+\sqrt{2})\approx 2.269$"
    x_label = r"Температура $T$, $J/k_\mathrm{B}$"

    fig, axs = plt.subplots(2, 2, figsize=(13, 9.5))

    ax = axs[0, 0]
    ax.plot(T_fine, [e_onsager(T) for T in T_fine], "-", color="0.35", linewidth=1.2,
            label=r"точное решение Онсагера ($N\to\infty$)")
    ax.plot(temps, e_list, "o-", color="tab:blue", linewidth=0.8, label=mc_label)
    ax.axvline(T_C, color="gray", linestyle="--", label=tc_label)
    ax.axhline(-2, color="gray", linestyle=":", label=r"основное состояние: $e_0=-2J$")
    ax.set_xlabel(x_label)
    ax.set_ylabel(r"Энергия на спин $e=\langle E\rangle/N$, $J$")
    ax.set_title("а) Удельная энергия")
    ax.set_ylim(-2.05, -0.55)
    ax.legend(loc="lower right", fontsize=9)

    ax = axs[0, 1]
    ax.plot(T_fine, [m_onsager(T) for T in T_fine], "-", color="0.35", linewidth=1.2,
            label=r"точное решение Онсагера — Янга ($N\to\infty$)")
    ax.plot(temps, mag_list, "o-", color="tab:green", linewidth=0.8, label=mc_label)
    ax.axvline(T_C, color="gray", linestyle="--", label=tc_label)
    ax.set_xlabel(x_label)
    ax.set_ylabel(r"Намагниченность на спин $|m|=\langle|M|\rangle/N$")
    ax.set_title("б) Средний модуль намагниченности")
    ax.set_ylim(-0.03, 1.05)
    ax.legend(loc="lower left", fontsize=9)

    ax = axs[1, 0]
    ax.plot(T_fine, [c_onsager(T) for T in T_fine], "-", color="0.35", linewidth=1.2,
            label=r"точное решение Онсагера ($N\to\infty$)")
    ax.plot(temps, c_list, "o-", color="tab:red", linewidth=0.8, label=mc_label)
    ax.axvline(T_C, color="gray", linestyle="--", label=tc_label)
    ax.set_xlabel(x_label)
    ax.set_ylabel(r"Теплоёмкость на спин $c$, $k_\mathrm{B}$")
    ax.set_title("в) Удельная теплоёмкость")
    ax.set_ylim(0, 2.5)
    ax.legend(loc="upper left", fontsize=9)

    ax = axs[1, 1]
    ax.plot(temps, chi_list, "o-", color="tab:purple", linewidth=0.8, label=mc_label)
    ax.axvline(T_C, color="gray", linestyle="--", label=tc_label)
    ax.set_xlabel(x_label)
    ax.set_ylabel(r"Восприимчивость на спин $\chi$, $\mu^2/J$")
    ax.set_title(r"г) Магнитная восприимчивость, $\chi=(\langle M^2\rangle-\langle|M|\rangle^2)/(Nk_\mathrm{B}T)$",
                 fontsize=11)
    ax.legend(loc="center right", fontsize=9)

    for ax in axs.flat:
        ax.set_xlim(1.4, 3.7)
        setup_axes(ax)

    fig.tight_layout()
    fig.savefig("ising_2d_main.png", dpi=200)
    plt.show()
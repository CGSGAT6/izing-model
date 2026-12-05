"""Запуск из корня проекта: .venv/bin/python -m energy_autocorrelation"""
import random

import matplotlib.pyplot as plt
from metricizer import metricizer
from metrics import autocorrelation_calculator, energy_calculator


def make_calculators(params):
    energy = energy_calculator()
    return [energy, autocorrelation_calculator(energy, params["max_lag"])]


def calculate():
    config = {
        "energy_acf": {
            "variables": ["T"],
            "T": [1.8, 2.27, 3.2],
            "m": 16,
            "n": 16,
            "n_therm": 3000,
            "n_meas": 20000,
            "max_lag": 100,
        }
    }
    random.seed(67)
    experiment = metricizer(make_calculators, config)
    experiment.run_table()
    return experiment


if __name__ == "__main__":
    experiment = calculate()
    experiment.show_curve("energy_acf", "EnergyACF")
    plt.show()

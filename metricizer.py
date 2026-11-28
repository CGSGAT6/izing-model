from stage2 import run_metrics
import matplotlib.pyplot as plt
from metrics import energy_calculator, magneto_calculator


class metricizer:
    def __init__(self, calculator_list, config):
        self.size_n = config["n"]
        self.size_m = config["m"]
        self.calculator_list = list(calculator_list)
        self.config = config
        self.results = {}

    def init_lattice(self, lattice):
        for calculator in self.calculator_instance_list:
            calculator.init_lattice(self.size_n, self.size_m, lattice)
                    
    def record_step(self, step):
        for calculator in self.calculator_instance_list:
            calculator.record_step(step)

    def get_results(self):
        return {calc.name: calc.get_results() for calc in self.calculator_instance_list}

    def run(self):
        self.results = {cls.name: [] for cls in self.calculator_list}
        for T in self.config["temps"]:
            self.calculator_instance_list = [cl() for cl in self.calculator_list]
            values = run_metrics(self.size_m, self.size_n, T, self)
            for name, value in values.items():
                self.results[name].append(value)
        return self.config["temps"], self.results

    def show(self):
        fig, axs = plt.subplots(len(self.calculator_list), 1, figsize=(11, 8), squeeze=False)
        for i in range(len(self.calculator_list)):
            axs[i, 0].plot(self.config["temps"], self.results[self.calculator_list[i].name], "o-", color="tab:blue")
            #axs[i, 0].axvline(2.269, color="gray", linestyle="--", label="Tc ≈ 2.269")
            axs[i, 0].set_xlabel("T")
            axs[i, 0].set_ylabel(self.calculator_list[i].name)
        plt.show()

                    
            
if __name__ == "__main__":
    m = metricizer([energy_calculator, magneto_calculator], {
        "n" : 16,
        "m" : 16,
        "temps" : [1.5, 1.8, 2.0, 2.1, 2.2, 2.27, 2.35, 2.5, 2.8, 3.2, 3.6]
    })
    m.run()
    m.show()

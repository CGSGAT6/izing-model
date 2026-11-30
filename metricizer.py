from stage2 import DEFAULT_N_THERM, DEFAULT_N_MEAS, run_metrics
import matplotlib.pyplot as plt
from metrics import energy_calculator, magneto_calculator
import copy
from itertools import product
from math import floor, prod

def leaves(tree, depth, path=()):
    if depth == 0:
        yield path, tree
        return
    for key, value in tree.items():
        yield from leaves(value, depth - 1, path + (key,))

def build_structure(configuration, names):
    result = dict.fromkeys(names)
    for var in reversed(configuration["variables"]):
        tmp = {e: copy.deepcopy(result) for e in configuration[var]}
        result = tmp
    return result

def print_progress(name, done, total):
    width = 28
    filled = width * done // total
    bar = "█" * filled + "░" * (width - filled)
    print(f"\r{name} [{bar}] {done}/{total} ({done / total:.0%})",
          end="\n" if done == total else "", flush=True)

class metricizer:
    def __init__(self, calculator_list, config):
        self.calculator_list = list(calculator_list)
        self.config = config
        self.results = {}
        self.result_format = None
        self.calc_names = {calc.name for calc in self.calculator_list}

    def init_lattice(self, lattice, m, n):
        for calculator in self.calculator_instance_list:
            calculator.init_lattice(m, n, lattice)
                    
    def record_step(self, step):
        for calculator in self.calculator_instance_list:
            calculator.record_step(step)

    def get_stage_results(self):
        return {calc.name: calc.get_results() for calc in self.calculator_instance_list}

    def run(self):
        return self.run_tree()

    def run_tree(self):
        results = {}
        for name, conf in self.config.items():
            arr = build_structure(conf, self.calc_names)
            variables = conf["variables"]
            for path, leave in leaves(arr, len(variables)):
                configuration = dict(conf)
                configuration.update(zip(variables, path))
                self.calculator_instance_list = [cl() for cl in self.calculator_list]
                values = run_metrics(configuration, self)        
                leave.update(values)
            results[name] = arr

        self.results = self.results_tree = results
        self.result_format = "tree"
        return results

    def run_table(self):
        results = {}
        for name, conf in self.config.items():
            variables = conf["variables"]
            ranges = [conf[key] for key in variables]
            fixed = {key: value for key, value in conf.items()
                     if key != "variables" and key not in variables}
            rows = []

            total = prod(len(values) for values in ranges)
            if total:
                print_progress(name, 0, total)

            for done, values in enumerate(product(*ranges), start=1):
                params = {
                    "n_therm": DEFAULT_N_THERM,
                    "n_meas": DEFAULT_N_MEAS,
                }
                params.update(fixed)
                params.update(zip(variables, values))
                self.calculator_instance_list = [cl() for cl in self.calculator_list]
                metrics = run_metrics(params, self)        
                rows.append({**params, **metrics})
                print_progress(name, done, total);
            results[name] = rows

        self.results = self.results_table = results
        self.result_format = "table"
        return results

    def show(self, run_name, x=None):
        if self.result_format is None:
            raise RuntimeError("Сначала вызови run_tree() или run_table()")
        variables = self.config[run_name]["variables"]
        if not variables:
            raise ValueError("Для графика нужен хотя бы один переменный параметр")
        if x is None:
            x = variables[0]
        if x not in variables:
            raise ValueError(f"Параметр {x} отсутствует в variables")

        data = self.results[run_name]
        if self.result_format == "tree":
            rows = ({**dict(zip(variables, path)), **metrics}
                    for path, metrics in leaves(data, len(variables)))
        else:
            rows = data

        series = {}
        for row in rows:
            key = tuple((name, row[name]) for name in variables if name != x)
            series.setdefault(key, []).append((row[x], row))

        fig, axes = plt.subplots(len(self.calculator_list), 1, figsize=(11, 8),
                                 sharex=True, squeeze=False, layout="constrained")
        for key, points in series.items():
            points.sort(key=lambda point: point[0])
            xs = [value for value, metrics in points]
            label = ", ".join(f"{name}={value}" for name, value in key)
            for ax, calc in zip(axes[:, 0], self.calculator_list):
                ys = [metrics[calc.name] for value, metrics in points]
                ax.plot(xs, ys, "o-", label=label)

        for ax, calc in zip(axes[:, 0], self.calculator_list):
            ax.set_ylabel(calc.name)
            if len(series) > 1:
                ax.legend()
        if x == "n_therm":
            axes[-1, 0].set_xscale("symlog", linthresh=10)
        axes[-1, 0].set_xlabel(x)
        fig.suptitle(run_name)
        plt.show()


if __name__ == "__main__":
    m = metricizer([energy_calculator, magneto_calculator], {
        "run_n_temperature" : {
            "variables" : ["T", "n"],
            "n" : [x for x in range(2, 32, 4)],
            "m" : 32,
            "T" : [1.5, 1.8, 2.0, 2.1, 2.2, 2.27, 2.35, 2.5, 2.8, 3.2, 3.6]    

    }})
    
    m.run_table()
    m.show("run_n_temperature", x="T")
    m.show("run_n_temperature", x="n")

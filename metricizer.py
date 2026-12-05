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

def fixed_parameters(conf):
    params = {"n_therm": DEFAULT_N_THERM, "n_meas": DEFAULT_N_MEAS}
    for key, value in conf.items():
        if key != "variables" and key not in conf["variables"]:
            params[key] = value
    return params


def print_progress(name, done, total):
    width = 28
    filled = width * done // total
    bar = "█" * filled + "░" * (width - filled)
    print(f"\r{name} [{bar}] {done}/{total} ({done / total:.0%})",
          end="\n" if done == total else "", flush=True)

class metricizer:
    def __init__(self, calculator_list, config):
        self.factory = calculator_list if callable(calculator_list) else None
        self.calculator_list = [] if self.factory else list(calculator_list)
        self.config = config
        self.results = {}
        self.result_format = None

    def init_lattice(self, lattice, m, n):
        for calculator in self.calculator_instance_list:
            calculator.init_lattice(m, n, lattice)
                    
    def record_step(self, step):
        for calculator in self.calculator_instance_list:
            calculator.record_step(step)

    def get_stage_results(self):
        """Собирает именованные числа и кривые всех калькуляторов."""
        results = {"scalars": {}, "curves": {}}
        for calc in self.calculator_instance_list:
            values = calc.get_results()
            # Внешние калькуляторы могут возвращать одно число или одну кривую.
            if not isinstance(values, dict):
                values = {"scalars": {calc.name: values}}
            elif "x" in values and "y" in values:
                values = {"curves": {calc.name: values}}
            if not values.keys() <= results.keys():
                raise ValueError(f"{calc.name}: ожидаются разделы scalars и curves")
            for group, items in values.items():
                for name, value in items.items():
                    if name in results[group]:
                        raise ValueError(f"Повторяется имя {group}.{name}")
                    results[group][name] = value
        return results

    def _run_point(self, params):
        if self.factory:
            calculators = list(self.factory(params))
        else:
            calculators = [cls() for cls in self.calculator_list]

        for calc in calculators:
            if hasattr(calc, "validate"):
                calc.validate(params.get("n_meas", DEFAULT_N_MEAS))

        self.calculator_instance_list = calculators
        results = run_metrics(params, self)
        # В таблице и листьях дерева числа доступны по прежним именам.
        row = results["scalars"].copy()
        reserved = set(params) | {"curves", "variables", "n_therm", "n_meas"}
        conflicts = reserved.intersection(row)
        if conflicts:
            raise ValueError(f"Имена метрик заняты параметрами или служебными полями: {conflicts}")
        if results["curves"]:
            row["curves"] = results["curves"]
        return row

    def run(self):
        return self.run_tree()

    def run_tree(self):
        results = {}
        tree_parameters = {}
        for name, conf in self.config.items():
            arr = build_structure(conf, [])
            variables = conf["variables"]
            tree_parameters[name] = (tuple(variables), fixed_parameters(conf))
            for path, leave in leaves(arr, len(variables)):
                configuration = dict(conf)
                configuration.update(zip(variables, path))
                values = self._run_point(configuration)
                leave.update(values)
            results[name] = arr

        self._tree_parameters = tree_parameters
        self.results = self.results_tree = results
        self.result_format = "tree"
        return results

    def run_table(self):
        results = {}
        for name, conf in self.config.items():
            variables = conf["variables"]
            ranges = [conf[key] for key in variables]
            fixed = fixed_parameters(conf)
            rows = []

            total = prod(len(values) for values in ranges)
            if total:
                print_progress(name, 0, total)

            for done, values in enumerate(product(*ranges), start=1):
                params = fixed.copy()
                params.update(zip(variables, values))
                metrics = self._run_point(params)
                rows.append({**params, **metrics})
                print_progress(name, done, total);
            results[name] = rows

        self.results = self.results_table = results
        self.result_format = "table"
        return results

    def _result_rows(self, run_name):
        if self.result_format is None:
            raise RuntimeError("Сначала вызови run_tree() или run_table()")
        data = self.results[run_name]
        if self.result_format == "table":
            yield from data
        else:
            variables, fixed = self._tree_parameters[run_name]
            for path, metrics in leaves(data, len(variables)):
                yield {**fixed, **dict(zip(variables, path)), **metrics}

    def get_table(self, run_name):
        """Одна строка DataFrame на запуск с параметрами и скалярными метриками."""
        import pandas as pd

        return pd.DataFrame(self._result_rows(run_name)).drop(columns="curves", errors="ignore")

    def _curve_rows(self, run_name, curve_name):
        rows = list(self._result_rows(run_name))
        if not rows or any(curve_name not in row.get("curves", {}) for row in rows):
            raise ValueError(f"В эксперименте {run_name} нет кривой {curve_name}")
        return rows

    def get_curve_table(self, run_name, curve_name):
        """Строки соответствуют x, столбцы — комбинациям переменных эксперимента."""
        import pandas as pd

        variables = self.config[run_name]["variables"]
        rows = self._curve_rows(run_name, curve_name)
        columns = []
        for row in rows:
            curve = row["curves"][curve_name]
            columns.append(pd.Series(curve["y"], index=curve["x"]))

        table = pd.concat(columns, axis=1).sort_index()
        table.index.name = rows[0]["curves"][curve_name].get("xlabel", "x")
        if len(variables) == 1:
            key = variables[0]
            table.columns = pd.Index([row[key] for row in rows], name=key)
        elif variables:
            keys = [tuple(row[key] for key in variables) for row in rows]
            table.columns = pd.MultiIndex.from_tuples(keys, names=variables)
        else:
            table.columns = [curve_name]
        return table

    def show_curve(self, run_name, curve_name, ax=None):
        """Рисует по одной линии на комбинацию параметров. Возвращает Figure."""
        variables = self.config[run_name]["variables"]
        rows = self._curve_rows(run_name, curve_name)
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
        for row in rows:
            curve = row["curves"][curve_name]
            label = ", ".join(f"{key}={row[key]}" for key in variables) or run_name
            ax.plot(curve["x"], curve["y"], label=label)
        ax.set(xlabel=curve.get("xlabel", "x"), ylabel=curve.get("ylabel", curve_name),
               title=curve_name)
        ax.grid(True, color="0.75", linewidth=0.7)
        ax.legend()
        return ax.figure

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

        series = {}
        for row in self._result_rows(run_name):
            key = tuple((name, row[name]) for name in variables if name != x)
            series.setdefault(key, []).append((row[x], row))

        if not series:
            raise ValueError("Нет точек для построения графика")
        first_row = next(iter(series.values()))[0][1]
        fields = set(self.config[run_name]) | {"n_therm", "n_meas", "curves"}
        metrics = [key for key in first_row if key not in fields]
        if not metrics:
            raise ValueError("Для кривых используй show_curve()")
        fig, axes = plt.subplots(len(metrics), 1, figsize=(11, 8),
                                 sharex=True, squeeze=False, layout="constrained")
        for key, points in series.items():
            points.sort(key=lambda point: point[0])
            xs = [value for value, metrics in points]
            label = ", ".join(f"{name}={value}" for name, value in key)
            for ax, name in zip(axes[:, 0], metrics):
                ys = [row[name] for _, row in points]
                ax.plot(xs, ys, "o-", label=label)

        for ax, name in zip(axes[:, 0], metrics):
            ax.set_ylabel(name)
            ax.grid(True, color="0.75", linewidth=0.7)
            if len(series) > 1:
                ax.legend()
        if x == "n_therm":
            axes[-1, 0].set_xscale("symlog", linthresh=10)
        axes[-1, 0].set_xlabel(x)
        fig.suptitle(run_name)
        plt.show()
        return fig


if __name__ == "__main__":
    m = metricizer([energy_calculator, magneto_calculator], {
        "run_n_temperature" : {
            "variables" : ["T", "n"],
            "n" : [x for x in range(2, 32, 10)],
            "m" : 32,
            "T" : [1.5, 1.8, 2.0, 2.1, 2.2, 2.27, 2.35, 2.5, 2.8, 3.2, 3.6]    

    }})
    
    m.run_table()
    m.show("run_n_temperature", x="T")
    m.show("run_n_temperature", x="n")

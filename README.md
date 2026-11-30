# izing-model
University physics project.

## Как получить точки из результата

Оба примера выбирают пары `(T, Energy)` для решётки шириной `n = 6` и сортируют их по температуре. Для быстрого запуска из корня проекта используй этот конфиг и любой из двух блоков ниже.

```python
from metricizer import metricizer
from metrics import energy_calculator, magneto_calculator

config = {
    "run_n_temperature": {
        "variables": ["T", "n"],
        "T": [2.0, 2.27, 2.5],
        "m": 8,
        "n": [2, 6, 10],
        "n_therm": 20,
        "n_meas": 50,
    }
}
m = metricizer([energy_calculator, magneto_calculator], config)
```

### Таблица — `run_table()`

Каждая строка содержит параметры одного запуска и значения метрик. Чтобы выбрать нужную ширину, проверь поле `n`.

```python
table = m.run_table()["run_n_temperature"]
points = sorted((row["T"], row["Energy"]) for row in table if row["n"] == 6)
print(points)
```

### Дерево — `run_tree()` или `run()`

При `variables = ["T", "n"]` первый уровень дерева — температура, второй — ширина. Для каждой температуры выбери ветку с ключом `6`.

```python
tree = m.run_tree()["run_n_temperature"]
points = sorted((T, by_width[6]["Energy"]) for T, by_width in tree.items())
print(points)
```

После уже выполненного расчёта можно взять `m.results["run_n_temperature"]` и применить соответствующую выборку ещё раз. Для среднего модуля намагниченности на спин замени ключ `"Energy"` на `"Magneto"`.

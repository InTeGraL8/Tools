# Инструменты — вспомогательные модули для ML-проектов

Набор переиспользуемых утилит для предобработки данных, разведочного анализа и визуализации.

## Модули

### `Preprocessor`

Класс для предобработки DataFrame:

- `get_na_columns()` — поиск колонок с пропусками (числовые и категориальные)
- `fill_na_numeric(strategy)` — заполнение пропусков через `SimpleImputer`
- `encode_categorical()` — one-hot кодирование категориальных колонок
- `run()` — полный пайплайн предобработки

### `EDA(df)`

Быстрый разведочный анализ: типы колонок, процент пропусков, количество строк.

### `Visualization`

Scatter-график сравнения фактических и предсказанных значений (`scatter_true_vs_pred`).

### `Mathews_correlations(y_true, y_pred)`

Вывод коэффициента корреляции Мэтьюса (MCC).

## Использование

```python
import pandas as pd
from tools import Preprocessor, EDA

df = pd.read_csv('data.csv')
EDA(df)

preprocessor = Preprocessor(df)
clean_df = preprocessor.run(strategy='median')
```

## Зависимости

```
pandas>=2.0.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
```

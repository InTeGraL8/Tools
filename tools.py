import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import matthews_corrcoef
import matplotlib.pyplot as plt


class Preprocessor:
    """
    Класс для простой предобработки данных:
    - get_na_columns - возвращает колонки с числовыми пропусками и категориальными  
    - fill_na_numeric - заполняет пропуски в числовых колонках, возвращает dataframe
    - encode_categorical - простой ohe, возвращает dataframe
    - run - полный пайплайн
    """


    def __init__(self, df: pd.DataFrame, na_columns_num: list = None, na_columns_cat: list = None) -> None:
        if type(df) == pd.DataFrame:
            self.df = df
        else:
            raise ValueError("На вход пришёл не dataframe")
        
        if na_columns_num is None:
            na_columns_num = []
        if na_columns_cat is None:
            na_columns_cat = []

        if type(na_columns_cat) == list and type(na_columns_num) == list: 
            self.na_columns_num = na_columns_num
            self.na_columns_cat = na_columns_cat

        else:
            print("Неправильный ввод колонок с пропусками, ставлю стандартное значение")
            self.na_columns_num = []
            self.na_columns_cat = []


    def get_na_columns(self) -> tuple[list[str], list[str]]:
        """
        Определяет колонки с пропусками и сохраняет их в атрибутах:
        - na_columns_num  — числовые колонки с NaN;
        - na_columns_cat  — категориальные/объектные колонки с NaN.
        """

        if not self.na_columns_num and not self.na_columns_cat:
            for col in self.df.columns:
                dtype = self.df[col].dtype
                na_count = self.df[col].isna().sum()

                if na_count == 0:
                    continue

                if pd.api.types.is_numeric_dtype(dtype):
                    self.na_columns_num.append(col)
                elif (
                    pd.api.types.is_object_dtype(dtype)
                    or pd.api.types.is_categorical_dtype(dtype)
                ):
                    self.na_columns_cat.append(col)

        return self.na_columns_num, self.na_columns_cat


    def fill_na_numeric(self, strategy: str = "median") -> pd.DataFrame:
        """
        Заполняет пропуски в числовых колонках с помощью SimpleImputer.

        Параметры
        ---------
        strategy : {'mean', 'median', 'most_frequent'}
            Стратегия заполнения пропусков.
        """

        allowed_strategies = ["mean", "median", "most_frequent"]
        if strategy not in allowed_strategies:
            raise ValueError(
                f"Некорректная стратегия '{strategy}'. "
                f"Допустимые варианты: {allowed_strategies}"
            )

        if not self.na_columns_num:
            self.get_na_columns()

        if not self.na_columns_num:
            print("Числовых колонок с пропусками не найдено.")
            return self.df

        imputer = SimpleImputer(strategy=strategy)

        for col in self.na_columns_num:
            # SimpleImputer ожидает 2D‑вход, поэтому берем колонку как DataFrame
            self.df[col] = imputer.fit_transform(self.df[[col]])

        print(f"Заполненные числовые колонки: {self.na_columns_num}")
        return self.df


    def encode_categorical(self) -> pd.DataFrame:
        """
        One-hot кодирует категориальные колонки с пропусками
        (каждая такая колонка превращается в набор dummy‑переменных).
        """
        if not self.na_columns_cat:
            self.get_na_columns()

        if not self.na_columns_cat:
            print("Категориальных колонок с пропусками не найдено. Возвращаем исходный dataframe.")
            return self.df

        self.df = pd.get_dummies(self.df, columns=self.na_columns_cat)
        print(f"Закодированные категориальные колонки: {self.na_columns_cat}")
        return self.df


    def run(self, strategy: str = "median") -> pd.DataFrame:
        """
        Полный пайплайн:
        1) нахождение колонок с пропусками
        2) заполнение пропусков в числовых колонках;
        3) one-hot кодирование категориальных колонок с пропусками.
        """

        self.fill_na_numeric(strategy=strategy)
        self.encode_categorical()
        return self.df


def EDA(df: pd.DataFrame) -> None:
    """
    Простой вывод базовой информации о DataFrame:
    - типы колонок
    - количество пропусков в каждой колонке
    - общее количество строк.
    """

    print(f"{'=' * 100}\nКОЛОНКИ И ИХ ТИПЫ\n{'=' * 100}")
    for col in df.columns:
        print(f"{col}: {df[col].dtype}")
    print(f"{'=' * 100}\n{'=' * 100}")

    print(f"\n\n{'=' * 100}\nПРОПУСКИ В КОЛОНКАХ\n{'=' * 100}")
    for col in df.columns:
        na_count = df[col].isna().sum()
        na_pct = df[col].isna().mean() * 100
        print(f"{col}: {na_count} пропусков ({na_pct:.2f}%)")
    print(f"{'=' * 100}\n{'=' * 100}")

    print(f"\n\nКОЛИЧЕСТВО СТРОК: {len(df)}")


class Visualization:
    """
    Простая визуализация результатов моделей.
    Сейчас реализован scatter-график y_true vs y_pred для задач регрессии.
    """


    def __init__(self, y_true, y_pred) -> None:
        self.y_true = y_true
        self.y_pred = y_pred


    def scatter_true_vs_pred(self, title: str = "True vs Predicted") -> None:
        """
        Рисует scatter‑график фактических и предсказанных значений.
        """

        plt.figure(figsize=(6, 6))
        plt.scatter(self.y_true, self.y_pred, c="red", alpha=0.6, edgecolors="k")
        
        # Диагональ y = x для удобства визуального сравнения
        min_val = min(min(self.y_true), min(self.y_pred))
        max_val = max(max(self.y_true), max(self.y_pred))
        plt.plot([min_val, max_val], [min_val, max_val], "k--", linewidth=1)

        plt.xlabel("True")
        plt.ylabel("Predicted")
        plt.title(title)
        plt.grid(True, linestyle="--", alpha=0.3)
        plt.tight_layout()
        plt.show()




def Mathews_correlations(y_true, y_pred):
    print(matthews_corrcoef(y_true, y_pred))
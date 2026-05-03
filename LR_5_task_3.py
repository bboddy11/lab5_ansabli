"""
Лабораторна робота №5
Варіант / завдання 3: знаходження оптимальних навчальних параметрів
за допомогою сіткового пошуку (Grid Search).

Файл даних: data_random_forests.txt
"""

import os
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV, train_test_split


# ------------------------------------------------------------
# 1. Завантаження вхідних даних
# ------------------------------------------------------------
# У файлі кожен рядок має формат: ознака_1, ознака_2, мітка_класу
# Перші два стовпці — ознаки X, останній стовпець — цільова мітка y.
current_dir = os.path.dirname(os.path.abspath(__file__))
input_file = os.path.join(current_dir, "data_random_forests.txt")

data = np.loadtxt(input_file, delimiter=",")
X = data[:, :-1]
y = data[:, -1]


# ------------------------------------------------------------
# 2. Розбиття даних на навчальний та тестовий набори
# ------------------------------------------------------------
# stratify=y зберігає приблизно однакове співвідношення класів
# у навчальній і тестовій вибірках.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=5,
    stratify=y
)


# ------------------------------------------------------------
# 3. Визначення сітки параметрів для перебору
# ------------------------------------------------------------
# n_estimators — кількість дерев в ансамблі.
# max_depth — максимальна глибина кожного дерева.
# Перша частина сітки змінює глибину дерев при сталій кількості дерев.
# Друга частина сітки змінює кількість дерев при сталій глибині.
parameter_grid = [
    {"n_estimators": [100], "max_depth": [2, 4, 7, 12, 16]},
    {"max_depth": [4], "n_estimators": [25, 50, 100, 250]},
]


# ------------------------------------------------------------
# 4. Метрики, за якими шукаємо найкращі параметри
# ------------------------------------------------------------
# precision_weighted — зважена точність для багатокласової класифікації.
# recall_weighted — зважена повнота для багатокласової класифікації.
metrics = ["precision_weighted", "recall_weighted"]


# ------------------------------------------------------------
# 5. Виконання сіткового пошуку для кожної метрики
# ------------------------------------------------------------
for metric in metrics:
    print("\n" + "=" * 70)
    print(f"Сітковий пошук для метрики: {metric}")
    print("=" * 70)

    classifier = GridSearchCV(
        estimator=ExtraTreesClassifier(random_state=0),
        param_grid=parameter_grid,
        cv=5,
        scoring=metric,
        n_jobs=1,
    )

    classifier.fit(X_train, y_train)

    print("\nНайкраща комбінація параметрів:")
    print(classifier.best_params_)
    print(f"Найкраще середнє значення метрики: {classifier.best_score_:.4f}")

    print("\nРезультати для всіх комбінацій параметрів:")
    means = classifier.cv_results_["mean_test_score"]
    stds = classifier.cv_results_["std_test_score"]
    params = classifier.cv_results_["params"]

    for mean, std, param in zip(means, stds, params):
        print(f"{mean:.4f} (+/- {std * 2:.4f}) для {param}")

    print("\nЗвіт класифікації для тестового набору:")
    y_pred = classifier.predict(X_test)
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Class-0", "Class-1", "Class-2"],
        zero_division=0,
    ))

"""
Лабораторна робота № 5
Дослідження методів ансамблевого навчання
Варіант 3 / Завдання 2.3:
Знаходження оптимальних навчальних параметрів за допомогою сіткового пошуку.

Файл даних: data_random_forests.txt
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV, train_test_split


# ------------------------------------------------------------
# 1. Завантаження вхідних даних
# ------------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
input_file = os.path.join(current_dir, "data_random_forests.txt")

data = np.loadtxt(input_file, delimiter=",")
X, y = data[:, :-1], data[:, -1]


# ------------------------------------------------------------
# 2. Розбиття даних на три класи на підставі міток
# ------------------------------------------------------------
class_0 = np.array(X[y == 0])
class_1 = np.array(X[y == 1])
class_2 = np.array(X[y == 2])


# ------------------------------------------------------------
# 3. Візуалізація вхідних даних
# ------------------------------------------------------------
plt.figure(figsize=(7, 5))
plt.scatter(class_0[:, 0], class_0[:, 1], s=55, facecolors="white",
            edgecolors="black", linewidth=1, marker="s", label="Class-0")
plt.scatter(class_1[:, 0], class_1[:, 1], s=55, facecolors="white",
            edgecolors="black", linewidth=1, marker="o", label="Class-1")
plt.scatter(class_2[:, 0], class_2[:, 1], s=55, facecolors="white",
            edgecolors="black", linewidth=1, marker="^", label="Class-2")
plt.title("Input data: data_random_forests.txt")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True, linewidth=0.3)
plt.tight_layout()
plt.savefig("LR_5_task_3_input_data.png", dpi=200)


# ------------------------------------------------------------
# 4. Розбиття даних на навчальний та тестовий набори
# ------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=5
)


# ------------------------------------------------------------
# 5. Визначення сітки значень параметрів
# ------------------------------------------------------------
parameter_grid = [
    {"n_estimators": [100], "max_depth": [2, 4, 7, 12, 16]},
    {"max_depth": [4], "n_estimators": [25, 50, 100, 250]},
]

metrics = ["precision_weighted", "recall_weighted"]

best_models = {}


# ------------------------------------------------------------
# 6. Сітковий пошук для кожної метрики
# ------------------------------------------------------------
for metric in metrics:
    print("\n" + "=" * 72)
    print("Сітковий пошук для метрики:", metric)
    print("=" * 72)

    classifier = GridSearchCV(
        estimator=ExtraTreesClassifier(random_state=0),
        param_grid=parameter_grid,
        cv=5,
        scoring=metric,
        n_jobs=1,
    )

    classifier.fit(X_train, y_train)
    best_models[metric] = classifier

    print("\nНайкращі параметри:")
    print(classifier.best_params_)
    print("Найкраще середнє значення метрики: {:.4f}".format(classifier.best_score_))

    print("\nРезультати для всіх комбінацій параметрів:")
    means = classifier.cv_results_["mean_test_score"]
    stds = classifier.cv_results_["std_test_score"]
    params = classifier.cv_results_["params"]

    for mean, std, params_item in zip(means, stds, params):
        print("{:.4f} (+/- {:.4f}) для {}".format(mean, std * 2, params_item))

    print("\nЗвіт класифікації для тестового набору:")
    y_pred = classifier.predict(X_test)
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Class-0", "Class-1", "Class-2"],
        zero_division=0,
    ))


# ------------------------------------------------------------
# 7. Візуалізація меж класифікації для найкращої моделі
# ------------------------------------------------------------
best_classifier = best_models["precision_weighted"].best_estimator_

x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.05),
    np.arange(y_min, y_max, 0.05),
)
Z = best_classifier.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

plt.figure(figsize=(7, 5))
plt.contourf(xx, yy, Z, alpha=0.25)
plt.scatter(class_0[:, 0], class_0[:, 1], s=45, facecolors="white",
            edgecolors="black", linewidth=1, marker="s", label="Class-0")
plt.scatter(class_1[:, 0], class_1[:, 1], s=45, facecolors="white",
            edgecolors="black", linewidth=1, marker="o", label="Class-1")
plt.scatter(class_2[:, 0], class_2[:, 1], s=45, facecolors="white",
            edgecolors="black", linewidth=1, marker="^", label="Class-2")
plt.title("Decision regions for best ExtraTreesClassifier")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.tight_layout()
plt.savefig("LR_5_task_3_decision_regions.png", dpi=200)

plt.show()

# cpp-ml: Мини ML библиотека на C++

[![C++](https://img.shields.io/badge/language-C++17-blue)](https://isocpp.org/)  

`cpp-ml` — это небольшая библиотека машинного обучения на C++ с реализацией основных алгоритмов с нуля.  
Цель проекта — **показать, как работают базовые ML модели на уровне кода**, и предоставить простую библиотеку для экспериментов и обучения.

---

## 1. Цели проекта

- Научиться реализовывать классические ML алгоритмы с нуля на C++.  
- Создать **структурированную, читаемую и расширяемую библиотеку**, пригодную для pet-project портфолио.  
- Демонстрировать инженерное мышление: архитектура, единый интерфейс моделей, метрики, примеры использования.

---

## 2. Задачи

- Реализовать три разных алгоритма, покрывающих разные типы ML:

  1. **Linear Regression** — базовая регрессия с градиентным спуском.
  2. **KNN (k-Nearest Neighbors)** — ленивое обучение, distance-based.
  3. **Decision Tree** — дерево решений с бинарными разбиениями и impurity (gini).

- Добавить базовые метрики:
  - MSE (Mean Squared Error)
  - Accuracy

- Подготовить структуру проекта:
  - `include/` — заголовочные файлы
  - `src/` — реализация
  - `examples/` — демонстрации использования
  - `tests/` — тесты (опционально)

---

## 3. Реализация

### Архитектура

cpp-ml/
├─ include/

│ ├─ core/ # матрицы, векторы, Dataset

│ ├─ models/ # классы моделей (LinearRegression, KNN, DecisionTree)

│ ├─ metrics/ # функции для MSE, Accuracy

│ └─ utils/ # train_test_split и прочие утилиты

├─ src/ # реализация классов

├─ examples/ # примеры использования

### Базовый интерфейс моделей

Все модели наследуются от базового класса `Model`:

```cpp
class Model {
public:
    virtual void fit(const Matrix& X, const Vector& y) = 0;
    virtual Vector predict(const Matrix& X) = 0;
    virtual ~Model() = default;
};
```

- LinearRegression: градиентный спуск для MSE.
- KNN: выбор k ближайших соседей по евклидовой дистанции.
- DecisionTree: рекурсивное построение дерева с максимальной глубиной и критерием gini.

## 4. Тонкие моменты

- Все алгоритмы написаны с нуля, без сторонних библиотек ML.
- LinearRegression и DecisionTree используют простые структуры данных (std::vector).
- Класс KNN ленивый: обучение просто сохраняет данные, вычисления выполняются при предсказании.
- Для шаблонных классов (если решишь расширять) реализация должна быть в .hpp.
- Используется #pragma once в заголовках для защиты от множественного включения.

## 5. Пример использования

```cpp
#include "cppml/models/linear_regression.hpp"
#include "cppml/utils/train_test_split.hpp"
#include "cppml/metrics/mse.hpp"
#include <vector>
#include <iostream>

int main() {
    // Датасет
    std::vector<std::vector<double>> X = {{1}, {2}, {3}, {4}, {5}};
    std::vector<double> y = {2, 4, 6, 8, 10};

    // Разделение на train/test
    auto [X_train, X_test, y_train, y_test] = train_test_split(X, y, 0.2);

    // Создание и обучение модели
    LinearRegression model(0.01, 1000);
    model.fit(X_train, y_train);

    // Предсказания
    auto preds = model.predict(X_test);

    // Вычисление MSE
    double error = mse(y_test, preds);
    std::cout << "MSE: " << error << std::endl;

    return 0;
}
```

## 6. Сборка

``` bash
mkdir build
cd build
cmake ..
cmake --build .
```

Примеры можно запускать из build/examples/.

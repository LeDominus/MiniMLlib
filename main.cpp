#include <iostream>
#include "models/linreg.h"
#include "models/knn.h"
#include "models/dtree.h"

int main() {
    // Обучающие данные (X) и метки (y)
        std::vector<std::vector<double>> X_train = {
        {1.0, 1.0},
        {2.0, 2.0},
        {3.0, 3.0},
        {4.0, 4.0},
        {5.0, 5.0}
    };

    std::vector<int> y_train = {0, 0, 1, 1, 1};

    KNN knn(5);
    knn.fit(X_train, y_train);

    std::vector<double> x_test1 = {1.5, 0.5}; // ближе к классу 0
    std::vector<double> x_test2 = {4.5, 7.5}; // ближе к классу 1

    int pred1 = knn.predict(x_test1);
    int pred2 = knn.predict(x_test2);

    std::cout << "Prediction for [1.5, 0.5]: " << pred1 << " (expected class is 0)" << std::endl;
    std::cout << "Prediction for [4.5, 7.5]: " << pred2 << " (expected class is 1)" << std::endl;

    return 0;
}
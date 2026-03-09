#include "models/linreg.h"
#include <iostream>
#include <cstdlib>
#include <ctime>
LinearRegression::LinearRegression(double lr, int epochs)
    : learning_rate(lr), iterations(epochs), bias(0.0) {}

double LinearRegression::forward(const std::vector<double>& x) {
    double result = bias;
    for (size_t i = 0; i < x.size(); ++i) {
        result += weights[i] * x[i];
    }
    return result;
}

void LinearRegression::fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y) {
    size_t n_samples = X.size();
    size_t n_features = X[0].size();

    weights = std::vector<double>(n_features);
    srand(time(0));
    for (size_t j = 0; j < n_features; j++) {
        weights[j] = ((double)rand() / RAND_MAX - 0.5); // Случайное значение из -0.5 до 0.5
    }

    bias = 0.0;

    for (int iter = 0; iter < iterations; iter ++) {
        std::vector<double> dw(n_features, 0.0);
        double db = 0.0;

        for (size_t i = 0; i < n_samples; i++) {
            double y_pred = forward(X[i]);
            double error = y_pred - y[i];

            for (size_t j = 0; j < n_features; j++) {
                dw[j] += error * X[i][j];
            };

            db += error;
        }

        for (size_t j = 0; j < n_features; j++) {
            weights[j] -= learning_rate * (dw[j] / n_samples);
        }

        bias -= learning_rate * (db / n_samples);

        if (iter % 100 == 0) {
            double loss = 0.0;
            for (size_t i = 0; i < n_samples; ++i) {
                double e = forward(X[i]) - y[i];
                loss += e * e;
            }
            loss /= n_samples;
            std::cout << "Iteration " << iter << ", Loss: " << loss << std::endl;
        }
    }
}

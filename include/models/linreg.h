#pragma once
#include <vector>

class LinearRegression {
private:
    std::vector<double> weights;
    double bias;
    double learning_rate;
    int iterations;

public:
    LinearRegression(double lr = 0.01, int epochs = 1000);

    void fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y);
    double forward(const std::vector<double>& x);
};

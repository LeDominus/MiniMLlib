#pragma once
#include <vector>
#include <iostream>


class KNN {
    private:
        int k;

        std::vector<std::vector<double>> X_train;
        std::vector<int> y_train;

        std::vector<double> means;
        std::vector<double> stds;

        const std::vector<std::vector<double>> normalize(const std::vector<std::vector<double>>& X);
        double eucl_dist(const std::vector<double>& x1, const std::vector<double>& x2);

    public:
        KNN(int k);

        void fit(const std::vector<std::vector<double>>& X, const std::vector<int>& y);
        int predict(const std::vector<double>& x);
};
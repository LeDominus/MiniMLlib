
#include "models/knn.h"
#include <iostream>
#include <vector>
#include <cmath>
#include <numeric>
#include <map>
#include <algorithm>
#include <utility>


KNN::KNN(int k)
    : k(k) {}

const std::vector<std::vector<double>> KNN::normalize(const std::vector<std::vector<double>>& X){
    //* Z_score = (x - x(avg)) / std(x)
    size_t num_samples = X.size();
    size_t num_features = X[0].size();  

    means.assign(num_features, 0.0);
    stds.assign(num_features, 0.0);
    
    for (size_t j = 0; j < num_features; j++)
        for (size_t i = 0; i < num_samples; i++)
            means[j] += X[i][j];
    for (size_t j = 0; j < num_features; j++)
        means[j] /= num_samples;

    for (size_t j = 0; j < num_features; j++)
        for (size_t i = 0; i < num_samples; i++)
            stds[j] += (X[i][j] - means[j]) * (X[i][j] - means[j]);
    for (size_t j = 0; j < num_features; j++)
        stds[j] = std::sqrt(stds[j] / (num_samples - 1));

    std::vector<std::vector<double>> normalized_X = X;

    for (size_t i = 0; i < num_samples; i++)
        for (size_t j = 0; j < num_features; j++)
            normalized_X[i][j] = (stds[j] != 0.0) ? (X[i][j] - means[j]) / stds[j] : 0.0;

    return normalized_X;

}

double KNN::eucl_dist(const std::vector<double>& x1, const std::vector<double>& x2) {
    //* dist = sqrt(sum(x1 - x2)**2)
    double sum = 0.0;
    double dist = 0.0;
    size_t num_samples = x1.size();

    for (size_t i = 0; i < num_samples; i++){
        //* Считаю расстояние только для нестационарных пар
        if (stds[i] != 0.0) {
            double diff = x1[i] - x2[i];
            sum += diff * diff;
        }
    }

    dist = std::sqrt(sum);
    return dist;
}

void KNN::fit(const std::vector<std::vector<double>>& X, const std::vector<int>& y){
    X_train = normalize(X);
    stds = stds;
    means = means;
    y_train = y;    
};


int KNN::predict(const std::vector<double>& x){
    std::vector<std::pair<double,int>> distances;

    for (size_t i = 0; i < X_train.size(); i++) {
        double dist = eucl_dist(x, X_train[i]);
        distances.push_back({dist, y_train[i]}); //* push_back — это метод контейнеров STL (vector, deque, string), который добавляет элемент в конец.

    };

    std::sort(distances.begin(), distances.end());
    std::map<int, int> class_count;
    
    if (k > X_train.size()) {
        throw std::invalid_argument("k > size of training set");
    };

    for (int i = 0; i < k; i++) {
        class_count[distances[i].second]++;
    };

    int best_class = -1;
    int best_count = -1;

    for (auto& pair: class_count) {
        if (pair.second > best_count) {
            best_count = pair.second;
            best_class = pair.first;
        };
    };

    return best_class;
};
#include <iostream>
#include <cstdlib>
#include <vector>
#include <cmath>

double mse(const std::vector<double>& y_true, const std::vector<double>& y_pred){
    // MSE = 1/n * Sum((y_true - y_pred)**2)
    size_t num_samples = y_true.size();
    double diff = 0.0;
    double res_sum = 0.0;
    
    if (y_true.size() != y_pred.size()) {
        std::cout << "Warning: len of y_true is not equal to len y_pred: " << y_true.size() << " vs " << y_pred.size() << std::endl;
        return 0.0;
    };

    for (size_t i = 0; i < num_samples; i++) {
        double diff =  y_true[i] - y_pred[i];
        res_sum += diff * diff;
    }

    double mse = res_sum / num_samples;
    return mse;
};

double mae(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
    // MAE = 1/n * Sum(ABS(y_true - y_pred))
    size_t num_samples = y_true.size();
    double diff = 0.0;
    double res_sum = 0.0;
    
    if (y_true.size() != y_pred.size()) {
        std::cout << "Warning: len of y_true is not equal to len y_pred: " << y_true.size() << " vs " << y_pred.size() << std::endl;
        return 0.0;
    };

    for (size_t i = 0; i < num_samples; i++) {
        double diff =  y_true[i] - y_pred[i];
        res_sum += std::fabs(diff);
    }

    double mae = res_sum / num_samples;
    return mae;
};

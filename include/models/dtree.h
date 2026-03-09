#pragma once
#include <vector>


class DecisionTree {
    private:
        int num_leaves;
    
    public:
        void fit(const std::vector<double>& X, const std::vector<double>& y);
        std::vector<double> predict(const std::vector<double>& X);

};
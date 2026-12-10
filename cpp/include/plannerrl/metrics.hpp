#pragma once

#include <map>
#include <string>
#include <vector>

namespace plannerrl {

struct TypeScore {
    int correct = 0;
    int total = 0;
    double accuracy() const { return total == 0 ? 0.0 : static_cast<double>(correct) / static_cast<double>(total); }
};

struct AccuracyReport {
    int num_correct = 0;
    int num_scenarios = 0;
    std::map<std::string, TypeScore> per_scenario_type;

    double accuracy() const {
        return num_scenarios == 0 ? 0.0 : static_cast<double>(num_correct) / static_cast<double>(num_scenarios);
    }
};

// Per-type accuracy is the fraction of scenarios of that true type predicted as that type.
AccuracyReport compute_accuracy(const std::vector<std::string>& y_true,
                                const std::vector<std::string>& y_pred,
                                const std::vector<std::string>& class_names);

std::vector<int> sample_indices(int num_steps, int num_samples);

}  // namespace plannerrl

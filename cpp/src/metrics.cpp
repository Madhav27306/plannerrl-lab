#include "plannerrl/metrics.hpp"

#include <cmath>
#include <stdexcept>

namespace plannerrl {

AccuracyReport compute_accuracy(const std::vector<std::string>& y_true,
                                const std::vector<std::string>& y_pred,
                                const std::vector<std::string>& class_names) {
    if (y_true.size() != y_pred.size()) {
        throw std::runtime_error("label and prediction counts differ");
    }
    AccuracyReport report;
    report.num_scenarios = static_cast<int>(y_true.size());
    for (const auto& name : class_names) {
        report.per_scenario_type.emplace(name, TypeScore{});
    }
    for (std::size_t i = 0; i < y_true.size(); ++i) {
        auto true_it = report.per_scenario_type.find(y_true[i]);
        if (true_it == report.per_scenario_type.end()) {
            throw std::runtime_error("unknown true label " + y_true[i]);
        }
        if (report.per_scenario_type.find(y_pred[i]) == report.per_scenario_type.end()) {
            throw std::runtime_error("unknown prediction " + y_pred[i]);
        }
        true_it->second.total += 1;
        if (y_true[i] == y_pred[i]) {
            true_it->second.correct += 1;
            report.num_correct += 1;
        }
    }
    return report;
}

std::vector<int> sample_indices(int num_steps, int num_samples) {
    if (num_steps < 2 || num_samples < 2) {
        throw std::runtime_error("need at least two steps and two samples");
    }
    std::vector<int> indices;
    indices.reserve(static_cast<std::size_t>(num_samples));
    const double last = static_cast<double>(num_steps - 1);
    const double span = static_cast<double>(num_samples - 1);
    for (int i = 0; i < num_samples; ++i) {
        const double position = static_cast<double>(i) * last / span;
        int index = static_cast<int>(std::round(position));
        if (index > num_steps - 1) {
            index = num_steps - 1;
        }
        if (index < 0) {
            index = 0;
        }
        indices.push_back(index);
    }
    return indices;
}

}  // namespace plannerrl

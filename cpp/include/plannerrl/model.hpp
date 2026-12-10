#pragma once

#include "plannerrl/json.hpp"

#include <string>
#include <vector>

namespace plannerrl {

struct LinearLayer {
    int in_features = 0;
    int out_features = 0;
    std::vector<float> weight;
    std::vector<float> bias;
};

struct BaselineModel {
    std::string model_name;
    std::vector<std::string> class_names;
    int input_dim = 0;
    std::vector<float> mean;
    std::vector<float> stddev;
    std::vector<LinearLayer> layers;

    std::string predict(const Json& scenario) const;
};

BaselineModel load_model(const Json& weights);
std::string scenario_label(const Json& scenario);
std::string scenario_id(const Json& scenario);
std::vector<float> featurize(const Json& scenario);

}  // namespace plannerrl

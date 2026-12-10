#include "plannerrl/model.hpp"

#include "plannerrl/metrics.hpp"

#include <stdexcept>

namespace plannerrl {
namespace {

std::vector<float> as_float_vector(const Json& node, std::size_t expected) {
    if (node.type != Json::Type::Array || node.array.size() != expected) {
        throw std::runtime_error("weight array has the wrong length");
    }
    std::vector<float> values;
    values.reserve(expected);
    for (const Json& item : node.array) {
        if (item.type != Json::Type::Number) {
            throw std::runtime_error("weight entry is not a number");
        }
        values.push_back(static_cast<float>(item.number));
    }
    return values;
}

const Json& require_array(const Json& node, const std::string& name) {
    if (node.type != Json::Type::Array) {
        throw std::runtime_error(name + " is not an array");
    }
    return node;
}

}  // namespace

std::vector<float> featurize(const Json& scenario) {
    const Json& states = require_array(scenario.at("ego").at("states"), "ego.states");
    if (states.array.size() < 2) {
        throw std::runtime_error("ego trajectory is too short");
    }
    const std::vector<int> indices = sample_indices(static_cast<int>(states.array.size()), 16);
    const double origin_x = states.at(0).at("x").number;
    const double origin_y = states.at(0).at("y").number;
    std::vector<float> features;
    features.reserve(80);
    for (int index : indices) {
        const Json& state = states.at(static_cast<std::size_t>(index));
        features.push_back(static_cast<float>(state.at("x").number - origin_x));
        features.push_back(static_cast<float>(state.at("y").number - origin_y));
        features.push_back(static_cast<float>(state.at("vx").number));
        features.push_back(static_cast<float>(state.at("vy").number));
        features.push_back(static_cast<float>(state.at("heading").number));
    }
    return features;
}

std::string scenario_label(const Json& scenario) {
    auto labels = scenario.object.find("labels");
    if (labels != scenario.object.end() && labels->second.type == Json::Type::Object) {
        auto typed = labels->second.object.find("scenario_type");
        if (typed != labels->second.object.end() && typed->second.type == Json::Type::String) {
            return typed->second.text;
        }
    }
    const Json& declared = scenario.at("scenario_type");
    if (declared.type != Json::Type::String) {
        throw std::runtime_error("scenario_type is not a string");
    }
    return declared.text;
}

std::string scenario_id(const Json& scenario) {
    const Json& identifier = scenario.at("scenario_id");
    if (identifier.type != Json::Type::String) {
        throw std::runtime_error("scenario_id is not a string");
    }
    return identifier.text;
}

BaselineModel load_model(const Json& weights) {
    BaselineModel model;
    if (weights.at("model_name").type != Json::Type::String) {
        throw std::runtime_error("model_name is not a string");
    }
    model.model_name = weights.at("model_name").text;
    model.input_dim = static_cast<int>(weights.at("input_dim").number);
    const Json& names = require_array(weights.at("class_names"), "class_names");
    for (const Json& name : names.array) {
        if (name.type != Json::Type::String) {
            throw std::runtime_error("class name is not a string");
        }
        model.class_names.push_back(name.text);
    }
    model.mean = as_float_vector(weights.at("mean"), static_cast<std::size_t>(model.input_dim));
    model.stddev = as_float_vector(weights.at("std"), static_cast<std::size_t>(model.input_dim));
    const Json& layers = require_array(weights.at("layers"), "layers");
    int expected_in = model.input_dim;
    for (std::size_t layer_index = 0; layer_index < layers.array.size(); ++layer_index) {
        const Json& layer_json = layers.at(layer_index);
        LinearLayer layer;
        layer.in_features = static_cast<int>(layer_json.at("in_features").number);
        layer.out_features = static_cast<int>(layer_json.at("out_features").number);
        if (layer.in_features != expected_in) {
            throw std::runtime_error("layer input width does not match the previous output");
        }
        layer.weight = as_float_vector(layer_json.at("weight"),
                                        static_cast<std::size_t>(layer.in_features) * static_cast<std::size_t>(layer.out_features));
        layer.bias = as_float_vector(layer_json.at("bias"), static_cast<std::size_t>(layer.out_features));
        expected_in = layer.out_features;
        model.layers.push_back(std::move(layer));
    }
    if (model.layers.empty() || model.layers.back().out_features != static_cast<int>(model.class_names.size())) {
        throw std::runtime_error("final layer width does not match class names");
    }
    return model;
}

std::string BaselineModel::predict(const Json& scenario) const {
    std::vector<float> activation = featurize(scenario);
    if (static_cast<int>(activation.size()) != input_dim) {
        throw std::runtime_error("feature width does not match the model");
    }
    for (int i = 0; i < input_dim; ++i) {
        activation[static_cast<std::size_t>(i)] =
            (activation[static_cast<std::size_t>(i)] - mean[static_cast<std::size_t>(i)]) /
            stddev[static_cast<std::size_t>(i)];
    }
    for (std::size_t layer_index = 0; layer_index < layers.size(); ++layer_index) {
        const LinearLayer& layer = layers[layer_index];
        std::vector<float> next(static_cast<std::size_t>(layer.out_features), 0.0f);
        const bool relu = layer_index + 1 != layers.size();
        for (int out = 0; out < layer.out_features; ++out) {
            float sum = layer.bias[static_cast<std::size_t>(out)];
            const float* row = layer.weight.data() + static_cast<std::size_t>(out) * static_cast<std::size_t>(layer.in_features);
            for (int in = 0; in < layer.in_features; ++in) {
                sum += row[in] * activation[static_cast<std::size_t>(in)];
            }
            if (relu && sum < 0.0f) {
                sum = 0.0f;
            }
            next[static_cast<std::size_t>(out)] = sum;
        }
        activation.swap(next);
    }
    int best = 0;
    float best_value = activation[0];
    for (int i = 1; i < static_cast<int>(activation.size()); ++i) {
        if (activation[static_cast<std::size_t>(i)] > best_value) {
            best_value = activation[static_cast<std::size_t>(i)];
            best = i;
        }
    }
    return class_names[static_cast<std::size_t>(best)];
}

}  // namespace plannerrl

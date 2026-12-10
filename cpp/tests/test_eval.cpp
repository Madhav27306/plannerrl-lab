#include "plannerrl/json.hpp"
#include "plannerrl/metrics.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL " << message << "\n";
        ++failures;
    }
}

void test_json_round_trip_shape() {
    const plannerrl::Json value = plannerrl::parse_json(R"({"a":[1,"x",true,null],"b":-2.5e1})");
    expect(value.at("a").at(0).number == 1.0, "number");
    expect(value.at("a").at(1).text == "x", "string");
    expect(value.at("a").at(2).boolean, "bool");
    expect(value.at("a").at(3).type == plannerrl::Json::Type::Null, "null");
    expect(value.at("b").number == -25.0, "exponent");
}

void test_sample_indices_match_python() {
    const std::vector<int> indices = plannerrl::sample_indices(81, 16);
    const std::vector<int> expected = {0, 5, 11, 16, 21, 27, 32, 37, 43, 48, 53, 59, 64, 69, 75, 80};
    expect(indices == expected, "sample indices");
}

void test_accuracy_breakdown() {
    const std::vector<std::string> classes = {"lane_following", "lane_change", "intersection_approach", "pullover"};
    const std::vector<std::string> truth = {"lane_following", "lane_following", "pullover", "intersection_approach"};
    const std::vector<std::string> predicted = {"lane_following", "lane_change", "pullover", "intersection_approach"};
    const plannerrl::AccuracyReport report = plannerrl::compute_accuracy(truth, predicted, classes);
    expect(report.num_correct == 3, "num_correct");
    expect(report.num_scenarios == 4, "num_scenarios");
    expect(report.accuracy() == 0.75, "accuracy");
    expect(report.per_scenario_type.at("lane_following").correct == 1, "lane following correct");
    expect(report.per_scenario_type.at("lane_following").total == 2, "lane following total");
    expect(report.per_scenario_type.at("lane_change").total == 0, "lane change absent");
    expect(report.per_scenario_type.at("pullover").correct == 1, "pullover correct");
    expect(report.per_scenario_type.at("intersection_approach").accuracy() == 1.0, "intersection accuracy");
}

}  // namespace

int main() {
    try {
        test_json_round_trip_shape();
        test_sample_indices_match_python();
        test_accuracy_breakdown();
    } catch (const std::exception& error) {
        std::cerr << "exception " << error.what() << "\n";
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "plannerrl_eval_tests passed\n";
    return 0;
}

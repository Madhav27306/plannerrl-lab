#include "plannerrl/metrics.hpp"
#include "plannerrl/model.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

struct Options {
    std::string scenarios;
    std::string weights;
    std::string reference;
    std::string split = "test";
    std::string out;
    int repeats = 100;
};

Options parse_args(int argc, char** argv) {
    Options options;
    auto need = [&](int& index, const std::string& flag) {
        if (index + 1 >= argc) {
            throw std::runtime_error("missing value for " + flag);
        }
        return std::string(argv[++index]);
    };
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--scenarios") {
            options.scenarios = need(i, arg);
        } else if (arg == "--weights") {
            options.weights = need(i, arg);
        } else if (arg == "--reference") {
            options.reference = need(i, arg);
        } else if (arg == "--split") {
            options.split = need(i, arg);
        } else if (arg == "--out") {
            options.out = need(i, arg);
        } else if (arg == "--repeats") {
            options.repeats = std::stoi(need(i, arg));
        } else if (arg == "--help") {
            std::cout
                << "Usage: plannerrl_eval --scenarios FILE --weights FILE [--reference FILE] "
                   "[--split test] [--out FILE] [--repeats N]\n";
            std::exit(0);
        } else {
            throw std::runtime_error("unknown argument " + arg);
        }
    }
    if (options.scenarios.empty() || options.weights.empty()) {
        throw std::runtime_error("--scenarios and --weights are required");
    }
    if (options.repeats < 1) {
        throw std::runtime_error("--repeats must be >= 1");
    }
    return options;
}

void write_report(const std::string& path,
                  const std::string& split,
                  const plannerrl::AccuracyReport& report,
                  const std::vector<std::string>& class_names,
                  bool matches_reference,
                  double mean_us,
                  double p50_us,
                  double total_ms,
                  int repeats) {
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("could not write " + path);
    }
    output << std::setprecision(17);
    output << "{\n";
    output << "  \"split\": \"" << split << "\",\n";
    output << "  \"accuracy\": " << report.accuracy() << ",\n";
    output << "  \"num_correct\": " << report.num_correct << ",\n";
    output << "  \"num_scenarios\": " << report.num_scenarios << ",\n";
    output << "  \"matches_reference\": " << (matches_reference ? "true" : "false") << ",\n";
    output << "  \"per_scenario_type\": {\n";
    for (std::size_t i = 0; i < class_names.size(); ++i) {
        const auto& name = class_names[i];
        const auto& row = report.per_scenario_type.at(name);
        output << "    \"" << name << "\": {\"correct\": " << row.correct << ", \"total\": " << row.total
               << ", \"accuracy\": " << row.accuracy() << "}";
        output << (i + 1 == class_names.size() ? "\n" : ",\n");
    }
    output << "  },\n";
    output << "  \"latency\": {\n";
    output << "    \"repeats\": " << repeats << ",\n";
    output << "    \"total_inference_ms\": " << total_ms << ",\n";
    output << "    \"mean_scenario_us\": " << mean_us << ",\n";
    output << "    \"p50_scenario_us\": " << p50_us << "\n";
    output << "  }\n";
    output << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_args(argc, argv);
        const plannerrl::BaselineModel model = plannerrl::load_model(plannerrl::parse_json(plannerrl::read_file(options.weights)));
        const std::vector<plannerrl::Json> scenarios = plannerrl::parse_jsonl(plannerrl::read_file(options.scenarios));
        if (scenarios.empty()) {
            throw std::runtime_error("scenario file is empty");
        }

        using clock = std::chrono::steady_clock;
        std::vector<double> samples_us;
        samples_us.reserve(static_cast<std::size_t>(options.repeats) * scenarios.size());
        std::vector<std::string> predicted(scenarios.size());
        std::vector<std::string> truth(scenarios.size());
        for (int repeat = 0; repeat < options.repeats; ++repeat) {
            for (std::size_t i = 0; i < scenarios.size(); ++i) {
                const auto start = clock::now();
                std::string label = model.predict(scenarios[i]);
                const auto stop = clock::now();
                const double usec = std::chrono::duration<double, std::micro>(stop - start).count();
                samples_us.push_back(usec);
                if (repeat + 1 == options.repeats) {
                    predicted[i] = std::move(label);
                    truth[i] = plannerrl::scenario_label(scenarios[i]);
                }
            }
        }

        const plannerrl::AccuracyReport report = plannerrl::compute_accuracy(truth, predicted, model.class_names);
        const bool have_reference = !options.reference.empty();
        bool matches_reference = true;
        if (have_reference) {
            const plannerrl::Json reference = plannerrl::parse_json(plannerrl::read_file(options.reference));
            const plannerrl::Json& block = reference.at(options.split);
            if (static_cast<int>(block.at("num_correct").number) != report.num_correct ||
                static_cast<int>(block.at("num_scenarios").number) != report.num_scenarios) {
                matches_reference = false;
            }
            for (const auto& name : model.class_names) {
                const plannerrl::Json& row = block.at("per_scenario_type").at(name);
                const auto& scored = report.per_scenario_type.at(name);
                if (static_cast<int>(row.at("correct").number) != scored.correct ||
                    static_cast<int>(row.at("total").number) != scored.total) {
                    matches_reference = false;
                }
            }
            std::map<std::string, std::pair<std::string, std::string>> reference_rows;
            for (const plannerrl::Json& item : block.at("predictions").array) {
                reference_rows[item.at("scenario_id").text] = {item.at("true").text, item.at("predicted").text};
            }
            if (static_cast<int>(reference_rows.size()) != report.num_scenarios) {
                matches_reference = false;
            }
            for (std::size_t i = 0; i < scenarios.size(); ++i) {
                const std::string id = plannerrl::scenario_id(scenarios[i]);
                auto found = reference_rows.find(id);
                if (found == reference_rows.end() || found->second.first != truth[i] || found->second.second != predicted[i]) {
                    matches_reference = false;
                }
            }
        }

        std::vector<double> sorted = samples_us;
        std::sort(sorted.begin(), sorted.end());
        double sum = 0.0;
        for (double sample : samples_us) {
            sum += sample;
        }
        const double mean_us = sum / static_cast<double>(samples_us.size());
        const double p50_us = sorted[sorted.size() / 2];
        const double total_ms = sum / 1000.0;
        if (!(mean_us > 0.0) || !(total_ms > 0.0)) {
            throw std::runtime_error("latency measurement was not positive");
        }

        std::cout << std::fixed << std::setprecision(3);
        std::cout << options.split << " accuracy " << report.accuracy() << " (" << report.num_correct << "/"
                  << report.num_scenarios << ")\n";
        for (const auto& name : model.class_names) {
            const auto& row = report.per_scenario_type.at(name);
            std::cout << "  " << name << ": " << row.correct << "/" << row.total << " (" << row.accuracy() << ")\n";
        }
        std::cout << "latency mean " << mean_us << " us/scenario (p50 " << p50_us << " us, " << options.repeats
                  << " repeats, total " << total_ms << " ms)\n";
        if (have_reference) {
            std::cout << "matches reference: " << (matches_reference ? "yes" : "no") << "\n";
        }

        if (!options.out.empty()) {
            write_report(options.out, options.split, report, model.class_names, matches_reference, mean_us, p50_us, total_ms,
                         options.repeats);
        }
        return have_reference && !matches_reference ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << "plannerrl_eval: " << error.what() << "\n";
        return 1;
    }
}

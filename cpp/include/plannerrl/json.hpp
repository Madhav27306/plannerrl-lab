#pragma once

#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace plannerrl {

struct Json {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string text;
    std::vector<Json> array;
    std::map<std::string, Json> object;

    const Json& at(const std::string& key) const;
    const Json& at(std::size_t index) const;
};

Json parse_json(const std::string& text);
std::string read_file(const std::string& path);
std::vector<Json> parse_jsonl(const std::string& text);

}  // namespace plannerrl

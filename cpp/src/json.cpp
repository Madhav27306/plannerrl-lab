#include "plannerrl/json.hpp"

#include <cctype>
#include <charconv>
#include <fstream>
#include <sstream>
#include <utility>

namespace plannerrl {
namespace {

class Parser {
   public:
    explicit Parser(const std::string& text) : text_(text) {}

    Json parse_document() {
        Json value = parse_value();
        skip();
        if (index_ != text_.size()) {
            fail("trailing data");
        }
        return value;
    }

   private:
    const std::string& text_;
    std::size_t index_ = 0;

    [[noreturn]] void fail(const std::string& message) const {
        throw std::runtime_error("json at " + std::to_string(index_) + ": " + message);
    }

    void skip() {
        while (index_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[index_]))) {
            ++index_;
        }
    }

    char peek() {
        skip();
        if (index_ >= text_.size()) {
            fail("unexpected end");
        }
        return text_[index_];
    }

    char get() {
        char value = peek();
        ++index_;
        return value;
    }

    void expect(char wanted) {
        char got = get();
        if (got != wanted) {
            fail(std::string("expected '") + wanted + "'");
        }
    }

    bool consume(char wanted) {
        if (peek() == wanted) {
            ++index_;
            return true;
        }
        return false;
    }

    Json parse_value() {
        char token = peek();
        if (token == '{') {
            return parse_object();
        }
        if (token == '[') {
            return parse_array();
        }
        if (token == '"') {
            Json value;
            value.type = Json::Type::String;
            value.text = parse_string();
            return value;
        }
        if (token == 't' || token == 'f') {
            return parse_bool();
        }
        if (token == 'n') {
            return parse_null();
        }
        if (token == '-' || std::isdigit(static_cast<unsigned char>(token))) {
            return parse_number();
        }
        fail("invalid value");
    }

    Json parse_object() {
        expect('{');
        Json value;
        value.type = Json::Type::Object;
        if (consume('}')) {
            return value;
        }
        while (true) {
            if (peek() != '"') {
                fail("object key must be a string");
            }
            std::string key = parse_string();
            expect(':');
            value.object.insert_or_assign(std::move(key), parse_value());
            if (consume('}')) {
                break;
            }
            expect(',');
        }
        return value;
    }

    Json parse_array() {
        expect('[');
        Json value;
        value.type = Json::Type::Array;
        if (consume(']')) {
            return value;
        }
        while (true) {
            value.array.push_back(parse_value());
            if (consume(']')) {
                break;
            }
            expect(',');
        }
        return value;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (index_ < text_.size()) {
            char ch = text_[index_++];
            if (ch == '"') {
                return out;
            }
            if (ch != '\\') {
                out.push_back(ch);
                continue;
            }
            if (index_ >= text_.size()) {
                fail("truncated escape");
            }
            char escaped = text_[index_++];
            switch (escaped) {
                case '"':
                case '\\':
                case '/':
                    out.push_back(escaped);
                    break;
                case 'b':
                    out.push_back('\b');
                    break;
                case 'f':
                    out.push_back('\f');
                    break;
                case 'n':
                    out.push_back('\n');
                    break;
                case 'r':
                    out.push_back('\r');
                    break;
                case 't':
                    out.push_back('\t');
                    break;
                case 'u':
                    out.push_back(parse_unicode_escape());
                    break;
                default:
                    fail("bad escape");
            }
        }
        fail("unterminated string");
    }

    char parse_unicode_escape() {
        if (index_ + 4 > text_.size()) {
            fail("short unicode escape");
        }
        int code = 0;
        for (int n = 0; n < 4; ++n) {
            char hex = text_[index_++];
            code <<= 4;
            if (hex >= '0' && hex <= '9') {
                code += hex - '0';
            } else if (hex >= 'a' && hex <= 'f') {
                code += hex - 'a' + 10;
            } else if (hex >= 'A' && hex <= 'F') {
                code += hex - 'A' + 10;
            } else {
                fail("bad unicode escape");
            }
        }
        if (code > 0x7F) {
            fail("only ascii unicode escapes are supported");
        }
        return static_cast<char>(code);
    }

    Json parse_bool() {
        skip();
        if (text_.compare(index_, 4, "true") == 0) {
            index_ += 4;
            Json value;
            value.type = Json::Type::Bool;
            value.boolean = true;
            return value;
        }
        if (text_.compare(index_, 5, "false") == 0) {
            index_ += 5;
            Json value;
            value.type = Json::Type::Bool;
            value.boolean = false;
            return value;
        }
        fail("invalid boolean");
    }

    Json parse_null() {
        skip();
        if (text_.compare(index_, 4, "null") != 0) {
            fail("invalid null");
        }
        index_ += 4;
        return Json{};
    }

    Json parse_number() {
        skip();
        const std::size_t start = index_;
        if (text_[index_] == '-') {
            ++index_;
        }
        if (index_ >= text_.size() || !std::isdigit(static_cast<unsigned char>(text_[index_]))) {
            fail("invalid number");
        }
        while (index_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[index_]))) {
            ++index_;
        }
        if (index_ < text_.size() && text_[index_] == '.') {
            ++index_;
            if (index_ >= text_.size() || !std::isdigit(static_cast<unsigned char>(text_[index_]))) {
                fail("invalid fraction");
            }
            while (index_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[index_]))) {
                ++index_;
            }
        }
        if (index_ < text_.size() && (text_[index_] == 'e' || text_[index_] == 'E')) {
            ++index_;
            if (index_ < text_.size() && (text_[index_] == '+' || text_[index_] == '-')) {
                ++index_;
            }
            if (index_ >= text_.size() || !std::isdigit(static_cast<unsigned char>(text_[index_]))) {
                fail("invalid exponent");
            }
            while (index_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[index_]))) {
                ++index_;
            }
        }
        double number = 0.0;
        const char* first = text_.data() + start;
        const char* last = text_.data() + index_;
        auto parsed = std::from_chars(first, last, number);
        if (parsed.ec != std::errc() || parsed.ptr != last) {
            fail("could not parse number");
        }
        Json value;
        value.type = Json::Type::Number;
        value.number = number;
        return value;
    }
};

}  // namespace

const Json& Json::at(const std::string& key) const {
    if (type != Type::Object) {
        throw std::runtime_error("json value is not an object");
    }
    auto found = object.find(key);
    if (found == object.end()) {
        throw std::runtime_error("missing json key " + key);
    }
    return found->second;
}

const Json& Json::at(std::size_t index) const {
    if (type != Type::Array) {
        throw std::runtime_error("json value is not an array");
    }
    if (index >= array.size()) {
        throw std::runtime_error("json index out of range");
    }
    return array[index];
}

Json parse_json(const std::string& text) {
    return Parser(text).parse_document();
}

std::string read_file(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("could not open " + path);
    }
    std::ostringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
}

std::vector<Json> parse_jsonl(const std::string& text) {
    std::vector<Json> rows;
    std::size_t start = 0;
    while (start < text.size()) {
        std::size_t end = text.find('\n', start);
        if (end == std::string::npos) {
            end = text.size();
        }
        std::size_t cursor = start;
        while (cursor < end && std::isspace(static_cast<unsigned char>(text[cursor]))) {
            ++cursor;
        }
        if (cursor < end) {
            rows.push_back(parse_json(text.substr(start, end - start)));
        }
        start = end + 1;
    }
    return rows;
}

}  // namespace plannerrl

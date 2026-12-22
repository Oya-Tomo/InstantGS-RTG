#pragma once
// A small JSON reader (objects, arrays, strings, numbers, true/false/null) for cameras.json and config.json.
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace igs::json {

struct Value {
    enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Value> arr;
    std::map<std::string, Value> obj;
    std::string name;

    [[noreturn]] void fail(const std::string& expected) const {
        constexpr const char* kinds[] = {"null", "a bool", "a number", "a string", "an array", "an object"};
        throw std::runtime_error(name + " must be " + expected + ", got " + kinds[kind]);
    }

    const Value& at(const std::string& key) const {
        auto it = obj.find(key);
        if (it == obj.end()) throw std::runtime_error(name + " key '" + key + "' must be present, got none");
        return it->second;
    }
    double number() const {
        if (kind != Number) fail("a number");
        return num;
    }
    const std::string& string() const {
        if (kind != String) fail("a string");
        return str;
    }
    const std::vector<Value>& array() const {
        if (kind != Array) fail("an array");
        return arr;
    }
};

class Parser {
public:
    Parser(const std::string& text, const std::string& file) : s_(text), file_(file + ": ") {}
    Value parse() {
        Value v = value("content");
        ws();
        if (i_ != s_.size()) fail("the end of the file");
        return v;
    }

private:
    const std::string& s_;
    const std::string file_;
    size_t i_ = 0;

    [[noreturn]] void fail(const std::string& what) const {
        throw std::runtime_error(file_ + "JSON at offset " + std::to_string(i_) + " must be " + what + ", got " +
                                 (i_ < s_.size() ? "'" + s_.substr(i_, 1) + "'" : "the end of the file"));
    }
    void ws() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) ++i_;
    }
    bool lit(const char* w) {
        size_t n = 0;
        while (w[n]) ++n;
        if (s_.compare(i_, n, w) != 0) return false;
        i_ += n;
        return true;
    }
    Value value(const std::string& name) {
        ws();
        if (i_ >= s_.size()) fail("a value");
        Value v;
        v.name = file_ + name;
        const char c = s_[i_];
        if (c == '{') {
            v.kind = Value::Object;
            ++i_;
            ws();
            if (i_ < s_.size() && s_[i_] == '}') { ++i_; return v; }
            for (;;) {
                ws();
                if (i_ >= s_.size() || s_[i_] != '"') fail("an object key");
                std::string k = string_body();
                ws();
                if (i_ >= s_.size() || s_[i_] != ':') fail("':'");
                ++i_;
                if (v.obj.count(k)) fail("the only value of key '" + k + "'");
                v.obj[k] = value(k);
                ws();
                if (i_ < s_.size() && s_[i_] == ',') { ++i_; continue; }
                if (i_ < s_.size() && s_[i_] == '}') { ++i_; return v; }
                fail("',' or '}'");
            }
        }
        if (c == '[') {
            v.kind = Value::Array;
            ++i_;
            ws();
            if (i_ < s_.size() && s_[i_] == ']') { ++i_; return v; }
            for (;;) {
                v.arr.push_back(value(name));
                ws();
                if (i_ < s_.size() && s_[i_] == ',') { ++i_; continue; }
                if (i_ < s_.size() && s_[i_] == ']') { ++i_; return v; }
                fail("',' or ']'");
            }
        }
        if (c == '"') { v.kind = Value::String; v.str = string_body(); return v; }
        if (lit("true")) { v.kind = Value::Bool; v.b = true; return v; }
        if (lit("false")) { v.kind = Value::Bool; v.b = false; return v; }
        if (lit("null")) return v;
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* begin = s_.c_str() + i_;
            char* end = nullptr;
            v.kind = Value::Number;
            v.num = std::strtod(begin, &end);
            if (end == begin) fail("a number");
            i_ += (size_t)(end - begin);
            return v;
        }
        fail("a value");
    }
    std::string string_body() {
        ++i_;
        std::string out;
        while (i_ < s_.size() && s_[i_] != '"') {
            char c = s_[i_++];
            if (c != '\\') { out += c; continue; }
            if (i_ >= s_.size()) fail("an escape character");
            c = s_[i_++];
            switch (c) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    if (i_ + 4 > s_.size()) fail("four hex digits");
                    unsigned cp = (unsigned)std::stoul(s_.substr(i_, 4), nullptr, 16);
                    i_ += 4;
                    if (cp >= 0xD800 && cp < 0xDC00 && i_ + 6 <= s_.size() && s_[i_] == '\\' && s_[i_ + 1] == 'u') {
                        unsigned lo = (unsigned)std::stoul(s_.substr(i_ + 2, 4), nullptr, 16);
                        i_ += 6;
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    utf8(out, cp);
                    break;
                }
                default: --i_; fail("an escape character");
            }
        }
        if (i_ >= s_.size()) fail("a closing '\"'");
        ++i_;
        return out;
    }
    static void utf8(std::string& out, unsigned cp) {
        if (cp < 0x80) out += (char)cp;
        else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) {
            out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F));
        } else {
            out += (char)(0xF0 | (cp >> 18)); out += (char)(0x80 | ((cp >> 12) & 0x3F));
            out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F));
        }
    }
};

inline Value parse(const std::string& text, const std::string& file) { return Parser(text, file).parse(); }

}  // namespace igs::json

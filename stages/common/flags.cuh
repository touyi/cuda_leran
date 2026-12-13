#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// 轻量级命令行参数解析器（零依赖，支持 --key=val / --key val / --bool / --no-bool / -h / --help）
class FlagParser {
public:
    void add(const std::string& name, int& target, const std::string& desc = "") {
        register_flag(name, "int", std::to_string(target), desc, false,
                      [&target](const std::string& val) { target = std::stoi(val); });
    }

    void add(const std::string& name, int64_t& target, const std::string& desc = "") {
        register_flag(name, "int64", std::to_string(target), desc, false,
                      [&target](const std::string& val) { target = std::stoll(val); });
    }

    void add(const std::string& name, size_t& target, const std::string& desc = "") {
        register_flag(name, "uint64", std::to_string(target), desc, false,
                      [&target](const std::string& val) { target = std::stoull(val); });
    }

    void add(const std::string& name, float& target, const std::string& desc = "") {
        register_flag(name, "float", std::to_string(target), desc, false,
                      [&target](const std::string& val) { target = std::stof(val); });
    }

    void add(const std::string& name, double& target, const std::string& desc = "") {
        register_flag(name, "double", std::to_string(target), desc, false,
                      [&target](const std::string& val) { target = std::stod(val); });
    }

    void add(const std::string& name, std::string& target, const std::string& desc = "") {
        register_flag(name, "string", target, desc, false,
                      [&target](const std::string& val) { target = val; });
    }

    void add(const std::string& name, bool& target, const std::string& desc = "") {
        register_flag(name, "bool", target ? "true" : "false", desc, true,
                      [&target](const std::string& val) {
                          if (val == "1" || val == "true" || val == "TRUE" || val == "on") {
                              target = true;
                          } else if (val == "0" || val == "false" || val == "FALSE" || val == "off") {
                              target = false;
                          } else {
                              throw std::invalid_argument("invalid bool: " + val);
                          }
                      });
    }

    void parse(int argc, char** argv) const {
        const char* prog = (argc > 0 && argv[0]) ? argv[0] : "program";
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "-h" || arg == "--help") {
                print_help(prog);
                std::exit(EXIT_SUCCESS);
            }
            if (arg.rfind("--", 0) != 0 || arg.size() <= 2) {
                std::fprintf(stderr, "[FlagParser] unexpected argument: %s\n", arg.c_str());
                print_help(prog);
                std::exit(EXIT_FAILURE);
            }

            std::string key;
            std::string val;
            bool has_eq = false;
            const size_t eq = arg.find('=');
            if (eq != std::string::npos) {
                key = arg.substr(2, eq - 2);
                val = arg.substr(eq + 1);
                has_eq = true;
            } else {
                key = arg.substr(2);
            }

            // 支持 --no-<bool_flag>
            if (!has_eq && key.rfind("no-", 0) == 0) {
                std::string real_key = key.substr(3);
                auto it = flags_.find(real_key);
                if (it != flags_.end() && it->second.is_bool) {
                    it->second.setter("false");
                    continue;
                }
            }

            auto it = flags_.find(key);
            if (it == flags_.end()) {
                std::fprintf(stderr, "[FlagParser] unknown flag: --%s\n", key.c_str());
                print_help(prog);
                std::exit(EXIT_FAILURE);
            }

            const auto& entry = it->second;
            if (entry.is_bool && !has_eq) {
                // 支持 `--verify`（默认 true）或 `--verify false`
                if (i + 1 < argc && is_bool_literal(argv[i + 1])) {
                    val = argv[++i];
                } else {
                    val = "true";
                }
            } else if (!has_eq) {
                if (i + 1 >= argc) {
                    std::fprintf(stderr, "[FlagParser] flag --%s requires a value\n", key.c_str());
                    std::exit(EXIT_FAILURE);
                }
                val = argv[++i];
            }

            try {
                entry.setter(val);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[FlagParser] invalid value '%s' for --%s (%s)\n",
                             val.c_str(), key.c_str(), e.what());
                std::exit(EXIT_FAILURE);
            }
        }
    }

    void print_help(const char* prog) const {
        std::printf("Usage: %s [options]\nOptions:\n", prog);
        for (const auto& name : order_) {
            const auto& f = flags_.at(name);
            std::printf("  --%-14s %-8s %s (default: %s)\n",
                        f.name.c_str(), f.type.c_str(), f.desc.c_str(), f.default_val.c_str());
        }
        std::printf("  -h, --help                Show this help message\n");
    }

private:
    struct FlagEntry {
        std::string name;
        std::string type;
        std::string default_val;
        std::string desc;
        bool is_bool = false;
        std::function<void(const std::string&)> setter;
    };

    static bool is_bool_literal(const std::string& s) {
        return s == "true" || s == "false" || s == "TRUE" || s == "FALSE" ||
               s == "0" || s == "1" || s == "on" || s == "off";
    }

    void register_flag(const std::string& name,
                       const std::string& type,
                       const std::string& default_val,
                       const std::string& desc,
                       bool is_bool,
                       std::function<void(const std::string&)> setter) {
        if (flags_.find(name) == flags_.end()) {
            order_.push_back(name);
        }
        flags_[name] = FlagEntry{name, type, default_val, desc, is_bool, std::move(setter)};
    }

    std::vector<std::string> order_;
    std::unordered_map<std::string, FlagEntry> flags_;
};

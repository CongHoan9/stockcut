// ============================================================================
// CoreEngine - Config Options & OptionsMap Implementation
// Stockfish ucioption.cpp Heritage
// ============================================================================
#include "config.h"

namespace stockcut {

// ----------------------------------------------------------------------------
// ConfigOption
// ----------------------------------------------------------------------------
ConfigOption::ConfigOption(const char* defaultVal, OnChange onChange, void* userData) noexcept
    : type_(OptionType::String), onChange_(onChange), userData_(userData) {
    if (defaultVal) {
        copy_cstr_bounded(defaultValue_.data(), CONFIG_OPTION_VAL_CAP, defaultVal);
        copy_cstr_bounded(currentValue_.data(), CONFIG_OPTION_VAL_CAP, defaultVal);
    }
}

ConfigOption::ConfigOption(double defaultVal, double minVal, double maxVal, OnChange onChange, void* userData) noexcept
    : doubleVal_(defaultVal), min_(minVal), max_(maxVal), type_(OptionType::Spin), onChange_(onChange), userData_(userData) {
    std::snprintf(defaultValue_.data(), CONFIG_OPTION_VAL_CAP, "%g", defaultVal);
    std::snprintf(currentValue_.data(), CONFIG_OPTION_VAL_CAP, "%g", defaultVal);
}

const char* ConfigOption::type_str() const noexcept {
    static_assert(static_cast<u32>(OptionType::String) == 0u &&
                  static_cast<u32>(OptionType::Spin)   == 1u &&
                  static_cast<u32>(OptionType::Check)  == 2u &&
                  static_cast<u32>(OptionType::Combo)  == 3u,
                  "OptionType dense ordinal LUT invariant");
    static constexpr MultiArray<const char*, 4> kTypeNames = {{ "string", "spin", "check", "combo" }};
    const u32 ord = static_cast<u32>(type_);
    return (ord < 4u) ? kTypeNames[ord] : "string";
}

bool ConfigOption::is_default() const noexcept {
    if (type_ == OptionType::Spin) {
        const double def = std::strtod(defaultValue_.data(), nullptr);
        return std::abs(doubleVal_ - def) < CONFIG_FLOAT_EPSILON;
    }
    if (type_ == OptionType::Check) {
        return boolVal_ == cstr_equal(defaultValue_.data(), "true");
    }
    return cstr_equal(currentValue_.data(), defaultValue_.data());
}

void ConfigOption::reset_to_default() noexcept {
    copy_cstr_bounded(currentValue_.data(), CONFIG_OPTION_VAL_CAP, defaultValue_.data());
    if (type_ == OptionType::Spin) {
        doubleVal_ = std::strtod(defaultValue_.data(), nullptr);
    } else if (type_ == OptionType::Check) {
        boolVal_ = cstr_equal(defaultValue_.data(), "true");
    }
    if (onChange_) onChange_(*this, userData_);
}

ConfigOption& ConfigOption::operator=(const char* val) noexcept {
    if (!val) return *this;
    if (!cstr_equal(currentValue_.data(), val)) {
        copy_cstr_bounded(currentValue_.data(), CONFIG_OPTION_VAL_CAP, val);
        if (type_ == OptionType::Spin) {
            double v = std::strtod(val, nullptr);
            if (min_ < max_) {
                v = clamp(v, min_, max_);
            }
            doubleVal_ = v;
            std::snprintf(currentValue_.data(), CONFIG_OPTION_VAL_CAP, "%g", v);
        } else if (type_ == OptionType::Check) {
            boolVal_ = (cstr_equal(val, "true") || cstr_equal(val, "1"));
        }
        if (onChange_) onChange_(*this, userData_);
    }
    return *this;
}

ConfigOption& ConfigOption::operator=(double val) noexcept {
    if (min_ < max_) {
        val = clamp(val, min_, max_);
    }
    if (std::abs(doubleVal_ - val) > CONFIG_FLOAT_EPSILON) {
        doubleVal_ = val;
        std::snprintf(currentValue_.data(), CONFIG_OPTION_VAL_CAP, "%g", val);
        if (onChange_) onChange_(*this, userData_);
    }
    return *this;
}

ConfigOption& ConfigOption::operator=(i32 val) noexcept {
    return operator=(static_cast<double>(val));
}

// ----------------------------------------------------------------------------
// ConfigOptionsMap
// ----------------------------------------------------------------------------
i32 ConfigOptionsMap::find_index(const char* name) const noexcept {
    if (!name || !*name) return -1;
    for (u32 i = 0; i < count_; ++i) {
        if (cstr_iequal(names_[i].data(), name)) return static_cast<i32>(i);
    }
    return -1;
}

void ConfigOptionsMap::init_defaults() noexcept {
    count_ = 0;
    add("aspectRatio", ConfigOption("16:9"));
    add("previewResolution", ConfigOption("1080"));
    add("viewport.x", ConfigOption(0.0, CONFIG_VIEWPORT_OFFSET_MIN, CONFIG_VIEWPORT_OFFSET_MAX));
    add("viewport.y", ConfigOption(0.0, CONFIG_VIEWPORT_OFFSET_MIN, CONFIG_VIEWPORT_OFFSET_MAX));
    add("viewport.zoom", ConfigOption(CONFIG_VIEWPORT_ZOOM_DEF, CONFIG_VIEWPORT_ZOOM_MIN, CONFIG_VIEWPORT_ZOOM_MAX));
}

bool ConfigOptionsMap::add(const char* name, const ConfigOption& opt) noexcept {
    if (!name || !*name) return false;
    ConfigOption* existing = find(name);
    if (existing) {
        *existing = opt;
        return true;
    }
    if (count_ >= MAX_OPTIONS) return false;

    copy_cstr_bounded(names_[count_].data(), CONFIG_OPTION_KEY_CAP, name);
    options_[count_] = opt;
    ++count_;
    return true;
}

ConfigOption* ConfigOptionsMap::find(const char* name) noexcept {
    const i32 idx = find_index(name);
    return (idx >= 0) ? &options_[static_cast<u32>(idx)] : nullptr;
}

const ConfigOption* ConfigOptionsMap::find(const char* name) const noexcept {
    const i32 idx = find_index(name);
    return (idx >= 0) ? &options_[static_cast<u32>(idx)] : nullptr;
}

ConfigOption& ConfigOptionsMap::operator[](const char* name) noexcept {
    ConfigOption* opt = find(name);
    if (opt) return *opt;
    add(name, ConfigOption(""));
    return options_[count_ - 1];
}

bool ConfigOptionsMap::set(const char* name, const char* value) noexcept {
    ConfigOption* opt = find(name);
    if (opt) {
        *opt = value;
        return true;
    }
    return add(name, ConfigOption(value));
}

bool ConfigOptionsMap::set(const char* name, double value) noexcept {
    ConfigOption* opt = find(name);
    if (opt) {
        *opt = value;
        return true;
    }
    return add(name, ConfigOption(value, CONFIG_DEFAULT_SPIN_MIN, CONFIG_DEFAULT_SPIN_MAX));
}

// ----------------------------------------------------------------------------
// HTML Serialization (<config ... />) — ZERO JSON!
// ----------------------------------------------------------------------------
u32 ConfigOptionsMap::to_config_html(char* outBuf, u32 maxLen) const noexcept {
    if (!outBuf || maxLen < 32u) return 0u;

    const ConfigOption* optRatio = find("aspectRatio");
    const ConfigOption* optRes   = find("previewResolution");
    const ConfigOption* optVx    = find("viewport.x");
    const ConfigOption* optVy    = find("viewport.y");
    const ConfigOption* optVz    = find("viewport.zoom");

    const char* ratio = optRatio ? optRatio->string_val() : "16:9";
    const char* res   = optRes ? optRes->string_val() : "1080";
    const i32 vx      = optVx ? optVx->int_val() : 0;
    const i32 vy      = optVy ? optVy->int_val() : 0;
    const i32 vz      = optVz ? optVz->int_val() : static_cast<i32>(CONFIG_VIEWPORT_ZOOM_DEF);

    const int written = std::snprintf(outBuf, maxLen,
        "<config aspect-ratio=\"%s\" preview-resolution=\"%s\" viewport-x=\"%d\" viewport-y=\"%d\" viewport-zoom=\"%d\"",
        ratio, res, vx, vy, vz
    );
    if (written < 0 || static_cast<u32>(written) >= maxLen) return 0u;
    u32 curLen = static_cast<u32>(written);

    for (u32 i = 0u; i < count_; ++i) {
        const char* nm = names_[i].data();
        if (cstr_iequal(nm, "aspectRatio") ||
            cstr_iequal(nm, "previewResolution") ||
            cstr_iequal(nm, "viewport.x") ||
            cstr_iequal(nm, "viewport.y") ||
            cstr_iequal(nm, "viewport.zoom") ||
            cstr_iequal(nm, "lyricSize")) {
            continue;
        }
        const ConfigOption& opt = options_[i];
        MultiArray<char, CONFIG_JSON_LINE_CAP> attrBuf;
        int lLen = 0;
        if (opt.type() == OptionType::Spin) {
            lLen = std::snprintf(attrBuf.data(), CONFIG_JSON_LINE_CAP, " %s=\"%g\"", nm, opt.double_val());
        } else if (opt.type() == OptionType::Check) {
            lLen = std::snprintf(attrBuf.data(), CONFIG_JSON_LINE_CAP, " %s=\"%s\"", nm, opt.bool_val() ? "true" : "false");
        } else {
            lLen = std::snprintf(attrBuf.data(), CONFIG_JSON_LINE_CAP, " %s=\"%s\"", nm, opt.string_val());
        }
        if (lLen > 0 && curLen + static_cast<u32>(lLen) + 5u < maxLen) {
            std::memcpy(outBuf + curLen, attrBuf.data(), static_cast<usize>(lLen));
            curLen += static_cast<u32>(lLen);
        }
    }
    if (curLen + 4u < maxLen) {
        std::memcpy(outBuf + curLen, " />\n", 4u);
        curLen += 4u;
        outBuf[curLen] = '\0';
    }
    return curLen;
}

bool ConfigOptionsMap::load_doc(const lang::DocArena& doc) noexcept {
    if (!doc.isObjectDocument()) return false;
    u32 cfgNode = INVALID_U32;
    if (!doc.field(doc.root(), "config", cfgNode) || !doc.isObject(cfgNode)) return false;

    MultiArray<char, CONFIG_OPTION_KEY_CAP> keyBuf;
    MultiArray<char, CONFIG_JSON_VAL_CAP> valBuf;
    u32 cur = doc.first_field(cfgNode);
    StringSpan kSp{};
    u32 vNode = INVALID_U32;
    while (doc.nextObjectField(cur, kSp, vNode)) {
        if (kSp.empty() || kSp.length >= CONFIG_OPTION_KEY_CAP) continue;
        std::memcpy(keyBuf.data(), kSp.data, kSp.length);
        keyBuf[kSp.length] = '\0';
        if (cstr_iequal(keyBuf.data(), "lyricSize")) continue;

        if (cstr_iequal(keyBuf.data(), "viewport") && doc.isObject(vNode)) {
            u32 subCur = doc.first_field(vNode);
            StringSpan sk{};
            u32 sv = INVALID_U32;
            MultiArray<char, CONFIG_OPTION_VAL_CAP> fullKey;
            while (doc.nextObjectField(subCur, sk, sv)) {
                u32 vLen = 0u;
                if (!doc.readStringValue(sv, valBuf.data(), CONFIG_JSON_VAL_CAP, vLen)) continue;
                std::snprintf(fullKey.data(), CONFIG_OPTION_VAL_CAP, "viewport.%.*s", static_cast<int>(sk.length), sk.data);
                set(fullKey.data(), valBuf.data());
            }
            continue;
        }
        u32 vLen = 0u;
        if (doc.readStringValue(vNode, valBuf.data(), CONFIG_JSON_VAL_CAP, vLen)) {
            set(keyBuf.data(), valBuf.data());
        }
    }
    return true;
}

bool ConfigOptionsMap::load_config_html(const char* htmlStr, u32 len) noexcept {
    if (!htmlStr || len == 0u) return false;
    lang::DocArena doc{};
    lang::LangDiag diag{};
    MultiArray<char, 128> msg{};
    if (!lang::compile_project_source(htmlStr, len, doc, diag, msg.data(), static_cast<u32>(msg.size()))) {
        return false;
    }
    return load_doc(doc);
}

} // namespace stockcut

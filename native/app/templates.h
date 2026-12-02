// ============================================================================
// CoreEngine - Hierarchical Template System (Stockfish Compact Arena + Bitmask)
// ============================================================================
#pragma once

#include "types.h"
#include "memory.h"
#include "ds.h"
#include "parse.h"
#include "timeline/bitboard.h"
#include "property/props.h"
#include "effect/monoid.h"
#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace stockcut {

// Compact 16-byte property payload stored lazily inside TemplateArena::propPool_
// Index 0 is the immutable empty Sentinel entry (0-if direct lookup!).
struct TemplatePropEntry {
    double numVal = 0.0;
    u32 strOffset = INVALID_U32;
    u16 strLen = 0;
    u8 isNumeric = 0;
};
static_assert(sizeof(TemplatePropEntry) == 16, "TemplatePropEntry must be 16 bytes");

class alignas(64) TemplateNode {
public:
    static constexpr u32 MAX_PROPS = prop::kPropSlots;
    static_assert((MAX_PROPS % 8u) == 0u && MAX_PROPS >= prop::STANDARD_PROP_COUNT,
                  "MAX_PROPS must cover prop::STANDARD_PROP_COUNT and stay 8x u16 SIMD128 aligned");

    MultiArray<char, 64> id;
    MultiArray<char, 32> type;
    u32 uid = 0;

    // Never nullptr once initialized: rootless templates point to TemplateArena::root_sentinel()!
    TemplateNode* parent = nullptr;
    DefaultSlotMask assignedSlotsBB;
    DefaultSlotMask allDependentSlotsBB;

    prop::PropMask definedMask;
    prop::PropMask resolvedMask;
    prop::PropMask importantMask;
    prop::PropMask resolvedImportantMask;
    alignas(16) MultiArray<u16, MAX_PROPS> definedEntryIdx;
    alignas(16) MultiArray<u16, MAX_PROPS> resolvedEntryIdx;
    EffectPipeline ownFxPipeline;
    EffectPipeline bakedFxPipeline;

    template <AnyGroup GroupT>
    inline void set_baked_fx_group(const GroupT& grp) noexcept {
        if constexpr (std::is_same_v<typename GroupT::value_type, UberFx>) {
            ownFxPipeline.group = grp;
            bakedFxPipeline.group = grp;
        }
    }

    [[nodiscard]] inline const EffectPipeline& get_baked_fx_pipeline() const noexcept {
        return bakedFxPipeline;
    }

    [[nodiscard]] inline const EffectGroup& get_baked_fx_group() const noexcept {
        return bakedFxPipeline.group;
    }

    inline void clear(TemplateNode* rootSentinel = nullptr) noexcept {
        id[0] = '\0';
        type[0] = '\0';
        uid = 0;
        parent = rootSentinel ? rootSentinel : this;
        assignedSlotsBB.clear();
        allDependentSlotsBB.clear();
        definedMask.clear();
        resolvedMask.clear();
        importantMask.clear();
        resolvedImportantMask.clear();
        std::memset(definedEntryIdx.data(), 0, sizeof(u16) * MAX_PROPS);
        std::memset(resolvedEntryIdx.data(), 0, sizeof(u16) * MAX_PROPS);
        ownFxPipeline.reset();
        bakedFxPipeline.reset();
    }

    template <bool IsNumeric>
    void set_defined_property(prop::PropertyId propId, const char* propName, const char* propVal, double num = 0.0, bool isImportant = false) noexcept;

    [[nodiscard]] inline bool is_resolved_important(prop::PropertyId propId) const noexcept {
        return (propId < MAX_PROPS) && resolvedImportantMask.test_bit(propId);
    }

    // Pure Data-Plane Overwrite ("Ghi De"): 0 if, 0 ancestor loop, SIMD128 !important precedence!
    // winDef = definedMask & (~p.resolvedImportantMask | importantMask): parent !important blocks normal child override.
    inline void overwrite_from_parent() noexcept {
        const TemplateNode& p = *this->parent;
        const prop::PropMask winDef = definedMask & (~p.resolvedImportantMask | importantMask);
        resolvedMask = p.resolvedMask | definedMask;
        resolvedImportantMask = p.resolvedImportantMask | importantMask;
#if defined(__wasm_simd128__)
        const v128_t vBit  = wasm_i16x8_make(1, 2, 4, 8, 16, 32, 64, 128);
        const v128_t vZero = wasm_i16x8_splat(0);
        #pragma clang loop unroll(full)
        for (u32 i = 0u; i < MAX_PROPS; i += 8u) {
            const u64 w = winDef.words[i >> 6u];
            const i16 byteVal = static_cast<i16>((w >> (i & 63u)) & 0xFFu);
            const v128_t laneMask = wasm_i16x8_ne(wasm_v128_and(wasm_i16x8_splat(byteVal), vBit), vZero);
            const v128_t vDef = wasm_v128_load(&definedEntryIdx[i]);
            const v128_t vPar = wasm_v128_load(&p.resolvedEntryIdx[i]);
            wasm_v128_store(&resolvedEntryIdx[i], wasm_v128_bitselect(vDef, vPar, laneMask));
        }
#else
        #pragma clang loop unroll(full)
        for (u32 i = 0u; i < MAX_PROPS; ++i) {
            const u16 sel = static_cast<u16>(0u - static_cast<u32>((winDef.words[i >> 6u] >> (i & 63u)) & 1ULL));
            resolvedEntryIdx[i] = static_cast<u16>((definedEntryIdx[i] & sel) | (p.resolvedEntryIdx[i] & ~sel));
        }
#endif
        bakedFxPipeline = ownFxPipeline;
        if (!p.bakedFxPipeline.is_identity()) {
            bakedFxPipeline << p.bakedFxPipeline;
        }
    }

    template <prop::PropertyId PropId>
    [[nodiscard]] const TemplatePropEntry& resolved_entry() const noexcept;

    [[nodiscard]] const TemplatePropEntry* get_resolved(prop::PropertyId propId) const noexcept;
    [[nodiscard]] const char* get_resolved_string(prop::PropertyId propId, const char* defaultVal = "") const noexcept;
    [[nodiscard]] double get_resolved_number(prop::PropertyId propId, double defaultVal = 0.0) const noexcept;
};

class TemplateArena {
public:
    static constexpr u32 MAX_TEMPLATES = 128u;
    static constexpr u32 kPlacedWords  = (MAX_TEMPLATES + 64u) / 64u;
    static constexpr u32 INITIAL_PROP_CAP = 512u;
    static constexpr u32 INITIAL_STR_CAP  = 16384u;

    static TemplateArena& instance() noexcept;

    void reset() noexcept;
    TemplateNode* root_sentinel() noexcept { return &templates_[0]; }
    TemplateNode* allocate_template(const char* name, const char* type = "") noexcept;
    TemplateNode* find_template(const char* name) noexcept;
    const TemplateNode* find_template(const char* name) const noexcept;
    bool link_parent(TemplateNode* child, TemplateNode* parent) noexcept;
    void bake_all_templates() noexcept;
    bool update_template_diff_core(TemplateNode* target, DefaultSlotMask& outMutatedSlots) noexcept;
    template <typename MaskT = prop::PropMask>
    inline bool update_template_diff(TemplateNode* target, const MaskT&, DefaultSlotMask& outMutatedSlots) noexcept {
        return update_template_diff_core(target, outMutatedSlots);
    }

    u16 alloc_prop_entry(const char* propVal, bool isNumeric, double numVal) noexcept;
    // Direct 0-if Sentinel Read: index 0 always points to valid empty TemplatePropEntry!
    [[nodiscard]] [[gnu::always_inline]] const TemplatePropEntry& entry_direct(u16 idx) const noexcept {
        return propPool_[idx];
    }
    const TemplatePropEntry* entry_at(u16 idx) const noexcept {
        return (idx != 0u && idx < propCount_) ? &propPool_[idx] : nullptr;
    }
    const char* string_at(u32 offset) const noexcept {
        return (offset < strCursor_ && strPool_) ? (strPool_.get() + offset) : "";
    }

    u32 count() const noexcept { return count_; }
    TemplateNode* get(u32 idx) noexcept { return (idx < count_) ? &templates_[idx + 1u] : nullptr; }
    const TemplateNode* get(u32 idx) const noexcept { return (idx < count_) ? &templates_[idx + 1u] : nullptr; }

private:
    TemplateArena() noexcept { reset(); }
    void rebuild_topo_order() noexcept;
    // Slot 0 = immutable Root Sentinel; user templates live in [1 .. count_].
    MultiArray<TemplateNode, MAX_TEMPLATES + 1u> templates_;
    MultiArray<u16, MAX_TEMPLATES> topoOrder_;
    u32 count_ = 0;
    u32 topoCount_ = 0;
    AlignedPtr<TemplatePropEntry[]> propPool_;
    u32 propCap_ = 0;
    u32 propCount_ = 0;
    AlignedPtr<char[]> strPool_;
    u32 strCap_ = 0;
    u32 strCursor_ = 0;
};

template <bool IsNumeric>
inline void TemplateNode::set_defined_property(prop::PropertyId propId, const char* /*propName*/, const char* propVal, double num, bool isImportant) noexcept {
    if (propId >= MAX_PROPS) return;
    if (definedMask.test_bit(propId) && importantMask.test_bit(propId) && !isImportant) return;
    const u16 idx = TemplateArena::instance().alloc_prop_entry(propVal, IsNumeric, IsNumeric ? num : 0.0);
    if (idx == 0u) return;
    definedMask.set_bit(propId);
    if (isImportant) importantMask.set_bit(propId);
    definedEntryIdx[propId] = idx;
}

template <prop::PropertyId PropId>
inline const TemplatePropEntry& TemplateNode::resolved_entry() const noexcept {
    static_assert(PropId < MAX_PROPS, "TemplateNode::resolved_entry PropId out of bounds");
    return TemplateArena::instance().entry_direct(resolvedEntryIdx[PropId]);
}

inline const TemplatePropEntry* TemplateNode::get_resolved(prop::PropertyId propId) const noexcept {
    if (propId >= MAX_PROPS) return nullptr;
    return TemplateArena::instance().entry_at(resolvedEntryIdx[propId]);
}

inline const char* TemplateNode::get_resolved_string(prop::PropertyId propId, const char* defaultVal) const noexcept {
    const TemplatePropEntry* e = get_resolved(propId);
    if (!e || e->strOffset == INVALID_U32 || e->strLen == 0) return defaultVal;
    return TemplateArena::instance().string_at(e->strOffset);
}

inline double TemplateNode::get_resolved_number(prop::PropertyId propId, double defaultVal) const noexcept {
    const TemplatePropEntry* e = get_resolved(propId);
    return (e && e->isNumeric) ? e->numVal : defaultVal;
}

} // namespace stockcut

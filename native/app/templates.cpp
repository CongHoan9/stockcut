// ============================================================================
// CoreEngine - Hierarchical Template System Implementation
// ============================================================================
#include "templates.h"
#include <cstring>

namespace stockcut {

void TemplateArena::reset() noexcept {
    templates_[0].clear(&templates_[0], this);
    count_ = 0;
    topoCount_ = 0;
    if (!propPool_) {
        propPool_ = make_unique_aligned_uninit<TemplatePropEntry[]>(INITIAL_PROP_CAP);
        propCap_ = propPool_ ? INITIAL_PROP_CAP : 0u;
    }
    if (propPool_) {
        propPool_[0] = { 0.0, INVALID_U32, 0u, 0u }; // Sentinel entry at index 0
        propCount_ = 1u;
    } else {
        propCount_ = 0u;
    }
    strCursor_ = 0;
}

void TemplateArena::swap_with(TemplateArena& o) noexcept {
    const u32 maxCnt = (count_ > o.count_) ? count_ : o.count_;
    auto rebind = [](TemplateArena& dst, const TemplateArena& oldBase, u32 n) noexcept {
        for (u32 i = 0u; i <= n && i <= MAX_TEMPLATES; ++i) {
            TemplateNode& nd = dst.templates_[i];
            if (nd.parent >= &oldBase.templates_[0] && nd.parent <= &oldBase.templates_[MAX_TEMPLATES]) {
                const usize idx = static_cast<usize>(nd.parent - &oldBase.templates_[0]);
                nd.parent = &dst.templates_[idx];
            } else {
                nd.parent = &dst.templates_[0];
            }
            nd.owner = &dst;
        }
    };
    for (u32 i = 0u; i <= maxCnt && i <= MAX_TEMPLATES; ++i) {
        std::swap(templates_[i], o.templates_[i]);
    }
    std::swap(topoOrder_, o.topoOrder_);
    std::swap(count_, o.count_);
    std::swap(topoCount_, o.topoCount_);
    std::swap(propPool_, o.propPool_);
    std::swap(propCap_, o.propCap_);
    std::swap(propCount_, o.propCount_);
    std::swap(strPool_, o.strPool_);
    std::swap(strCap_, o.strCap_);
    std::swap(strCursor_, o.strCursor_);
    rebind(*this, o, count_);
    rebind(o, *this, o.count_);
}

u16 TemplateArena::alloc_prop_entry(const char* propVal, bool isNumeric, double numVal) noexcept {
    if (propCount_ >= 65534u) return 0u;
    if (propCount_ >= propCap_) {
        const u32 newCap = (propCap_ == 0u) ? INITIAL_PROP_CAP : (propCap_ * 2u);
        AlignedPtr<TemplatePropEntry[]> next = make_unique_aligned_uninit<TemplatePropEntry[]>(newCap);
        if (!next) return 0u;
        if (propPool_ && propCount_ > 0u) {
            std::memcpy(next.get(), propPool_.get(), static_cast<usize>(propCount_) * sizeof(TemplatePropEntry));
        } else {
            next[0] = { 0.0, INVALID_U32, 0u, 0u };
            propCount_ = 1u;
        }
        propPool_ = std::move(next);
        propCap_ = newCap;
    }

    const u32 valLen = (propVal && propVal[0]) ? static_cast<u32>(std::strlen(propVal)) : 0u;
    u32 strOff = INVALID_U32;
    if (valLen > 0u) {
        const u32 needed = strCursor_ + valLen + 1u;
        if (needed > strCap_) {
            u32 newCap = (strCap_ == 0u) ? INITIAL_STR_CAP : strCap_;
            while (newCap < needed) newCap *= 2u;
            AlignedPtr<char[]> nextStr = make_unique_aligned_uninit<char[]>(newCap);
            if (!nextStr) return 0u;
            if (strPool_ && strCursor_ > 0u) {
                std::memcpy(nextStr.get(), strPool_.get(), strCursor_);
            }
            strPool_ = std::move(nextStr);
            strCap_ = newCap;
        }
        strOff = strCursor_;
        std::memcpy(strPool_.get() + strOff, propVal, valLen + 1u);
        strCursor_ = needed;
    }

    const u16 idx = static_cast<u16>(propCount_++);
    TemplatePropEntry& e = propPool_[idx];
    e.numVal = isNumeric ? numVal : 0.0;
    e.strOffset = strOff;
    e.strLen = static_cast<u16>(valLen <= 0xFFFFu ? valLen : 0xFFFFu);
    e.isNumeric = isNumeric ? 1u : 0u;
    return idx;
}

TemplateNode* TemplateArena::allocate_template(const char* name, const char* type) noexcept {
    if (name && name[0]) {
        if (TemplateNode* existing = find_template(name)) return existing;
    }
    if (count_ >= MAX_TEMPLATES) return nullptr;
    const u32 slotIdx = ++count_;
    TemplateNode* node = &templates_[slotIdx];
    node->clear(&templates_[0], this);
    node->uid = slotIdx;
    copy_cstr_bounded(node->id.data(), node->id.size(), name);
    copy_cstr_bounded(node->type.data(), node->type.size(), type);
    return node;
}

TemplateNode* TemplateArena::find_template(const char* name) noexcept {
    return const_cast<TemplateNode*>(static_cast<const TemplateArena*>(this)->find_template(name));
}

const TemplateNode* TemplateArena::find_template(const char* name) const noexcept {
    if (!name || !name[0]) return nullptr;
    for (const TemplateNode* p = &templates_[1], *const end = p + count_; p < end; ++p) {
        if (cstr_equal(p->id.data(), name)) return p;
    }
    return nullptr;
}

bool TemplateArena::link_parent(TemplateNode* child, TemplateNode* parent) noexcept {
    if (!child || child == &templates_[0]) return false;
    TemplateNode* const root = &templates_[0];
    TemplateNode* const targetParent = parent ? parent : root;
    for (TemplateNode* check = targetParent; check != root; check = check->parent) {
        if (check == child) return false;
    }
    child->parent = targetParent;
    return true;
}

void TemplateArena::rebuild_topo_order() noexcept {
    topoCount_ = 0u;
    Mask<u64[kPlacedWords]> placed;
    placed.set_bit(0u); // Root sentinel always placed first
    for (u32 pass = 0u; pass < count_ && topoCount_ < count_; ++pass) {
        bool progressed = false;
        for (u32 idx = 1u; idx <= count_; ++idx) {
            if (placed.test_bit(idx)) continue;
            const u32 pIdx = static_cast<u32>(templates_[idx].parent - templates_.data());
            if (placed.test_bit(pIdx)) {
                topoOrder_[topoCount_++] = static_cast<u16>(idx);
                placed.set_bit(idx);
                progressed = true;
            }
        }
        if (!progressed) break;
    }
}

void TemplateArena::bake_all_templates() noexcept {
    rebuild_topo_order();
    // Forward topological sweep: every node unconditionally overwrites from its already-resolved parent (0 if, 0 ancestor loop!)
    for (u32 i = 0u; i < topoCount_; ++i) {
        TemplateNode& node = templates_[topoOrder_[i]];
        node.overwrite_from_parent();
        node.allDependentSlotsBB = node.assignedSlotsBB;
    }
    // Reverse topological sweep: accumulate child dependent slots directly into immediate parent (0 ancestor loop!)
    for (u32 i = topoCount_; i > 0u; --i) {
        TemplateNode& node = templates_[topoOrder_[i - 1u]];
        node.parent->allDependentSlotsBB |= node.allDependentSlotsBB;
    }
    templates_[0].allDependentSlotsBB.clear();
}

bool TemplateArena::update_template_diff_core(TemplateNode* target, DefaultSlotMask& outMutatedSlots) noexcept {
    if (!target || target == &templates_[0]) return false;
    if (topoCount_ != count_) rebuild_topo_order();
    outMutatedSlots |= target->allDependentSlotsBB;
    // Flat topological overwrite pass: 0 ancestor loops, 0 per-property ifs!
    for (u32 i = 0u; i < topoCount_; ++i) {
        templates_[topoOrder_[i]].overwrite_from_parent();
    }
    return true;
}

} // namespace stockcut

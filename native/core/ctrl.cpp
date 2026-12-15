// ============================================================================
// native/core/ctrl.cpp
// CORE CONTROL REGISTRY & 16-HOOK FLATTENED OVERRIDE ENGINE
// ----------------------------------------------------------------------------
// Supports single inheritance (baseId) + 4 override ops (CtrlReg::Op):
//   - Replace: discard ancestor chain, run own hook only
//   - Before : run own hook first, then ancestor chain
//   - After  : run ancestor chain first, then own hook
//   - Detach : suppress ancestor hook completely (0 hot-path overhead!)
// Flattened into a 4-stage static chain per hook during Cold-Path bake().
// ============================================================================
#include "ctrl.h"

namespace stockcut {

namespace {

template <usize N>
inline void copy_name(MultiArray<char, N>& dst, const char* src) noexcept {
    u32 n = 0u;
    while (src && src[n] && n + 1u < dst.size()) {
        dst[n] = src[n];
        ++n;
    }
    dst[n] = '\0';
}

inline void init_def(CtrlDef& d, CtrlMeta& m, Kind k, u8 flags, u16 id, u16 baseId, u32 hash, const char* name) noexcept {
    std::memset(&d, 0, sizeof(CtrlDef));
    std::memset(&m, 0, sizeof(CtrlMeta));
    d.idVal   = id;
    d.baseVal = baseId;
    d.kindVal = static_cast<u8>(k);
    d.flagVal = flags;
    m.hash    = hash;
    m.addDef  = CtrlAddDefaults{};
    if (name) copy_name(m.name, name);
}

} // namespace

static CtrlReg* s_activeCtrlOverride = nullptr;

CtrlReg& CtrlReg::live() noexcept {
    static CtrlReg reg;
    if (!reg.inited_) [[unlikely]] {
        reg.ensure_init();
    }
    return reg;
}

CtrlReg& CtrlReg::get() noexcept {
    if (s_activeCtrlOverride != nullptr) [[unlikely]] {
        if (!s_activeCtrlOverride->inited_) [[unlikely]] {
            s_activeCtrlOverride->ensure_init();
        }
        return *s_activeCtrlOverride;
    }
    return live();
}

CtrlReg* CtrlReg::set_active_override(CtrlReg* reg) noexcept {
    CtrlReg* prev = s_activeCtrlOverride;
    s_activeCtrlOverride = reg;
    return prev;
}

void CtrlReg::clone_base_from(const CtrlReg& src) noexcept {
    ensure_def_cap(src.count_ + 2u);
    inited_       = src.inited_;
    builtinCount_ = src.builtinCount_;
    builtinIds_   = src.builtinIds_;
    bcRun_        = src.bcRun_;
    u32 newCount  = builtinCount_;
    for (u32 i = 1u; i <= src.count_; ++i) {
        if ((src.defs_[i].flagVal & (cd_m::F_JSON | cd_m::F_INST)) == 0u && src.defs_[i].idVal != 0u) {
            defs_[i]  = src.defs_[i];
            metas_[i] = src.metas_[i];
            if (i > newCount) newCount = i;
        } else {
            std::memset(&defs_[i], 0, sizeof(CtrlDef));
            std::memset(&metas_[i], 0, sizeof(CtrlMeta));
        }
    }
    for (u32 i = src.count_ + 1u; i <= count_; ++i) {
        std::memset(&defs_[i], 0, sizeof(CtrlDef));
        std::memset(&metas_[i], 0, sizeof(CtrlMeta));
    }
    count_ = newCount;
    if (src.aliasCount_ > aliases_.capacity()) aliases_.ensure_zeroed(src.aliasCount_ + 4u);
    u32 keep = 0u;
    for (u32 i = 0u; i < src.aliasCount_; ++i) {
        const u32 aid = src.aliases_[i].id;
        if (aid <= count_ && defs_[aid].idVal != 0u) {
            aliases_[keep++] = src.aliases_[i];
        }
    }
    aliasCount_ = keep;
    stateUsed_  = 0u;
    dirtyBake_  = false;
    ++gen_;
}

void CtrlReg::swap_with(CtrlReg& o) noexcept {
    std::swap(defs_, o.defs_);
    std::swap(metas_, o.metas_);
    std::swap(aliases_, o.aliases_);
    std::swap(states_, o.states_);
    std::swap(builtinIds_, o.builtinIds_);
    std::swap(bcRun_, o.bcRun_);
    std::swap(count_, o.count_);
    std::swap(builtinCount_, o.builtinCount_);
    std::swap(aliasCount_, o.aliasCount_);
    std::swap(stateUsed_, o.stateUsed_);
    std::swap(gen_, o.gen_);
    std::swap(inited_, o.inited_);
    std::swap(dirtyBake_, o.dirtyBake_);
}

void CtrlReg::ensure_def_cap(u32 needed) noexcept {
    if (needed > defs_.capacity()) [[unlikely]] {
        defs_.ensure_zeroed(needed);
        metas_.ensure_zeroed(needed);
    }
}

void CtrlReg::ensure_init() noexcept {
    if (inited_) return;
    inited_ = true;
    count_ = 0u;
    builtinCount_ = 0u;
    aliasCount_ = 0u;
    stateUsed_ = 0u;
    ensure_def_cap(16u);
    for (u32 i = 0u; i < static_cast<u32>(Kind::Nb); ++i) {
        builtinIds_[i] = 0u;
    }

    const u16 idPanel = add_builtin("panel",      Kind::Panel);
    const u16 idBg    = add_builtin("background", Kind::Bg);
    const u16 idVid   = add_builtin("video",      Kind::Video);
    const u16 idImg   = add_builtin("image",      Kind::Image);
    const u16 idPath  = add_builtin("path",       Kind::Path);
    const u16 idText  = add_builtin("text",       Kind::Text);
    const u16 idAudio = add_builtin("audio",      Kind::Audio);
    const u16 idFx    = add_builtin("effect",     Kind::Fx);

    alias(idPanel, "div");
    alias(idBg,    "bg");
    alias(idVid,   "vid");
    alias(idImg,   "img");
    alias(idFx,    "fx");
    (void)idPath;
    (void)idText;
    (void)idAudio;

    builtinCount_ = count_;
    bake();
}

u16 CtrlReg::add_builtin(const char* name, Kind k, u16 baseId) noexcept {
    ensure_def_cap(count_ + 2u);
    const u16 id = static_cast<u16>(++count_);
    init_def(defs_[id], metas_[id], k, cd_m::F_BUILTIN, id, baseId, ctrl_hash(name), name);
    builtinIds_[static_cast<u32>(k)] = id;
    return id;
}

void CtrlReg::clear_all() noexcept {
    inited_ = false;
    ensure_init();
    ++gen_;
}

void CtrlReg::reset_user() noexcept {
    ensure_init();
    for (u32 i = builtinCount_ + 1u; i <= count_; ++i) {
        std::memset(&defs_[i], 0, sizeof(CtrlDef));
        std::memset(&metas_[i], 0, sizeof(CtrlMeta));
    }
    count_ = builtinCount_;
    u32 keep = 0u;
    for (u32 i = 0u; i < aliasCount_; ++i) {
        if (aliases_[i].id <= builtinCount_) {
            aliases_[keep++] = aliases_[i];
        }
    }
    aliasCount_ = keep;
    stateUsed_ = 0u;
    dirtyBake_ = false;
    ++gen_;
}

void CtrlReg::reset_json() noexcept {
    ensure_init();
    u32 newCount = builtinCount_;
    for (u32 i = builtinCount_ + 1u; i <= count_; ++i) {
        if ((defs_[i].flagVal & (cd_m::F_JSON | cd_m::F_INST)) != 0u) {
            std::memset(&defs_[i], 0, sizeof(CtrlDef));
            std::memset(&metas_[i], 0, sizeof(CtrlMeta));
        } else if (defs_[i].idVal != 0u) {
            newCount = i;
        }
    }
    count_ = newCount;
    stateUsed_ = 0u;
    dirtyBake_ = false;
    ++gen_;
}

void CtrlReg::reset_state() noexcept {
    stateUsed_ = 0u;
}

u16 CtrlReg::builtin(Kind k) const noexcept {
    const u32 idx = static_cast<u32>(k);
    return (idx < static_cast<u32>(Kind::Nb)) ? builtinIds_[idx] : 0u;
}

u16 CtrlReg::find_hash(u32 h) const noexcept {
    if (!inited_ || h == 0u) return 0u;
    for (u32 i = 1u; i <= count_; ++i) {
        if (metas_[i].hash == h && !defs_[i].inst()) {
            return static_cast<u16>(i);
        }
    }
    for (u32 i = 0u; i < aliasCount_; ++i) {
        if (aliases_[i].hash == h) {
            return static_cast<u16>(aliases_[i].id);
        }
    }
    return 0u;
}

const CtrlDef* CtrlReg::def(u16 id) const noexcept {
    if (!inited_ || id == 0u || id > count_) return nullptr;
    return &defs_[id];
}

u16 CtrlReg::reg_from(const char* name, u16 baseId) noexcept {
    ensure_init();
    if (!name || !name[0]) return 0u;
    const u32 h = ctrl_hash(name);
    const u16 existing = find_hash(h);
    if (existing != 0u) {
        CtrlDef& ex = defs_[existing];
        if (!ex.builtin() && baseId != 0u && baseId <= count_ && baseId != existing) {
            ex.baseVal = baseId;
            ex.kindVal = static_cast<u8>(defs_[baseId].kind());
            dirtyBake_ = true;
            ++gen_;
        }
        return existing;
    }
    ensure_def_cap(count_ + 2u);
    const u16 id = static_cast<u16>(++count_);
    const u16 bid = (baseId != 0u && baseId <= count_ && baseId != id) ? baseId : builtin(Kind::Panel);
    const Kind k = (bid != 0u) ? defs_[bid].kind() : Kind::Panel;
    init_def(defs_[id], metas_[id], k, 0u, id, bid, h, name);
    dirtyBake_ = true;
    ++gen_;
    return id;
}

u16 CtrlReg::reg(const char* name, const char* baseName) noexcept {
    ensure_init();
    const u16 bid = (baseName && baseName[0]) ? find(baseName) : builtin(Kind::Panel);
    return reg_from(name, bid != 0u ? bid : builtin(Kind::Panel));
}

u16 CtrlReg::reg_json(const char* name, u16 baseId) noexcept {
    const u16 id = reg_from(name, baseId);
    if (id != 0u && !defs_[id].builtin()) {
        defs_[id].flagVal |= cd_m::F_JSON;
    }
    return id;
}

void CtrlReg::set_base(u16 id, u16 baseId) noexcept {
    ensure_init();
    if (id == 0u || id > count_ || defs_[id].builtin()) return;
    if (baseId == 0u || baseId > count_ || baseId == id) return;
    defs_[id].baseVal = baseId;
    defs_[id].kindVal = defs_[baseId].kindVal;
    dirtyBake_ = true;
    ++gen_;
}

void CtrlReg::set_prop_node(u16 id, u16 nodeIdx) noexcept {
    if (!inited_ || id == 0u || id > count_) return;
    metas_[id].propNodeIdx = nodeIdx;
}

u16 CtrlReg::prop_node(u16 id) const noexcept {
    if (!inited_ || id == 0u || id > count_) return 0u;
    return metas_[id].propNodeIdx;
}

void CtrlReg::set_default_fx(u16 id, u32 start, u32 end) noexcept {
    if (!inited_ || id == 0u || id > count_) return;
    metas_[id].defaultFxStart = start;
    metas_[id].defaultFxEnd   = end;
}

bool CtrlReg::default_fx(u16 id, u32& outStart, u32& outEnd) const noexcept {
    if (!inited_ || id == 0u || id > count_ || metas_[id].defaultFxEnd <= metas_[id].defaultFxStart) {
        outStart = outEnd = 0u;
        return false;
    }
    outStart = metas_[id].defaultFxStart;
    outEnd   = metas_[id].defaultFxEnd;
    return true;
}

void CtrlReg::set_init_json(u16 id, u32 start, u32 end) noexcept {
    if (!inited_ || id == 0u || id > count_) return;
    metas_[id].initJsonStart = start;
    metas_[id].initJsonEnd   = end;
    dirtyBake_ = true;
}

bool CtrlReg::init_json(u16 id, u32& outStart, u32& outEnd) const noexcept {
    if (!inited_ || id == 0u || id > count_ || metas_[id].initJsonEnd <= metas_[id].initJsonStart) {
        outStart = outEnd = 0u;
        return false;
    }
    outStart = metas_[id].initJsonStart;
    outEnd   = metas_[id].initJsonEnd;
    return true;
}

void CtrlReg::set_add_defaults(u16 id, const CtrlAddDefaults& def) noexcept {
    if (!inited_ || id == 0u || id > count_) return;
    metas_[id].addDef = def;
    dirtyBake_ = true;
}

CtrlAddDefaults CtrlReg::add_defaults(u16 id) const noexcept {
    if (!inited_ || id == 0u || id > count_) return CtrlAddDefaults{};
    return metas_[id].addDef;
}

void CtrlReg::alias(u16 id, const char* aliasName) noexcept {
    ensure_init();
    if (id == 0u || id > count_ || !aliasName || !aliasName[0]) return;
    if (aliasCount_ >= aliases_.capacity()) [[unlikely]] aliases_.ensure_zeroed(aliasCount_ + 1u);
    const u32 h = ctrl_hash(aliasName);
    for (u32 i = 0u; i < aliasCount_; ++i) {
        if (aliases_[i].hash == h) {
            aliases_[i].id = id;
            return;
        }
    }
    aliases_[aliasCount_++] = CtrlAlias{ h, static_cast<u32>(id) };
}

u16 CtrlReg::clone(u16 baseId) noexcept {
    ensure_init();
    ensure_def_cap(count_ + 2u);
    if (baseId == 0u || baseId > count_) baseId = builtin(Kind::Panel);
    const u16 id = static_cast<u16>(++count_);
    init_def(defs_[id], metas_[id], defs_[baseId].kind(), cd_m::F_INST, id, baseId, 0u, nullptr);
    dirtyBake_ = true;
    ++gen_;
    return id;
}

bool CtrlReg::hook(u16 id, Hook hk, Op op, HookFn fn, u32 dep) noexcept {
    ensure_init();
    if (id == 0u || id > count_ || static_cast<u32>(hk) >= static_cast<u32>(HK_NB)) return false;
    CtrlDef&  d = defs_[id];
    CtrlMeta& m = metas_[id];
    const u32 h = static_cast<u32>(hk);
    const u16 bit = static_cast<u16>(hk_bit(hk));

    if (op == Op::Detach) {
        m.ownFn[h] = nullptr;
        m.ownBc[h] = 0u;
        m.ownMask &= static_cast<u16>(~bit);
        m.detachMask |= bit;
        m.set_op(h, static_cast<u8>(Op::Detach));
        d.hookMask &= static_cast<u16>(~bit);
        d.chainLen[h] = 0u;
        dirtyBake_ = true;
        ++gen_;
        return true;
    }

    m.ownFn[h] = fn;
    m.detachMask &= static_cast<u16>(~bit);
    m.set_op(h, static_cast<u8>(op));
    if (fn != nullptr || m.ownBc[h] != 0u) {
        m.ownMask |= bit;
        d.hookMask |= bit;
        d.fnChain[h][0] = fn;
        d.bcChain[h][0] = m.ownBc[h];
        if (d.chainLen[h] == 0u) d.chainLen[h] = 1u;
    } else {
        m.ownMask &= static_cast<u16>(~bit);
    }
    d.depMask    = static_cast<u8>((d.depMask | dep) & 0x3Fu);
    m.ownDepMask = static_cast<u8>((m.ownDepMask | dep) & 0x3Fu);
    dirtyBake_ = true;
    ++gen_;
    return true;
}

bool CtrlReg::set_bc(u16 id, Hook hk, Op op, u16 bcId, u32 dep) noexcept {
    ensure_init();
    if (id == 0u || id > count_ || static_cast<u32>(hk) >= static_cast<u32>(HK_NB)) return false;
    CtrlDef&  d = defs_[id];
    CtrlMeta& m = metas_[id];
    const u32 h = static_cast<u32>(hk);
    const u16 bit = static_cast<u16>(hk_bit(hk));

    if (op == Op::Detach) return detach(id, hk);

    m.ownBc[h] = bcId;
    m.detachMask &= static_cast<u16>(~bit);
    m.set_op(h, static_cast<u8>(op));
    if (bcId != 0u || m.ownFn[h] != nullptr) {
        m.ownMask |= bit;
        d.hookMask |= bit;
        d.fnChain[h][0] = m.ownFn[h];
        d.bcChain[h][0] = bcId;
        if (d.chainLen[h] == 0u) d.chainLen[h] = 1u;
    } else {
        m.ownMask &= static_cast<u16>(~bit);
    }
    d.depMask    = static_cast<u8>((d.depMask | dep) & 0x3Fu);
    m.ownDepMask = static_cast<u8>((m.ownDepMask | dep) & 0x3Fu);
    dirtyBake_ = true;
    ++gen_;
    return true;
}

bool CtrlReg::detach(u16 id, Hook hk) noexcept {
    return hook(id, hk, Op::Detach, nullptr, DEP_NONE);
}

bool CtrlReg::hook(u16 id, Hook hk, HookFn fn, u32 dep) noexcept {
    return hook(id, hk, Op::Replace, fn, dep);
}

bool CtrlReg::set_bc(u16 id, Hook hk, u16 bcId, u32 dep) noexcept {
    return set_bc(id, hk, Op::Replace, bcId, dep);
}

void CtrlReg::bake() noexcept {
    ensure_init();
    // Slot 0 (defs_[0]) is the immutable empty Root Sentinel (hookMask=0, depMask=0, chainLen=0).
    // Topological Direct Overwrite ("Ghi De"): parent is baked before child, so child NEVER walks
    // ancestors — it copies immediate parent's flattened CtrlDef directly and overlays ownMask/detachMask!
    Mask<u64[], 4> baked;
    baked.set_bit(0u);
    u32 doneCount = 0u;
    for (u32 pass = 0u; pass < count_ && doneCount < count_; ++pass) {
        bool progressed = false;
        for (u32 id = 1u; id <= count_; ++id) {
            if (baked.test_bit(id)) continue;
            CtrlDef& dst = defs_[id];
            if (dst.idVal == 0u) {
                baked.set_bit(id);
                ++doneCount;
                progressed = true;
                continue;
            }
            const u16 pid = (dst.baseVal <= count_ && dst.baseVal != id) ? dst.baseVal : 0u;
            if (!baked.test_bit(pid)) continue;

            const CtrlDef&  par = defs_[pid];
            CtrlMeta&       own = metas_[id];

            // 1. Direct overwrite from parent's already-flattened data plane (0 ancestor walk!)
            if (!dst.builtin() && pid != 0u) {
                dst.kindVal = par.kindVal;
            }
            if (own.defaultFxEnd == 0u && metas_[pid].defaultFxEnd > metas_[pid].defaultFxStart) {
                own.defaultFxStart = metas_[pid].defaultFxStart;
                own.defaultFxEnd   = metas_[pid].defaultFxEnd;
            }
            if (own.initJsonEnd == 0u && metas_[pid].initJsonEnd > metas_[pid].initJsonStart) {
                own.initJsonStart = metas_[pid].initJsonStart;
                own.initJsonEnd   = metas_[pid].initJsonEnd;
            }
            {
                const CtrlAddDefaults& pa = metas_[pid].addDef;
                CtrlAddDefaults& oa = own.addDef;
                if (!(oa.flags & 1u) && (pa.flags & 1u)) { oa.flowBefore  = pa.flowBefore;  oa.flags |= 1u; }
                if (!(oa.flags & 2u) && (pa.flags & 2u)) { oa.flowDefault = pa.flowDefault; oa.flags |= 2u; }
                if (!(oa.flags & 4u) && (pa.flags & 4u)) { oa.spanTape    = pa.spanTape;    oa.flags |= 4u; }
                if (!(oa.flags & 8u) && (pa.flags & 8u)) {
                    oa.splitMode = pa.splitMode;
                    oa.staggerMs = pa.staggerMs;
                    oa.unitTape  = pa.unitTape;
                    oa.flags |= 8u;
                }
                if (oa.visualPresetId == 0u && pa.visualPresetId != 0u) oa.visualPresetId = pa.visualPresetId;
                if (!(oa.flags & 16u) && (pa.flags & 16u)) { oa.inPresetId = pa.inPresetId; oa.inDurMs = pa.inDurMs; oa.flags |= 16u; }
                if (!(oa.flags & 32u) && (pa.flags & 32u)) { oa.loopPresetId = pa.loopPresetId; oa.flags |= 32u; }
                if (!(oa.flags & 64u) && (pa.flags & 64u)) { oa.outPresetId = pa.outPresetId; oa.outDurMs = pa.outDurMs; oa.flags |= 64u; }
                if (!(oa.flags & 128u) && (pa.flags & 128u)) {
                    oa.spanTracksJsonStart = pa.spanTracksJsonStart;
                    oa.spanTracksJsonEnd   = pa.spanTracksJsonEnd;
                    oa.flags |= 128u;
                }
            }
            dst.depMask  = static_cast<u8>((par.depMask | own.ownDepMask) & 0x3Fu);
            dst.hookMask = par.hookMask;
            dst.chainLen = par.chainLen;
            dst.fnChain  = par.fnChain;
            dst.bcChain  = par.bcChain;

            // 2. Apply ONLY this control's own hook mutations (Detach / Replace / After / Before)
            u32 mutBits = static_cast<u32>(own.ownMask | own.detachMask);
            while (mutBits != 0u) {
                const u32 h = static_cast<u32>(__builtin_ctz(mutBits));
                mutBits &= (mutBits - 1u);
                const u16 bit = static_cast<u16>(1u << h);
                u32 cLen = dst.chainLen[h];
                if ((own.detachMask & bit) != 0u) {
                    cLen = 0u;
                } else {
                    const HookFn fn = own.ownFn[h];
                    const u16    bc = own.ownBc[h];
                    const Op     op = static_cast<Op>(own.op_of(h));
                    if (op == Op::Detach) {
                        cLen = 0u;
                    } else if (op == Op::Replace) {
                        dst.fnChain[h][0] = fn;
                        dst.bcChain[h][0] = bc;
                        cLen = 1u;
                    } else if (op == Op::After) {
                        if (cLen < MAX_HOOK_CHAIN) {
                            dst.fnChain[h][cLen] = fn;
                            dst.bcChain[h][cLen] = bc;
                            ++cLen;
                        }
                    } else { // Op::Before
                        const u32 moveCnt = (cLen < MAX_HOOK_CHAIN) ? cLen : (MAX_HOOK_CHAIN - 1u);
                        for (u32 m = moveCnt; m > 0u; --m) {
                            dst.fnChain[h][m] = dst.fnChain[h][m - 1u];
                            dst.bcChain[h][m] = dst.bcChain[h][m - 1u];
                        }
                        dst.fnChain[h][0] = fn;
                        dst.bcChain[h][0] = bc;
                        cLen = (cLen < MAX_HOOK_CHAIN) ? (cLen + 1u) : MAX_HOOK_CHAIN;
                    }
                }
                dst.chainLen[h] = static_cast<u8>(cLen);
                for (u32 i = cLen; i < MAX_HOOK_CHAIN; ++i) {
                    dst.fnChain[h][i] = nullptr;
                    dst.bcChain[h][i] = 0u;
                }
                dst.hookMask = (cLen > 0u) ? static_cast<u16>(dst.hookMask | bit)
                                           : static_cast<u16>(dst.hookMask & ~bit);
            }
            u32 sumStages = 0u;
            for (u32 h = 0u; h < static_cast<u32>(HK_NB); ++h) sumStages += dst.chainLen[h];
            dst.totalStages = static_cast<u8>(sumStages);

            baked.set_bit(id);
            ++doneCount;
            progressed = true;
        }
        if (!progressed) break;
    }
    dirtyBake_ = false;
    ++gen_;
}

void CtrlReg::call(u16 id, Hook hk, HookCtx& ctx) const noexcept {
    if (!inited_ || id == 0u || id > count_) return;
    const CtrlDef& d = defs_[id];
    if ((d.hookMask & hk_bit(hk)) == 0u) return;
    const u32 h = static_cast<u32>(hk);
    const u32 n = d.chainLen[h];
    for (u32 i = 0u; i < n; ++i) {
        if (d.fnChain[h][i]) d.fnChain[h][i](ctx);
        if (d.bcChain[h][i] != 0u && bcRun_) bcRun_(d.bcChain[h][i], ctx);
        if ((ctx.bits & 1u) != 0u) break; // cancel bit stops remaining chained stages
    }
}

void CtrlReg::call_base(u16 id, Hook hk, HookCtx& ctx) const noexcept {
    if (!inited_ || id == 0u || id > count_) return;
    const u16 bid = defs_[id].baseVal;
    if (bid != 0u && bid != id) call(bid, hk, ctx);
}

u16 CtrlReg::alloc_state(u16 floats) noexcept {
    ensure_init();
    if (floats == 0u) return INVALID_U16;
    const u32 aligned = (static_cast<u32>(floats) + 3u) & ~3u;
    if (stateUsed_ + aligned > 65535u) return INVALID_U16;
    if (stateUsed_ + aligned > states_.capacity()) [[unlikely]] {
        states_.ensure_zeroed(stateUsed_ + aligned);
    }
    const u16 off = static_cast<u16>(stateUsed_);
    std::memset(states_.data() + off, 0, static_cast<usize>(aligned) * sizeof(float));
    stateUsed_ += aligned;
    return off;
}

float* CtrlReg::state(u16 off) noexcept {
    if (!inited_ || off == INVALID_U16 || off >= stateUsed_) return nullptr;
    return states_.data() + off;
}

const float* CtrlReg::state(u16 off) const noexcept {
    if (!inited_ || off == INVALID_U16 || off >= stateUsed_) return nullptr;
    return states_.data() + off;
}

} // namespace stockcut

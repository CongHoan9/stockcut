// ============================================================================
// native/core/vm.h
// DUAL-TARGET EXPRESSION COMPILER, STATIC ANALYZER & 4-WIDE SIMD128 REGISTER VM
// ----------------------------------------------------------------------------
// Compiles anonymous pure-math expressions ONCE (Zobrist64 deduplicated):
//   - CPU : 32-bit fixed register ISA (32 regs) -> 4-Wide SIMD128 & scalar VM
//   - GPU : GLSL ES 3.00 transpiler -> EffectRegistry -> PipeTT fusion
//   - HW  : Pure linear backdrop expressions lowered to 0-FBO Blend::Invert/etc.
// ============================================================================
#pragma once

#include <cstdint>
#include <cstring>
#include "types.h"
#include "memory.h"
#include "ds.h"
#include "ctrl.h"
#include "unit.h"
#include "../render/spec.h"

namespace stockcut {
class AudioMap;
namespace vm {

constexpr u32 MAX_TAPES    = 512u;
constexpr u32 MAX_INSTS    = 16384u;
constexpr u32 MAX_CONSTS   = 4096u;
constexpr u32 MAX_REGS     = 32u;
constexpr u32 MAX_PARAMS     = 16u;
constexpr u32 MAX_LOOP_ITERS = 16u;
constexpr u32 HASH_BUCKETS   = 1024u;

// 32-bit fixed instruction word: [0..5] op(6) | [6..10] dst(5) | [11..15] a(5) |
//                                [16..20] b(5) | [21..25] c(5) | [26..31] imm(6)
enum Op : u8 {
    OP_NOP = 0u,
    OP_CONST, OP_LOAD_IN, OP_LOAD_P, OP_STORE_OUT, OP_MOV,
    OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_MOD, OP_NEG,
    OP_LT, OP_LE, OP_GT, OP_GE, OP_EQ, OP_NE,
    OP_AND, OP_OR, OP_NOT,
    OP_ABS, OP_SIGN, OP_FLOOR, OP_CEIL, OP_FRACT, OP_SQRT, OP_EXP,
    OP_SIN, OP_COS, OP_ATAN, OP_SAT, OP_HASH11,
    OP_EASE_OUT_QUAD, OP_EASE_IN_QUAD, OP_EASE_OUT_CUBIC, OP_EASE_INOUT_CUBIC,
    OP_EASE_OUT_EXPO, OP_EASE_OUT_BACK, OP_BOUNCE,
    OP_MIN, OP_MAX, OP_POW, OP_STEP, OP_ATAN2,
    OP_CLAMP, OP_MIX, OP_SMOOTHSTEP, OP_SELECT, OP_SPRING,
    OP_MOD_K, OP_SPRING_U, OP_SPRING_C, OP_MAD,
    OP_FFT, OP_NOISE2,
    OP_LOG2, OP_TRUNC, OP_LOAD_BIT, OP_LOAD_SCRATCH, OP_STORE_ARR,
    OP_NB
};
static_assert(static_cast<u32>(OP_NB) <= 64u);

[[nodiscard]] constexpr u32 pack(u8 op, u8 dst, u8 a = 0u, u8 b = 0u, u8 c = 0u, u8 imm = 0u) noexcept {
    return static_cast<u32>(op & 0x3Fu) |
           (static_cast<u32>(dst & 0x1Fu) << 6) |
           (static_cast<u32>(a & 0x1Fu) << 11) |
           (static_cast<u32>(b & 0x1Fu) << 16) |
           (static_cast<u32>(c & 0x1Fu) << 21) |
           (static_cast<u32>(imm & 0x3Fu) << 26);
}
[[nodiscard]] constexpr u8 op_of(u32 w)  noexcept { return static_cast<u8>(w & 0x3Fu); }
[[nodiscard]] constexpr u8 dst_of(u32 w) noexcept { return static_cast<u8>((w >> 6) & 0x1Fu); }
[[nodiscard]] constexpr u8 a_of(u32 w)   noexcept { return static_cast<u8>((w >> 11) & 0x1Fu); }
[[nodiscard]] constexpr u8 b_of(u32 w)   noexcept { return static_cast<u8>((w >> 16) & 0x1Fu); }
[[nodiscard]] constexpr u8 c_of(u32 w)   noexcept { return static_cast<u8>((w >> 21) & 0x1Fu); }
[[nodiscard]] constexpr u8 imm_of(u32 w) noexcept { return static_cast<u8>((w >> 26) & 0x3Fu); }

enum In : u8 {
    IN_T = 0u, IN_T_MS, IN_DUR, IN_U, IN_NOW, IN_BASS,
    IN_IDX, IN_CNT, IN_NORM, IN_START, IN_UDUR, IN_DT,
    IN_CX, IN_CY, IN_LINE, IN_SEED,
    IN_W, IN_H, IN_X, IN_Y, IN_MEDIA_T, IN_ENV,
    IN_DUR_MS, IN_REM, IN_REM_MS,
    IN_V0, IN_V1,
    IN_NB
};

enum Out : u8 {
    OUT_DX = 0u, OUT_DY, OUT_SX, OUT_SY, OUT_ROT, OUT_ALPHA,
    OUT_R, OUT_G, OUT_B, OUT_A,
    OUT_MEDIA_T, OUT_TRIM_S, OUT_TRIM_E, OUT_PRED, OUT_FLOW,
    OUT_P0, // out[0..15] -> 15..30
    OUT_NB = 31u
};

namespace tf {
    constexpr u16 VALID    = 1u << 0;
    constexpr u16 CPU      = 1u << 1;
    constexpr u16 GPU      = 1u << 2;
    constexpr u16 HW_BLEND = 1u << 3;
    constexpr u16 BACKDROP = 1u << 4;
    constexpr u16 SDF      = 1u << 5;
    constexpr u16 TEX      = 1u << 6;
    constexpr u16 PRED     = 1u << 7;
    constexpr u16 SETTLE   = 1u << 8;
    constexpr u16 XFORM    = 1u << 9;
    constexpr u16 COLOR    = 1u << 10;
    constexpr u16 ALPHA    = 1u << 11;
    constexpr u16 FLOW     = 1u << 12;
}

enum DiagErr : u16 {
    ERR_NONE           = 0u,
    ERR_EMPTY          = 1u,
    ERR_SYNTAX         = 2u,
    ERR_UNKNOWN_ID     = 3u,
    ERR_UNKNOWN_CALL   = 4u,
    ERR_REG_OVERFLOW   = 5u,
    ERR_CONST_OVERFLOW = 6u,
    ERR_INST_OVERFLOW  = 7u,
    ERR_TOKEN_OVERFLOW = 8u,
    ERR_GPU_REGISTER   = 9u,
    ERR_TAPE_OVERFLOW  = 10u,
    ERR_LOOP_BOUND     = 11u
};

struct VmDiag {
    u16 errCode   = ERR_NONE;
    u16 errOffset = 0u;
};

struct alignas(64) Tape {
    u64   key;         //  0.. 7 : Zobrist64 content key
    u64   algebra;     //  8..15 : GPU algebraWord
    u32   instBegin;   // 16..19
    u32   outMask;     // 20..23
    u32   inMask;      // 24..27
    float settleMs;    // 28..31
    u16   instCount;   // 32..33 : total instructions
    u16   hoistCount;  // 34..35 : [0..hoistCount) loop-invariant prefix (run ONCE per bucket!)
    u16   constBegin;  // 36..37
    u16   schema;      // 38..39 : EffectRegistry schemaId (0 if CPU or HW blend)
    u16   flags;       // 40..41 : tf::*
    u16   padPx;       // 42..43
    u16   haloPx;      // 44..45
    u16   paramMask;   // 46..47 : 16-bit mask of p[0..15]
    u8    hook;        // 48     : inferred Hook
    u8    deps;        // 49     : 6-bit DEP_*
    u8    blend;       // 50     : Blend
    u8    paramCount;  // 51     : 0 for 0-property expressions
    u8    gridN;       // 52
    u8    maxReg;      // 53
    u8    outReg[10];  // 54..63 : direct SSA reg for OUT_DX..OUT_A (0xFF = unwritten -> 0 OP_STORE_OUT!)
};
static_assert(sizeof(Tape) == 64 && alignof(Tape) == 64 && std::is_standard_layout_v<Tape>);

struct Env {
    float        in[IN_NB];
    float        out[OUT_NB];
    const float* params;
    u32          paramCount;
    float*       outParams;
    u32          outParamCount;
    u64            bits           = 0ULL;
    const float*   scratchIn      = nullptr;
    u32            scratchInCount = 0u;
    u32            arrOffset      = 0u;
    const AudioMap* audio         = nullptr;
};

class VM {
public:
    static VM& get() noexcept;

    void clear() noexcept;

    u16 compile(const char* src, u32 len, u8 hintHook = static_cast<u8>(HK_NB)) noexcept;
    [[nodiscard]] inline u16 compile(const char* src, u8 hintHook = static_cast<u8>(HK_NB)) noexcept {
        if (!src) return 0u;
        u32 n = 0u;
        while (src[n]) ++n;
        return compile(src, n, hintHook);
    }

    [[nodiscard]] const Tape* at(u16 id) const noexcept;
    [[nodiscard]] inline const u32*   inst_data()  const noexcept { return insts_.data(); }
    [[nodiscard]] inline const float* const_data() const noexcept { return consts_.data(); }
    [[nodiscard]] u32 count() const noexcept { return tapeCount_; }
    [[nodiscard]] VmDiag last_diag() const noexcept { return lastDiag_; }
    [[nodiscard]] static const char* diag_name(u16 code) noexcept {
        switch (code) {
            case ERR_NONE:           return "OK";
            case ERR_EMPTY:          return "EMPTY";
            case ERR_SYNTAX:         return "SYNTAX";
            case ERR_UNKNOWN_ID:     return "UNKNOWN_ID";
            case ERR_UNKNOWN_CALL:   return "UNKNOWN_CALL";
            case ERR_REG_OVERFLOW:   return "REG_OVERFLOW";
            case ERR_CONST_OVERFLOW: return "CONST_OVERFLOW";
            case ERR_INST_OVERFLOW:  return "INST_OVERFLOW";
            case ERR_TOKEN_OVERFLOW: return "TOKEN_OVERFLOW";
            case ERR_GPU_REGISTER:   return "GPU_REGISTER";
            case ERR_TAPE_OVERFLOW:  return "TAPE_OVERFLOW";
            case ERR_LOOP_BOUND:     return "LOOP_BOUND";
            default:                 return "UNKNOWN";
        }
    }

    bool exec(u16 id, Env& env) const noexcept;
    [[nodiscard]] bool pred(u16 id, u32 idx, u32 cnt, u32 line, float cx, float cy, float seed) const noexcept;

    void exec_bucket(
        u16 id,
        const unit::Arena& arena,
        u32 slotBegin,
        const unit::Bucket& bucket,
        float tSec, float durSec, float nowSec, float bass,
        float x, float y, float w, float h,
        const float* params, u32 paramCount,
        unit::Dyn* outDyn,
        const AudioMap* audio = nullptr
    ) const noexcept;

    static void run_bc(u16 id, HookCtx& ctx) noexcept;
    [[nodiscard]] static float spring(float dt, float k, float d) noexcept;
    [[nodiscard]] static float spring_settle_ms(float k, float d) noexcept;

private:
    struct alignas(64) KeyTab {
        MultiArray<u64, HASH_BUCKETS> keys{};
        MultiArray<u16, HASH_BUCKETS> ids{};
    };

    void ensure() noexcept;
    u16  find_key(u64 key) const noexcept;
    void put_key(u64 key, u16 id) noexcept;

    // Dynamic Hot/Cold slabs (~15 KB initial vs 154 KB monolithic; 0 permanent GLSL scratch!)
    MultiArray<Tape[], 64>   tapes_;
    MultiArray<u32[], 256>   insts_;
    MultiArray<float[], 128> consts_;
    AlignedPtr<KeyTab>       kt_;
    u32 tapeCount_ = 0u, instUsed_ = 0u, constUsed_ = 0u;
    VmDiag lastDiag_{};
};

} // namespace vm
} // namespace stockcut

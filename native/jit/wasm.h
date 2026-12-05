// ============================================================================
// native/jit/wasm.h
// TIER-2 NATIVE WASM 2.0 + SIMD128 BINARY MICRO-JIT COMPILER
// ----------------------------------------------------------------------------
// Singular namespace-scoped nouns (`namespace jit`):
//   - jit::Status : Compile result status code
//   - jit::Bytes  : Fixed-capacity zero-allocation binary stream buffer
//   - jit::Wasm   : SSA `vm::Tape` -> `.wasm` SIMD128 binary module compiler
//
// Emitted export signature:
//   eval_simd4(inPtr: i32, outPtr: i32, chunkCount: i32) -> i32
// ============================================================================
#pragma once

#include "../core/types.h"
#include "../core/concepts.h"
#include "../core/vm.h"
#include "../core/memory.h"
#include <cstring>
#include <bit>

namespace stockcut {
namespace jit {

enum class Status : u32 {
    Ok                = 0u,
    InvalidTape       = 1u,
    UnsupportedOpcode = 2u,
    BufferOverflow    = 3u
};

// Fixed-capacity zero-allocation binary byte stream
template <u32 MaxBytes = 16384u>
struct alignas(64) Bytes {
    static_assert(MaxBytes >= 1024u && (MaxBytes % 64u) == 0u);
    MultiArray<u8, MaxBytes> data{};
    u32  len      = 0u;
    bool overflow = false;

    inline void reset() noexcept { len = 0u; overflow = false; }

    [[gnu::always_inline]] inline void u8b(u8 b) noexcept {
        if (len < MaxBytes) [[likely]] data[len++] = b;
        else overflow = true;
    }

    inline void bytes(const void* src, u32 n) noexcept {
        if (len + n <= MaxBytes) [[likely]] {
            std::memcpy(data.data() + len, src, n);
            len += n;
        } else {
            overflow = true;
        }
    }

    inline void uleb128(u32 v) noexcept {
        do {
            u8 b = static_cast<u8>(v & 0x7Fu);
            v >>= 7u;
            if (v != 0u) b |= 0x80u;
            u8b(b);
        } while (v != 0u);
    }

    inline void sleb128(i32 v) noexcept {
        bool more = true;
        while (more) {
            u8 b = static_cast<u8>(v & 0x7F);
            v >>= 7;
            const bool signBit = (b & 0x40u) != 0u;
            if ((v == 0 && !signBit) || (v == -1 && signBit)) more = false;
            else b |= 0x80u;
            u8b(b);
        }
    }

    inline void f32le(float v) noexcept {
        const u32 bits = std::bit_cast<u32>(v);
        u8b(static_cast<u8>(bits & 0xFFu));
        u8b(static_cast<u8>((bits >> 8u) & 0xFFu));
        u8b(static_cast<u8>((bits >> 16u) & 0xFFu));
        u8b(static_cast<u8>((bits >> 24u) & 0xFFu));
    }

    inline void str(const char* s, u32 n) noexcept {
        uleb128(n);
        bytes(s, n);
    }

    template <usize N>
    inline void lit(const char (&s)[N]) noexcept {
        static_assert(N >= 1u);
        str(s, static_cast<u32>(N - 1u));
    }

    inline void section(u8 secId, const Bytes<8192u>& payload) noexcept {
        if (payload.overflow) { overflow = true; return; }
        u8b(secId);
        uleb128(payload.len);
        bytes(payload.data.data(), payload.len);
    }
};

// ============================================================================
// WASM 2.0 + SIMD128 BINARY COMPILER (`jit::Wasm`)
// ============================================================================
class alignas(64) Wasm {
public:
    static constexpr u32 kInStrideBytes  = static_cast<u32>(vm::IN_NB) * 16u;  // 25 * 16 = 400B / 4-node chunk
    static constexpr u32 kOutCount       = 10u;                                 // OUT_DX..OUT_A
    static constexpr u32 kOutStrideBytes = kOutCount * 16u;                     // 10 * 16 = 160B / 4-node chunk

    static constexpr u32 LOC_IN_PTR    = 0u;
    static constexpr u32 LOC_OUT_PTR   = 1u;
    static constexpr u32 LOC_CHUNKS    = 2u;
    static constexpr u32 LOC_IDX       = 3u;
    static constexpr u32 LOC_CUR_IN    = 4u;
    static constexpr u32 LOC_CUR_OUT   = 5u;
    static constexpr u32 LOC_REG_BASE  = 6u;
    static constexpr u32 LOC_TMP0      = 38u;
    static constexpr u32 LOC_TMP1      = 39u;

    static constexpr u8 W_BLOCK      = 0x02u;
    static constexpr u8 W_LOOP       = 0x03u;
    static constexpr u8 W_END        = 0x0Bu;
    static constexpr u8 W_BR         = 0x0Cu;
    static constexpr u8 W_BR_IF      = 0x0Du;
    static constexpr u8 W_LOCAL_GET  = 0x20u;
    static constexpr u8 W_LOCAL_SET  = 0x21u;
    static constexpr u8 W_I32_CONST  = 0x41u;
    static constexpr u8 W_F32_CONST  = 0x43u;
    static constexpr u8 W_I32_GE_U   = 0x4Fu;
    static constexpr u8 W_I32_ADD    = 0x6Au;
    static constexpr u8 W_SIMD       = 0xFDu;

    static constexpr u32 S_V128_LOAD     = 0x00u;
    static constexpr u32 S_V128_STORE    = 0x0Bu;
    static constexpr u32 S_F32X4_SPLAT   = 0x13u;
    static constexpr u32 S_F32X4_EQ      = 0x41u;
    static constexpr u32 S_F32X4_NE      = 0x42u;
    static constexpr u32 S_F32X4_LT      = 0x43u;
    static constexpr u32 S_F32X4_GT      = 0x44u;
    static constexpr u32 S_F32X4_LE      = 0x45u;
    static constexpr u32 S_F32X4_GE      = 0x46u;
    static constexpr u32 S_V128_AND      = 0x4Eu;
    static constexpr u32 S_V128_OR       = 0x50u;
    static constexpr u32 S_V128_BITSEL   = 0x52u;
    static constexpr u32 S_F32X4_CEIL    = 0x67u;
    static constexpr u32 S_F32X4_FLOOR   = 0x68u;
    static constexpr u32 S_F32X4_TRUNC   = 0x69u;
    static constexpr u32 S_F32X4_NEAREST = 0x6Au;
    static constexpr u32 S_F32X4_ABS     = 0xE0u;
    static constexpr u32 S_F32X4_NEG     = 0xE1u;
    static constexpr u32 S_F32X4_SQRT    = 0xE3u;
    static constexpr u32 S_F32X4_ADD     = 0xE4u;
    static constexpr u32 S_F32X4_SUB     = 0xE5u;
    static constexpr u32 S_F32X4_MUL     = 0xE6u;
    static constexpr u32 S_F32X4_DIV     = 0xE7u;
    static constexpr u32 S_F32X4_MIN     = 0xE8u;
    static constexpr u32 S_F32X4_MAX     = 0xE9u;

    static Wasm& instance() noexcept {
        static Wasm jit;
        return jit;
    }

    [[nodiscard]] inline const u8* binary_ptr() const noexcept { return out_.data.data(); }
    [[nodiscard]] inline u32       binary_len() const noexcept { return out_.len; }
    [[nodiscard]] inline u64       binary_hash() const noexcept { return lastTapeKey_; }
    [[nodiscard]] inline Status    last_status() const noexcept { return lastStatus_; }
    [[nodiscard]] inline u32       compiled_count() const noexcept { return compiledCount_; }

    Status compile_tape(u16 tapeId) noexcept {
        const auto& v = vm::VM::get();
        const vm::Tape* tape = v.at(tapeId);
        if (!tape || (tape->flags & vm::tf::VALID) == 0u || tape->instCount == 0u) {
            lastStatus_ = Status::InvalidTape;
            return lastStatus_;
        }
        if (tape->key != 0ULL && tape->key == lastTapeKey_ && out_.len > 0u && lastStatus_ == Status::Ok) {
            return Status::Ok;
        }

        const u32* insts = v.inst_data() + tape->instBegin;
        const float* consts = v.const_data() + tape->constBegin;

        Bytes<8192u> body;
        body.reset();

        body.uleb128(2u);
        body.uleb128(3u);  body.u8b(0x7Fu);
        body.uleb128(34u); body.u8b(0x7Bu);

        emit_lget(body, LOC_IN_PTR);  emit_lset(body, LOC_CUR_IN);
        emit_lget(body, LOC_OUT_PTR); emit_lset(body, LOC_CUR_OUT);
        emit_i32(body, 0);            emit_lset(body, LOC_IDX);

        body.u8b(W_BLOCK); body.u8b(0x40u);
        body.u8b(W_LOOP);  body.u8b(0x40u);
        emit_lget(body, LOC_IDX);
        emit_lget(body, LOC_CHUNKS);
        body.u8b(W_I32_GE_U);
        body.u8b(W_BR_IF); body.uleb128(1u);

        for (u32 pc = 0u; pc < tape->instCount; ++pc) {
            const u32 w   = insts[pc];
            const u8  op  = vm::op_of(w);
            const u8  dst = vm::dst_of(w);
            const u8  a   = vm::a_of(w);
            const u8  b   = vm::b_of(w);
            const u8  c   = vm::c_of(w);
            const u8  imm = vm::imm_of(w);
            if (!lower_inst_simd4(body, op, dst, a, b, c, imm, consts)) {
                lastStatus_ = Status::UnsupportedOpcode;
                out_.reset();
                return lastStatus_;
            }
        }

        for (u32 k = 0u; k < kOutCount; ++k) {
            if (tape->outReg[k] < vm::MAX_REGS) {
                emit_lget(body, LOC_CUR_OUT);
                emit_rget(body, tape->outReg[k]);
                emit_v128_store(body, k * 16u);
            }
        }

        emit_lget(body, LOC_CUR_IN);  emit_i32(body, static_cast<i32>(kInStrideBytes));  body.u8b(W_I32_ADD); emit_lset(body, LOC_CUR_IN);
        emit_lget(body, LOC_CUR_OUT); emit_i32(body, static_cast<i32>(kOutStrideBytes)); body.u8b(W_I32_ADD); emit_lset(body, LOC_CUR_OUT);
        emit_lget(body, LOC_IDX);     emit_i32(body, 1);                                 body.u8b(W_I32_ADD); emit_lset(body, LOC_IDX);
        body.u8b(W_BR); body.uleb128(0u);
        body.u8b(W_END);
        body.u8b(W_END);

        emit_lget(body, LOC_CHUNKS);
        body.u8b(W_END);

        if (body.overflow) {
            lastStatus_ = Status::BufferOverflow;
            out_.reset();
            return lastStatus_;
        }

        out_.reset();
        static constexpr u8 kWasmMagic[8] = { 0x00u, 0x61u, 0x73u, 0x6Du, 0x01u, 0x00u, 0x00u, 0x00u };
        out_.bytes(kWasmMagic, 8u);

        Bytes<8192u> sec;

        sec.reset();
        sec.uleb128(1u);
        sec.u8b(0x60u);
        sec.uleb128(3u); sec.u8b(0x7Fu); sec.u8b(0x7Fu); sec.u8b(0x7Fu);
        sec.uleb128(1u); sec.u8b(0x7Fu);
        out_.section(1u, sec);

        sec.reset();
        sec.uleb128(1u);
        sec.lit("env");
        sec.lit("mem");
        sec.u8b(0x02u);
        sec.u8b(0x00u);
        sec.uleb128(1u);
        out_.section(2u, sec);

        sec.reset();
        sec.uleb128(1u);
        sec.uleb128(0u);
        out_.section(3u, sec);

        sec.reset();
        sec.uleb128(1u);
        sec.lit("eval_simd4");
        sec.u8b(0x00u);
        sec.uleb128(0u);
        out_.section(7u, sec);

        sec.reset();
        sec.uleb128(1u);
        sec.uleb128(body.len);
        sec.bytes(body.data.data(), body.len);
        out_.section(10u, sec);

        if (out_.overflow) {
            lastStatus_ = Status::BufferOverflow;
            out_.reset();
            return lastStatus_;
        }

        lastTapeKey_ = tape->key;
        lastStatus_  = Status::Ok;
        ++compiledCount_;
        return Status::Ok;
    }

private:
    template <u32 N>
    static inline void emit_lget(Bytes<N>& b, u32 loc) noexcept { b.u8b(W_LOCAL_GET); b.uleb128(loc); }
    template <u32 N>
    static inline void emit_lset(Bytes<N>& b, u32 loc) noexcept { b.u8b(W_LOCAL_SET); b.uleb128(loc); }
    template <u32 N>
    static inline void emit_rget(Bytes<N>& b, u8 reg) noexcept  { emit_lget(b, LOC_REG_BASE + reg); }
    template <u32 N>
    static inline void emit_rset(Bytes<N>& b, u8 reg) noexcept  { emit_lset(b, LOC_REG_BASE + reg); }
    template <u32 N>
    static inline void emit_i32(Bytes<N>& b, i32 v) noexcept    { b.u8b(W_I32_CONST); b.sleb128(v); }
    template <u32 N>
    static inline void emit_simd(Bytes<N>& b, u32 op) noexcept  { b.u8b(W_SIMD); b.uleb128(op); }
    template <u32 N>
    static inline void emit_splat(Bytes<N>& b, float v) noexcept {
        b.u8b(W_F32_CONST); b.f32le(v); emit_simd(b, S_F32X4_SPLAT);
    }
    template <u32 N>
    static inline void emit_v128_load(Bytes<N>& b, u32 off) noexcept {
        emit_simd(b, S_V128_LOAD); b.uleb128(2u); b.uleb128(off);
    }
    template <u32 N>
    static inline void emit_v128_store(Bytes<N>& b, u32 off) noexcept {
        emit_simd(b, S_V128_STORE); b.uleb128(2u); b.uleb128(off);
    }

    template <u32 N>
    static inline void emit_sin_simd4(Bytes<N>& b, u8 srcReg, u8 dstReg, bool isCos) noexcept {
        constexpr float kHalfPi = 1.57079632679f;
        constexpr float kTwoPi  = 6.28318530718f;
        constexpr float kInv2Pi = 0.15915494309f;
        constexpr float kPi     = 3.14159265359f;
        emit_rget(b, srcReg);
        if (isCos) { emit_splat(b, kHalfPi); emit_simd(b, S_F32X4_ADD); }
        emit_lset(b, LOC_TMP0);
        emit_lget(b, LOC_TMP0);
        emit_lget(b, LOC_TMP0); emit_splat(b, kInv2Pi); emit_simd(b, S_F32X4_MUL);
        emit_simd(b, S_F32X4_NEAREST);
        emit_splat(b, kTwoPi); emit_simd(b, S_F32X4_MUL);
        emit_simd(b, S_F32X4_SUB);
        emit_lset(b, LOC_TMP0);
        emit_splat(b, kPi); emit_lget(b, LOC_TMP0); emit_simd(b, S_F32X4_SUB);
        emit_lget(b, LOC_TMP0);
        emit_lget(b, LOC_TMP0); emit_splat(b, kHalfPi); emit_simd(b, S_F32X4_GT);
        emit_simd(b, S_V128_BITSEL);
        emit_lset(b, LOC_TMP0);
        emit_splat(b, -kPi); emit_lget(b, LOC_TMP0); emit_simd(b, S_F32X4_SUB);
        emit_lget(b, LOC_TMP0);
        emit_lget(b, LOC_TMP0); emit_splat(b, -kHalfPi); emit_simd(b, S_F32X4_LT);
        emit_simd(b, S_V128_BITSEL);
        emit_lset(b, LOC_TMP0);
        emit_lget(b, LOC_TMP0); emit_lget(b, LOC_TMP0); emit_simd(b, S_F32X4_MUL);
        emit_lset(b, LOC_TMP1);
        emit_lget(b, LOC_TMP0);
        emit_splat(b, 1.0f);
        emit_lget(b, LOC_TMP1);
        emit_splat(b, -0.16666667f);
        emit_lget(b, LOC_TMP1);
        emit_splat(b, 0.0083333338f);
        emit_lget(b, LOC_TMP1);
        emit_splat(b, -0.0001984127f);
        emit_lget(b, LOC_TMP1);
        emit_splat(b, 2.7557319e-6f);
        emit_simd(b, S_F32X4_MUL); emit_simd(b, S_F32X4_ADD);
        emit_simd(b, S_F32X4_MUL); emit_simd(b, S_F32X4_ADD);
        emit_simd(b, S_F32X4_MUL); emit_simd(b, S_F32X4_ADD);
        emit_simd(b, S_F32X4_MUL); emit_simd(b, S_F32X4_ADD);
        emit_simd(b, S_F32X4_MUL);
        emit_rset(b, dstReg);
    }

    template <u32 N>
    static bool lower_inst_simd4(
        Bytes<N>& body, u8 op, u8 dst, u8 a, u8 b, u8 c, u8 imm, const float* consts) noexcept
    {
        switch (op) {
            case vm::OP_NOP:
                return true;
            case vm::OP_CONST:
                emit_splat(body, consts[imm]); emit_rset(body, dst); return true;
            case vm::OP_LOAD_IN:
                if (imm >= vm::IN_NB) return false;
                emit_lget(body, LOC_CUR_IN); emit_v128_load(body, static_cast<u32>(imm) * 16u); emit_rset(body, dst); return true;
            case vm::OP_STORE_OUT:
                if (imm >= kOutCount) return false;
                emit_lget(body, LOC_CUR_OUT); emit_rget(body, a); emit_v128_store(body, static_cast<u32>(imm) * 16u); return true;
            case vm::OP_MOV:
                emit_rget(body, a); emit_rset(body, dst); return true;
            case vm::OP_ADD:
                emit_rget(body, a); emit_rget(body, b); emit_simd(body, S_F32X4_ADD); emit_rset(body, dst); return true;
            case vm::OP_SUB:
                emit_rget(body, a); emit_rget(body, b); emit_simd(body, S_F32X4_SUB); emit_rset(body, dst); return true;
            case vm::OP_MUL:
                emit_rget(body, a); emit_rget(body, b); emit_simd(body, S_F32X4_MUL); emit_rset(body, dst); return true;
            case vm::OP_DIV:
                emit_rget(body, a); emit_rget(body, b); emit_simd(body, S_F32X4_DIV);
                emit_splat(body, 0.0f);
                emit_rget(body, b); emit_simd(body, S_F32X4_ABS); emit_splat(body, 1e-6f); emit_simd(body, S_F32X4_GT);
                emit_simd(body, S_V128_BITSEL); emit_rset(body, dst); return true;
            case vm::OP_MOD_K:
                emit_rget(body, a);
                emit_splat(body, consts[imm]);
                emit_rget(body, a); emit_splat(body, consts[imm + 1u]); emit_simd(body, S_F32X4_MUL);
                emit_simd(body, S_F32X4_FLOOR);
                emit_simd(body, S_F32X4_MUL);
                emit_simd(body, S_F32X4_SUB); emit_rset(body, dst); return true;
            case vm::OP_NEG:
                emit_rget(body, a); emit_simd(body, S_F32X4_NEG); emit_rset(body, dst); return true;
            case vm::OP_ABS:
                emit_rget(body, a); emit_simd(body, S_F32X4_ABS); emit_rset(body, dst); return true;
            case vm::OP_SQRT:
                emit_rget(body, a); emit_splat(body, 0.0f); emit_simd(body, S_F32X4_MAX);
                emit_simd(body, S_F32X4_SQRT); emit_rset(body, dst); return true;
            case vm::OP_FLOOR:
                emit_rget(body, a); emit_simd(body, S_F32X4_FLOOR); emit_rset(body, dst); return true;
            case vm::OP_CEIL:
                emit_rget(body, a); emit_simd(body, S_F32X4_CEIL); emit_rset(body, dst); return true;
            case vm::OP_TRUNC:
                emit_rget(body, a); emit_simd(body, S_F32X4_TRUNC); emit_rset(body, dst); return true;
            case vm::OP_FRACT:
                emit_rget(body, a); emit_rget(body, a); emit_simd(body, S_F32X4_FLOOR);
                emit_simd(body, S_F32X4_SUB); emit_rset(body, dst); return true;
            case vm::OP_MIN:
                emit_rget(body, a); emit_rget(body, b); emit_simd(body, S_F32X4_MIN); emit_rset(body, dst); return true;
            case vm::OP_MAX:
                emit_rget(body, a); emit_rget(body, b); emit_simd(body, S_F32X4_MAX); emit_rset(body, dst); return true;
            case vm::OP_SAT:
                emit_rget(body, a); emit_splat(body, 0.0f); emit_simd(body, S_F32X4_MAX);
                emit_splat(body, 1.0f); emit_simd(body, S_F32X4_MIN); emit_rset(body, dst); return true;
            case vm::OP_CLAMP:
                emit_rget(body, a); emit_rget(body, b); emit_simd(body, S_F32X4_MAX);
                emit_rget(body, c); emit_simd(body, S_F32X4_MIN); emit_rset(body, dst); return true;
            case vm::OP_MAD:
                emit_rget(body, a); emit_rget(body, b); emit_simd(body, S_F32X4_MUL);
                emit_rget(body, c); emit_simd(body, S_F32X4_ADD); emit_rset(body, dst); return true;
            case vm::OP_MIX:
                emit_rget(body, a);
                emit_rget(body, b); emit_rget(body, a); emit_simd(body, S_F32X4_SUB);
                emit_rget(body, c); emit_simd(body, S_F32X4_MUL);
                emit_simd(body, S_F32X4_ADD); emit_rset(body, dst); return true;
            case vm::OP_STEP:
                emit_splat(body, 1.0f); emit_splat(body, 0.0f);
                emit_rget(body, b); emit_rget(body, a); emit_simd(body, S_F32X4_GE);
                emit_simd(body, S_V128_BITSEL); emit_rset(body, dst); return true;
            case vm::OP_SELECT:
                emit_rget(body, b); emit_rget(body, c);
                emit_rget(body, a); emit_splat(body, 0.0f); emit_simd(body, S_F32X4_NE);
                emit_simd(body, S_V128_BITSEL); emit_rset(body, dst); return true;
            case vm::OP_LT:
            case vm::OP_LE:
            case vm::OP_GT:
            case vm::OP_GE:
            case vm::OP_EQ:
            case vm::OP_NE: {
                static constexpr u32 kCmpOps[6] = {
                    S_F32X4_LT, S_F32X4_LE, S_F32X4_GT, S_F32X4_GE, S_F32X4_EQ, S_F32X4_NE
                };
                emit_splat(body, 1.0f); emit_splat(body, 0.0f);
                emit_rget(body, a); emit_rget(body, b);
                emit_simd(body, kCmpOps[op - vm::OP_LT]);
                emit_simd(body, S_V128_BITSEL); emit_rset(body, dst); return true;
            }
            case vm::OP_EASE_IN_QUAD:
                emit_rget(body, a); emit_splat(body, 0.0f); emit_simd(body, S_F32X4_MAX);
                emit_splat(body, 1.0f); emit_simd(body, S_F32X4_MIN); emit_lset(body, LOC_TMP0);
                emit_lget(body, LOC_TMP0); emit_lget(body, LOC_TMP0); emit_simd(body, S_F32X4_MUL); emit_rset(body, dst); return true;
            case vm::OP_EASE_OUT_QUAD:
                emit_splat(body, 1.0f);
                emit_rget(body, a); emit_splat(body, 0.0f); emit_simd(body, S_F32X4_MAX);
                emit_splat(body, 1.0f); emit_simd(body, S_F32X4_MIN);
                emit_simd(body, S_F32X4_SUB); emit_lset(body, LOC_TMP0);
                emit_splat(body, 1.0f);
                emit_lget(body, LOC_TMP0); emit_lget(body, LOC_TMP0); emit_simd(body, S_F32X4_MUL);
                emit_simd(body, S_F32X4_SUB); emit_rset(body, dst); return true;
            case vm::OP_EASE_OUT_CUBIC:
                emit_splat(body, 1.0f);
                emit_rget(body, a); emit_splat(body, 0.0f); emit_simd(body, S_F32X4_MAX);
                emit_splat(body, 1.0f); emit_simd(body, S_F32X4_MIN);
                emit_simd(body, S_F32X4_SUB); emit_lset(body, LOC_TMP0);
                emit_splat(body, 1.0f);
                emit_lget(body, LOC_TMP0); emit_lget(body, LOC_TMP0); emit_simd(body, S_F32X4_MUL);
                emit_lget(body, LOC_TMP0); emit_simd(body, S_F32X4_MUL);
                emit_simd(body, S_F32X4_SUB); emit_rset(body, dst); return true;
            case vm::OP_EASE_OUT_BACK:
                emit_rget(body, a); emit_splat(body, 0.0f); emit_simd(body, S_F32X4_MAX);
                emit_splat(body, 1.0f); emit_simd(body, S_F32X4_MIN);
                emit_splat(body, 1.0f); emit_simd(body, S_F32X4_SUB); emit_lset(body, LOC_TMP0);
                emit_lget(body, LOC_TMP0); emit_lget(body, LOC_TMP0); emit_simd(body, S_F32X4_MUL); emit_lset(body, LOC_TMP1);
                emit_splat(body, 1.0f);
                emit_lget(body, LOC_TMP1);
                emit_splat(body, 1.70158f); emit_splat(body, 2.70158f); emit_lget(body, LOC_TMP0);
                emit_simd(body, S_F32X4_MUL); emit_simd(body, S_F32X4_ADD);
                emit_simd(body, S_F32X4_MUL); emit_simd(body, S_F32X4_ADD); emit_rset(body, dst); return true;
            case vm::OP_SMOOTHSTEP:
                emit_rget(body, c); emit_rget(body, a); emit_simd(body, S_F32X4_SUB);
                emit_rget(body, b); emit_rget(body, a); emit_simd(body, S_F32X4_SUB);
                emit_splat(body, 1e-6f); emit_simd(body, S_F32X4_MAX);
                emit_simd(body, S_F32X4_DIV);
                emit_splat(body, 0.0f); emit_simd(body, S_F32X4_MAX);
                emit_splat(body, 1.0f); emit_simd(body, S_F32X4_MIN);
                emit_lset(body, LOC_TMP0);
                emit_lget(body, LOC_TMP0); emit_lget(body, LOC_TMP0); emit_simd(body, S_F32X4_MUL);
                emit_splat(body, 3.0f); emit_splat(body, 2.0f); emit_lget(body, LOC_TMP0);
                emit_simd(body, S_F32X4_MUL); emit_simd(body, S_F32X4_SUB);
                emit_simd(body, S_F32X4_MUL); emit_rset(body, dst); return true;
            case vm::OP_SIN:
                emit_sin_simd4(body, a, dst, false); return true;
            case vm::OP_COS:
                emit_sin_simd4(body, a, dst, true); return true;
            default:
                return false;
        }
    }

    Bytes<16384u> out_{};
    u64           lastTapeKey_   = 0ULL;
    Status        lastStatus_    = Status::InvalidTape;
    u32           compiledCount_ = 0u;
};

} // namespace jit
} // namespace stockcut

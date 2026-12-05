// ============================================================================
// [ĐÁNH GIÁ ĐIỂM NGHẼN HỆ THỐNG]:
// 1. Duyệt cây phân cấp đệ quy trong Hot Path 60 FPS:
//    - Duyệt qua lại các node timeline làm phát sinh cache miss và chi phí con trỏ.
// 2. Kế thừa template lặp lại ở mỗi khung hình:
//    - Hỏi quan hệ cha-con liên tục làm giảm hiệu suất xử lý khung hình.
//
// [HƯỚNG KHẮC PHỤC TRIỆT ĐỂ — KHÔNG VÁ]:
// 1. Kế thừa 1 lần duy nhất ở Cold Path & Bộ nhớ chia sẻ:
//    - Con trỏ trực tiếp vào bộ nhớ phẳng của cha, đọc O(1) không duyệt cây.
// 2. Bitboard Layer Masking & Ngăn xếp lịch sử StateInfo:
//    - Lọc trạng thái layer bằng bitmask 64-bit và lưu vết vi sai kiểu Stockfish.
// ============================================================================
// Bottleneck: timeline stepping checks the fixed slot set and retains a 256-entry
// state history. Optimize only after measuring real slot density and seek patterns;
// keep state and bitboards in-place to preserve the zero-allocation frame path.
#include "position.h"
namespace stockcut {
namespace {
struct alignas(64) DefaultPositionShell {
    alignas(64) Position<> position{};
    u32 resetEpoch = 0u;
};

inline DefaultPositionShell& default_position_shell() noexcept {
    static DefaultPositionShell shell{};
    return shell;
}
}
// Returns the default native WASM-shell timeline instance by non-null reference.
Position<>& timeline_position() noexcept {
    return default_position_shell().position;
}
// Clears timeline state and resets Position's owned history ring without allocating memory.
void timeline_position_reset() {
    DefaultPositionShell& sh = default_position_shell();
    sh.position.clear();
    ++sh.resetEpoch;
}
u32 timeline_position_reset_epoch() noexcept {
    return default_position_shell().resetEpoch;
}
// Reserves the next slot in Position's owned L1-hot history ring.
StateInfo<>* timeline_position_alloc_state() {
    return &default_position_shell().position.next_state_slot();
}
// Advances native playback state cleanly inside Position's owned history ring (0 external ring, 0 copy!).
StateInfo<>* timeline_position_advance(TimePoint timeMs) {
    return &default_position_shell().position.advance(timeMs);
}
} // namespace stockcut

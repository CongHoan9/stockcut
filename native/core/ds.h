// ============================================================================
// CoreEngine - Self-Contained Monoid Groups & DOD Containers (Stockfish Architecture)
// ----------------------------------------------------------------------------
// [STOCKFISH DATA-STRUCTURE-CENTRIC & ALGEBRAIC MONOID FUSION]:
// - MonoidComposer<T>: Gấp Monoid tại compile-time với toán tử compose/union.
// - Group<T, Capacity, Indexed>: Nhóm Tự Chủ Đại Số hỗ trợ cả Append (Indexed=false)
//   và Cộng/Tách theo chỉ mục Z trên Arena Radix-64 (Indexed=true), không giới hạn 64.
// - BucketList: Danh sách khe chỉ mục không cấp phát động (Mask<Blocks>).
// ============================================================================
#pragma once
#include <type_traits>
#include "memory.h"
#include "mask.h"

namespace stockcut {

// Forward declarations of basic types needed for aliases
template<typename Real> struct Rect;
struct Transform2D;
struct ColorOp;

// ============================================================================
// 1. Monoid Traits & Composer
// ============================================================================
template <typename T>
struct MonoidComposer {
    static constexpr T identity() noexcept {
        if constexpr (requires { T::identity(); }) {
            return T::identity();
        } else {
            return T{};
        }
    }

    [[nodiscard]] [[gnu::always_inline]] static constexpr T compose(const T& a, const T& b) noexcept {
        if constexpr (requires { a.compose(b); }) {
            return a.compose(b);
        } else if constexpr (requires { a.union_with(b); }) {
            return a.union_with(b);
        } else if constexpr (requires { a * b; }) {
            return a * b;
        } else if constexpr (requires { a + b; }) {
            return a + b;
        } else {
            return b;
        }
    }
};



template <typename T>
struct is_expanding_group : std::false_type {};

template <typename T>
inline constexpr bool is_expanding_group_v = is_expanding_group<T>::value;

template <typename T>
inline constexpr bool is_contractive_group_v = !is_expanding_group_v<T>;

template <typename T>
struct MonoidTraits {
    static constexpr bool  IsExpanding   = is_expanding_group_v<T>;
    static constexpr usize GroupCapacity = IsExpanding ? 64 : 16;
};

// ============================================================================
// 2. Group<T, Capacity, Indexed>: Nhóm Tự Chủ Đại Số (Self-Contained Monoid Group)
//    - Indexed = false (mặc định): Nối 1 chiều O(1) không giới hạn 64 (Mask<kBlocks>).
//    - Indexed = true: Hỗ trợ Cộng (+fx) & Tách (-fx) tại chỉ mục Z bất kỳ
//      trên nền Arena<T, Capacity> Radix-64 + blockSummary[kBlocks], không cần f^-1,
//      bảo toàn 100% thứ tự Z và không giới hạn 64!
// ============================================================================
template <typename T, usize Capacity = MonoidTraits<T>::GroupCapacity, bool Indexed = false>
struct alignas(64) Group {
    static constexpr usize kBlocks = kMaskBlocksOf<Capacity>;
    using GroupMask = Mask<u64[kBlocks]>;
    struct EmptyGroupItems {};

    T summary = MonoidComposer<T>::identity();
    // Zero storage when contractive (!is_expanding_group_v<T>); Sentinel TailPad=1 when expanding!
    [[no_unique_address]] std::conditional_t<is_expanding_group_v<T>, Sentinel<T, Capacity, 0, 1>, EmptyGroupItems> items{};
    GroupMask activeMask{};
    u32 count = 0;

    using value_type = T;
    static constexpr usize capacity_value = Capacity;

    Group() noexcept = default;

    [[nodiscard]] static Group identity() noexcept {
        return Group{};
    }

    [[nodiscard]] [[gnu::always_inline]] inline Group compose(const Group& rhs) const noexcept {
        Group res;
        res.summary = MonoidComposer<T>::compose(summary, rhs.summary);
        res.count = count + rhs.count;
        res.activeMask = activeMask | rhs.activeMask;
        if constexpr (is_expanding_group_v<T>) {
            const usize limit1 = count < Capacity ? count : Capacity;
            for (usize i = 0; i < limit1; ++i) {
                res.items[i] = items[i];
            }
            const usize rem = Capacity > limit1 ? Capacity - limit1 : 0;
            const usize limit2 = rhs.count < rem ? rhs.count : rem;
            for (usize j = 0; j < limit2; ++j) {
                res.items[limit1 + j] = rhs.items[j];
            }
        }
        return res;
    }

    inline void reset() noexcept {
        summary = MonoidComposer<T>::identity();
        count = 0;
        activeMask.clear();
    }

    [[gnu::always_inline]] inline Group& operator<<(const T& item) noexcept {
        summary = MonoidComposer<T>::compose(summary, item);
        const bool inBounds = (count < Capacity);
        if (inBounds) activeMask.set_bit(count);
        if constexpr (is_expanding_group_v<T>) {
            items.write_or_sink(inBounds, count, item);
        }
        ++count;
        return *this;
    }

    template <usize OtherCap>
    [[gnu::always_inline]] inline Group& operator<<(const Group<T, OtherCap, false>& rhs) noexcept {
        summary = MonoidComposer<T>::compose(summary, rhs.summary);
        if constexpr (OtherCap == Capacity) {
            activeMask |= rhs.activeMask;
        } else {
            rhs.activeMask.for_each_active([&](u32 idx) {
                if (idx < Capacity) activeMask.set_bit(idx);
            });
        }
        if constexpr (is_expanding_group_v<T>) {
            const usize rem = Capacity > count ? Capacity - count : 0;
            const usize limit = rhs.count < rem ? rhs.count : rem;
            for (usize j = 0; j < limit; ++j) {
                items[count + j] = rhs.items[j];
            }
        }
        count += rhs.count;
        return *this;
    }

    template <bool CheckCapacity = false>
    [[gnu::always_inline]] inline Group& push_back(const T& item) noexcept {
        summary = MonoidComposer<T>::compose(summary, item);
        if constexpr (CheckCapacity) {
            const bool inBounds = (count < Capacity);
            if (inBounds) activeMask.set_bit(count);
            if constexpr (is_expanding_group_v<T>) items.write_or_sink(inBounds, count, item);
        } else {
            activeMask.set_bit(count);
            if constexpr (is_expanding_group_v<T>) items[count] = item;
        }
        ++count;
        return *this;
    }

    inline void push_back(const T& item) noexcept {
        push_back<true>(item);
    }

    template <usize OtherCap>
    inline void push_back(const Group<T, OtherCap, false>& rhs) noexcept {
        *this << rhs;
    }

    [[nodiscard]] inline const T& get_summary() const noexcept {
        return summary;
    }

    [[nodiscard]] inline T& get_summary() noexcept {
        return summary;
    }

    [[nodiscard]] inline constexpr auto collapsed_summary() const noexcept {
        if constexpr (requires { summary.collapsed_summary(); }) {
            return summary.collapsed_summary();
        } else {
            return summary;
        }
    }

    [[nodiscard]] inline constexpr operator const T&() const noexcept {
        return summary;
    }
    [[nodiscard]] inline constexpr operator T&() noexcept {
        return summary;
    }

    [[nodiscard]] inline constexpr usize size() const noexcept {
        return count;
    }

    [[nodiscard]] inline constexpr usize capacity() const noexcept {
        return Capacity;
    }

    [[nodiscard]] inline constexpr bool is_empty() const noexcept {
        return count == 0;
    }

    [[nodiscard]] inline constexpr bool is_identity() const noexcept {
        if constexpr (requires { summary.is_identity(); }) {
            return count == 0 || summary.is_identity();
        } else {
            return count == 0;
        }
    }

    constexpr T& operator[](usize index) noexcept {
        if constexpr (is_expanding_group_v<T>) {
            return items[index];
        } else {
            return summary;
        }
    }

    constexpr const T& operator[](usize index) const noexcept {
        if constexpr (is_expanding_group_v<T>) {
            return items[index];
        } else {
            return summary;
        }
    }

    constexpr T* begin() noexcept {
        if constexpr (is_expanding_group_v<T>) return items.begin();
        else return &summary;
    }
    constexpr const T* begin() const noexcept {
        if constexpr (is_expanding_group_v<T>) return items.begin();
        else return &summary;
    }
    constexpr T* end() noexcept {
        if constexpr (is_expanding_group_v<T>) return items.begin() + count;
        else return &summary + (count > 0 ? 1 : 0);
    }
    constexpr const T* end() const noexcept {
        if constexpr (is_expanding_group_v<T>) return items.begin() + count;
        else return &summary + (count > 0 ? 1 : 0);
    }
    constexpr T* data() noexcept {
        if constexpr (is_expanding_group_v<T>) return items.data();
        else return &summary;
    }
    constexpr const T* data() const noexcept {
        if constexpr (is_expanding_group_v<T>) return items.data();
        else return &summary;
    }
    [[nodiscard]] inline constexpr Span<const T> as_span() const noexcept {
        if constexpr (is_expanding_group_v<T>) {
            return Span<const T>(items.data(), count < Capacity ? count : Capacity);
        } else {
            return Span<const T>(&summary, count > 0 ? 1 : 0);
        }
    }

    template <typename Fn>
    inline void for_each_active(Fn&& fn) const noexcept {
        if constexpr (is_expanding_group_v<T>) {
            activeMask.for_each_active([&](u32 idx) {
                if (idx < count && idx < Capacity) {
                    fn(idx, items[idx]);
                }
            });
        } else {
            if (activeMask.any()) {
                fn(0u, summary);
            }
        }
    }
};

// Specialization: Group<T, Capacity, true> — Indexed Dynamic Monoid Group trên Arena Radix-64
// Hỗ trợ Cộng (+fx) và Tách (-fx) tại chỉ mục Z bất kỳ (không giới hạn 64, 0 nghịch đảo f^-1)
template <typename T, usize Capacity>
struct alignas(64) Group<T, Capacity, true> {
    static constexpr usize kBlocks = kMaskBlocksOf<Capacity>;
    using value_type = T;
    static constexpr usize capacity_value = Capacity;

    T summary = MonoidComposer<T>::identity();
    Arena<T, Capacity> arena; // KHONG CO {}
    MultiArray<T, kBlocks> blockSummary;
    u32 count = 0u;

    Group() noexcept {
        reset();
    }

    inline void reset() noexcept {
        summary = MonoidComposer<T>::identity();
        arena.clear();
        for (usize b = 0u; b < kBlocks; ++b) {
            blockSummary[b] = summary;
        }
        count = 0u;
    }

    // PHÉP CỘNG HÀM (+fx) tại vị trí Z bất kỳ (0..Capacity-1)
    [[gnu::always_inline]] inline void add(u32 zRank, const T& fn) noexcept {
        if (zRank >= Capacity) [[unlikely]] return;
        const bool was = arena.test_mark(zRank);
        arena[zRank] = fn;
        arena.set_mark(zRank, true);
        count += static_cast<u32>(!was);
        recompute_block(zRank >> 6);
    }

    // PHÉP TÁCH HÀM (-fx) tại vị trí Z bất kỳ: 0 f^-1, 0 trôi float, bảo toàn thứ tự Z
    [[gnu::always_inline]] inline void remove(u32 zRank) noexcept {
        if (zRank >= Capacity) [[unlikely]] return;
        const bool was = arena.test_mark(zRank);
        arena.set_mark(zRank, false);
        count -= static_cast<u32>(was);
        recompute_block(zRank >> 6);
    }

    [[nodiscard]] [[gnu::always_inline]] inline const T& get_summary() const noexcept { return summary; }
    [[nodiscard]] [[gnu::always_inline]] inline T& get_summary() noexcept { return summary; }
    [[nodiscard]] [[gnu::always_inline]] inline bool has(u32 zRank) const noexcept { return arena.test_mark(zRank); }
    [[nodiscard]] [[gnu::always_inline]] inline const T& operator[](usize zRank) const noexcept { return arena[zRank]; }
    [[nodiscard]] [[gnu::always_inline]] inline usize size() const noexcept { return count; }
    [[nodiscard]] [[gnu::always_inline]] inline constexpr usize capacity() const noexcept { return Capacity; }
    [[nodiscard]] [[gnu::always_inline]] inline bool is_empty() const noexcept { return count == 0u; }
    [[nodiscard]] [[gnu::always_inline]] inline bool is_identity() const noexcept {
        if constexpr (requires { summary.is_identity(); }) {
            return count == 0u || summary.is_identity();
        } else {
            return count == 0u;
        }
    }

    template <typename Fn>
    inline void for_each_active(Fn&& fn) const noexcept {
        arena.for_each_active([&](const T& item, u32 idx) {
            fn(idx, item);
        });
    }

private:
    [[gnu::always_inline]] inline void recompute_block(usize b) noexcept {
        T acc = MonoidComposer<T>::identity();
        u64 w = arena.leaf_word(b);
        const T* basePtr = arena.data() + (b << 6);
        while (w) {
            const u32 bit = BitOps<u64>::pop_lsb(w);
            acc = MonoidComposer<T>::compose(acc, basePtr[bit]);
        }
        blockSummary[b] = acc;

        if constexpr (kBlocks == 1u) {
            summary = acc;
        } else {
            T rootAcc = MonoidComposer<T>::identity();
            arena.for_each_nonempty_block([&](usize blkIdx) {
                rootAcc = MonoidComposer<T>::compose(rootAcc, blockSummary[blkIdx]);
            });
            summary = rootAcc;
        }
    }
};

// ============================================================================
// 2b. Ring<T, Depth>: Struct Tiện Ích Bộ Đệm Xoay Vòng N Tầng (GEMINI.md Rule 7)
// ----------------------------------------------------------------------------
// - Depth = 2: Ping-Pong Buffer (Dual FBO / Swapchain) đảo bit 1-bit XOR ^= 1.
// - Depth = 3: Triple-Buffering Pipelining (Frame N GPU, N+1 CPU Pack, N+2 Prefetch).
// - Depth = 5: Penta-Buffering PBO Streaming triệt tiêu 100% DMA Stall.
// ============================================================================
template <typename T, usize Depth = 2>
struct alignas(alignof(T) > 16 ? alignof(T) : 16) Ring {
    MultiArray<T, Depth> slices{};
    u32 cur = 0;

    static constexpr usize DEPTH = Depth;

    constexpr Ring() noexcept = default;

    [[gnu::always_inline]] inline void advance() noexcept {
        if constexpr (Depth == 2) {
            cur ^= 1u;
        } else if constexpr ((Depth & (Depth - 1)) == 0) {
            cur = (cur + 1u) & static_cast<u32>(Depth - 1u);
        } else {
            cur = (cur + 1u < Depth) ? (cur + 1u) : 0u;
        }
    }

    [[nodiscard]] [[gnu::always_inline]] inline T& current() noexcept { return slices[cur]; }
    [[nodiscard]] [[gnu::always_inline]] inline const T& current() const noexcept { return slices[cur]; }

    [[nodiscard]] [[gnu::always_inline]] inline T& previous() noexcept {
        if constexpr (Depth == 2) {
            return slices[cur ^ 1u];
        } else {
            const u32 prev = (cur == 0u) ? static_cast<u32>(Depth - 1u) : (cur - 1u);
            return slices[prev];
        }
    }
    [[nodiscard]] [[gnu::always_inline]] inline const T& previous() const noexcept {
        if constexpr (Depth == 2) {
            return slices[cur ^ 1u];
        } else {
            const u32 prev = (cur == 0u) ? static_cast<u32>(Depth - 1u) : (cur - 1u);
            return slices[prev];
        }
    }

    [[nodiscard]] [[gnu::always_inline]] inline T& next() noexcept {
        if constexpr (Depth == 2) {
            return slices[cur ^ 1u];
        } else {
            const u32 n = (cur + 1u < Depth) ? (cur + 1u) : 0u;
            return slices[n];
        }
    }
    [[nodiscard]] [[gnu::always_inline]] inline const T& next() const noexcept {
        if constexpr (Depth == 2) {
            return slices[cur ^ 1u];
        } else {
            const u32 n = (cur + 1u < Depth) ? (cur + 1u) : 0u;
            return slices[n];
        }
    }

    [[nodiscard]] [[gnu::always_inline]] inline u32 index() const noexcept { return cur; }
    [[nodiscard]] [[gnu::always_inline]] inline u32 previous_index() const noexcept {
        if constexpr (Depth == 2) return cur ^ 1u;
        return (cur == 0u) ? static_cast<u32>(Depth - 1u) : (cur - 1u);
    }
    [[nodiscard]] [[gnu::always_inline]] inline u32 next_index() const noexcept {
        if constexpr (Depth == 2) return cur ^ 1u;
        return (cur + 1u < Depth) ? (cur + 1u) : 0u;
    }
    [[nodiscard]] [[gnu::always_inline]] inline u32 offset_index(u32 steps) const noexcept {
        return (cur + steps) % static_cast<u32>(Depth);
    }
    [[nodiscard]] [[gnu::always_inline]] inline T& operator[](usize idx) noexcept { return slices[idx]; }
    [[nodiscard]] [[gnu::always_inline]] inline const T& operator[](usize idx) const noexcept { return slices[idx]; }
    [[nodiscard]] [[gnu::always_inline]] inline T* data() noexcept { return slices.data(); }
    [[nodiscard]] [[gnu::always_inline]] inline const T* data() const noexcept { return slices.data(); }
    inline void reset() noexcept { cur = 0; }
};



// Specialization of is_expanding_group & MonoidTraits for nested Group<InnerT, InnerCap, InnerIdx>
template <typename InnerT, usize InnerCap, bool InnerIdx>
struct is_expanding_group<Group<InnerT, InnerCap, InnerIdx>> : std::bool_constant<is_expanding_group_v<InnerT>> {};

template <typename InnerT, usize InnerCap, bool InnerIdx>
struct MonoidTraits<Group<InnerT, InnerCap, InnerIdx>> {
    static constexpr bool  IsExpanding   = is_expanding_group_v<InnerT>;
    static constexpr usize GroupCapacity = 16;
};

// C++20 Concept for Monoid Groups
template <typename G>
concept AnyGroup = requires(const G& g) {
    typename G::value_type;
    { g.get_summary() } -> std::convertible_to<const typename G::value_type&>;
    { g.is_identity() } -> std::convertible_to<bool>;
    { g.size() } -> std::convertible_to<usize>;
};

// ============================================================================
// 5. BucketList<Slots, MaxElements>: Danh Sách Khe Chỉ Mục Không Cấp Phát
// ============================================================================
template <usize Slots, usize MaxElements>
struct alignas(64) BucketList {
    using SlotMask = Mask<u64[kMaskBlocksOf<Slots>]>;

    MultiArray<i16, Slots + 1> head; // KHÔNG CÓ {}
    MultiArray<i16, MaxElements> next; // KHÔNG CÓ {}
    SlotMask activeSlotsMask{};

    BucketList() noexcept = default;

    inline void reset() noexcept {
        head.fill(-1);
        next.fill(-1);
        activeSlotsMask.clear();
    }

    template <bool CheckBounds = false>
    [[gnu::always_inline]] inline void add(u32 slot, u32 elemIdx) noexcept {
        if constexpr (CheckBounds) {
            const u32 safeSlot = (slot < Slots) ? slot : static_cast<u32>(Slots);
            if (elemIdx < MaxElements) {
                next[elemIdx] = head[safeSlot];
                head[safeSlot] = static_cast<i16>(elemIdx);
                if (slot < Slots) activeSlotsMask.set_bit(slot);
            }
        } else {
            next[elemIdx] = head[slot];
            head[slot] = static_cast<i16>(elemIdx);
            activeSlotsMask.set_bit(slot);
        }
    }

    template <bool CheckBounds = false>
    [[nodiscard]] inline i16 first(u32 slot) const noexcept {
        if constexpr (CheckBounds) {
            const u32 safeSlot = (slot < Slots) ? slot : static_cast<u32>(Slots);
            return head[safeSlot];
        } else {
            return head[slot];
        }
    }

    template <bool CheckBounds = false>
    [[nodiscard]] inline i16 next_elem(u32 elemIdx) const noexcept {
        if constexpr (CheckBounds) {
            return (elemIdx < MaxElements) ? next[elemIdx] : -1;
        } else {
            return next[elemIdx];
        }
    }

    template <bool CheckBounds = false, typename Fn>
    inline void for_each_in_slot(u32 slot, Fn&& fn) const noexcept {
        for (i16 idx = first<CheckBounds>(slot); idx != -1; idx = next_elem<CheckBounds>(idx)) {
            fn(static_cast<u32>(idx));
        }
    }
    [[nodiscard]] inline bool has_active_slots() const noexcept {
        return activeSlotsMask.any();
    }

    template <typename Fn>
    inline void for_each_active_slot(Fn&& fn) const noexcept {
        activeSlotsMask.for_each_active([&](u32 slot) {
            for_each_in_slot(slot, [&](u32 elemIdx) {
                fn(slot, elemIdx);
            });
        });
    }
};

// Dynamic Mask-Inf specialization BucketList<0, 0>: O(active) reset, unlimited slots & elements!
// Reserve once before hot loops so CheckBounds=false emits ZERO runtime bounds branches!
template <>
struct alignas(64) BucketList<0, 0> {
    MultiArray<i32[], 64>  head;
    MultiArray<i32[], 256> next;
    Mask<u64[], 4>         activeSlotsMask{};

    BucketList() noexcept = default;

    inline void reserve(u32 neededSlots, u32 neededElems) noexcept {
        if (neededSlots > head.capacity()) [[unlikely]] head.ensure_capacity(neededSlots, -1);
        if (neededElems > next.capacity()) [[unlikely]] next.ensure_capacity(neededElems, -1);
    }

    inline void reset() noexcept {
        activeSlotsMask.for_each_active([&](u32 s) noexcept {
            head[s] = -1;
        });
        activeSlotsMask.clear();
    }

    template <bool CheckBounds = false>
    [[gnu::always_inline]] inline void add(u32 slot, u32 elemIdx) noexcept {
        if constexpr (CheckBounds) {
            if (slot >= ROOT_SLOT_SENTINEL) return;
            if (slot >= head.capacity()) [[unlikely]] head.ensure_capacity(slot + 1u, -1);
            if (elemIdx >= next.capacity()) [[unlikely]] next.ensure_capacity(elemIdx + 1u, -1);
        } else {
            assert(slot < head.capacity() && elemIdx < next.capacity());
        }
        next[elemIdx] = head[slot];
        head[slot] = static_cast<i32>(elemIdx);
        activeSlotsMask.set_bit(slot, true);
    }

    template <bool CheckBounds = false>
    [[nodiscard]] [[gnu::always_inline]] inline i32 first(u32 slot) const noexcept {
        if constexpr (CheckBounds) {
            return (slot < head.capacity()) ? head[slot] : -1;
        } else {
            assert(slot < head.capacity());
            return head[slot];
        }
    }

    template <bool CheckBounds = false>
    [[nodiscard]] [[gnu::always_inline]] inline i32 next_elem(u32 elemIdx) const noexcept {
        if constexpr (CheckBounds) {
            return (elemIdx < next.capacity()) ? next[elemIdx] : -1;
        } else {
            assert(elemIdx < next.capacity());
            return next[elemIdx];
        }
    }

    template <bool CheckBounds = false, typename Fn>
    inline void for_each_in_slot(u32 slot, Fn&& fn) const noexcept {
        if constexpr (CheckBounds) {
            if (slot >= head.capacity()) return;
        } else {
            assert(slot < head.capacity());
        }
        for (i32 idx = head[slot]; idx != -1; idx = next[static_cast<u32>(idx)]) {
            fn(static_cast<u32>(idx));
        }
    }

    [[nodiscard]] inline bool has_active_slots() const noexcept {
        return activeSlotsMask.any();
    }

    template <typename Fn>
    inline void for_each_active_slot(Fn&& fn) const noexcept {
        activeSlotsMask.for_each_active([&](u32 slot) {
            for_each_in_slot<false>(slot, [&](u32 elemIdx) {
                fn(slot, elemIdx);
            });
        });
    }
};

// ============================================================================
// 10. Packed<T, N>: Nén N phần tử kiểu T vào 1 thanh ghi integer (Zero-Loop SWAR)
// ============================================================================
template <typename T = u8, usize N = (sizeof(u64) / sizeof(T))>
struct alignas(sizeof(T) * N <= 4 ? 4 : 8) Packed {
    static_assert(sizeof(T) * N <= 8, "Packed must fit within a single 64-bit register");
    using RawType = std::conditional_t<(sizeof(T) * N <= 4), u32, u64>;
    static constexpr RawType kEmptyMask = ~RawType(0);

    RawType raw = kEmptyMask;

    constexpr Packed() noexcept = default;
    constexpr explicit Packed(RawType val) noexcept : raw(val) {}

    [[gnu::always_inline]] inline void clear() noexcept {
        raw = kEmptyMask;
    }

    [[gnu::always_inline]] inline bool push_next_if(bool cond, T val) noexcept {
        if constexpr (sizeof(T) == 1 && N <= 8) {
            const u64 inv = ~raw;
            const u64 zeroBytes = (inv - 0x0101010101010101ULL) & ~inv & 0x8080808080808080ULL;
            const bool canPush = cond & (zeroBytes != 0ULL);
            const u32 shift = (static_cast<u32>(__builtin_ctzll(zeroBytes | 0x8000000000000000ULL)) >> 3) << 3;
            const u64 writeMask = canPush ? (0xFFULL << shift) : 0ULL;
            raw = (raw & ~writeMask) | (canPush ? (static_cast<u64>(val) << shift) : 0ULL);
            return canPush;
        } else if constexpr (sizeof(T) == 2 && N <= 4) {
            const u64 inv = ~raw;
            const u64 zeroWords = (inv - 0x0001000100010001ULL) & ~inv & 0x8000800080008000ULL;
            const bool canPush = cond & (zeroWords != 0ULL);
            const u32 shift = (static_cast<u32>(__builtin_ctzll(zeroWords | 0x8000000000000000ULL)) >> 4) << 4;
            const u64 writeMask = canPush ? (0xFFFFULL << shift) : 0ULL;
            raw = (raw & ~writeMask) | (canPush ? (static_cast<u64>(val) << shift) : 0ULL);
            return canPush;
        } else {
            const u64 inv = ~raw;
            const u64 zeroDwords = (inv - 0x0000000100000001ULL) & ~inv & 0x8000000080000000ULL;
            const bool canPush = cond & (zeroDwords != 0ULL);
            const u32 shift = (static_cast<u32>(__builtin_ctzll(zeroDwords | 0x8000000000000000ULL)) >> 5) << 5;
            const u64 writeMask = canPush ? (0xFFFFFFFFULL << shift) : 0ULL;
            raw = (raw & ~writeMask) | (canPush ? (static_cast<u64>(val) << shift) : 0ULL);
            return canPush;
        }
    }

    template <bool Cond = true>
    [[gnu::always_inline]] inline bool push_next_if(T val) noexcept {
        return push_next_if(Cond, val);
    }

    [[gnu::always_inline]] inline void push_back_if(bool cond, T val) noexcept {
        push_next_if(cond, val);
    }

    [[gnu::always_inline]] inline void push_back_if(T val) noexcept {
        push_next_if(true, val);
    }

    [[gnu::always_inline]] inline bool push(T val) noexcept {
        return push_next_if(true, val);
    }

    [[nodiscard]] [[gnu::always_inline]] inline T operator[](usize idx) const noexcept {
        return static_cast<T>((raw >> (idx * (sizeof(T) * 8))) & static_cast<RawType>(static_cast<T>(~0)));
    }

    [[nodiscard]] [[gnu::always_inline]] inline u32 count() const noexcept {
        if constexpr (sizeof(T) == 1 && N <= 8) {
            const u64 inv = ~raw;
            const u64 zeroBytes = (inv - 0x0101010101010101ULL) & ~inv & 0x8080808080808080ULL;
            return static_cast<u32>(N - __builtin_popcountll(zeroBytes));
        } else {
            u32 cnt = 0;
            for (usize k = 0; k < N; ++k) {
                cnt += static_cast<u32>((*this)[k] != static_cast<T>(~0));
            }
            return cnt;
        }
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool is_empty() const noexcept {
        return raw == kEmptyMask;
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool contains(T val) const noexcept {
        if constexpr (sizeof(T) == 1 && N <= 8) {
            const u64 v = static_cast<u64>(val);
            const u64 broadcast = v | (v << 8) | (v << 16) | (v << 24) |
                                  (v << 32) | (v << 40) | (v << 48) | (v << 56);
            const u64 diff = raw ^ broadcast;
            return ((diff - 0x0101010101010101ULL) & ~diff & 0x8080808080808080ULL) != 0ULL;
        } else {
            for (usize k = 0; k < N; ++k) {
                if ((*this)[k] == val) return true;
            }
            return false;
        }
    }
};

using Token = Packed<u8, 8>;

// ============================================================================
// 11. Cluster<EntryT, WayCount = 4>: Cụm Bộ Nhớ N-Way Căn Lề Cacheline (Stockfish TTCluster)
// 64-byte L1 Cacheline Resident, Zero False Sharing, Unrolled Parallel Probe
// ============================================================================
template <typename EntryT, usize SizeParam = tier::Normal>
struct alignas(alignof(EntryT) > 64 ? alignof(EntryT) : 64) Cluster {
    static constexpr usize WayCount = (SizeParam >= 16 && (SizeParam % sizeof(EntryT) == 0)) 
        ? (SizeParam / sizeof(EntryT)) 
        : (SizeParam > 0 ? SizeParam : 1);
    static constexpr usize kWayCount = WayCount;
    static constexpr usize kByteSize = SizeParam >= 16 ? SizeParam : (WayCount * sizeof(EntryT));

    union {
        MultiArray<EntryT, WayCount> entries;
        MultiArray<EntryT, WayCount> slots;
    };

    constexpr Cluster() noexcept : entries() {}

    [[nodiscard]] [[gnu::always_inline]] inline EntryT* data() noexcept {
        return entries.data();
    }
    [[nodiscard]] [[gnu::always_inline]] inline const EntryT* data() const noexcept {
        return entries.data();
    }
    [[nodiscard]] [[gnu::always_inline]] inline EntryT& operator[](usize idx) noexcept {
        return entries[idx];
    }
    [[nodiscard]] [[gnu::always_inline]] inline const EntryT& operator[](usize idx) const noexcept {
        return entries[idx];
    }
    [[nodiscard]] [[gnu::always_inline]] inline EntryT* begin() noexcept {
        return entries.begin();
    }
    [[nodiscard]] [[gnu::always_inline]] inline const EntryT* begin() const noexcept {
        return entries.begin();
    }
    [[nodiscard]] [[gnu::always_inline]] inline EntryT* end() noexcept {
        return entries.end();
    }
    [[nodiscard]] [[gnu::always_inline]] inline const EntryT* end() const noexcept {
        return entries.end();
    }

    template <bool Cond = true>
    [[gnu::always_inline]] inline bool push_next_if(const EntryT& entry) noexcept {
        return push_next_if(Cond, entry);
    }

    [[gnu::always_inline]] inline bool push_next_if(bool cond, const EntryT& entry) noexcept {
        if (!cond) return false;
        for (usize k = 0; k < WayCount; ++k) {
            if constexpr (requires { entries[k].key; }) {
                if (entries[k].key == 0) {
                    entries[k] = entry;
                    return true;
                }
            } else {
                entries[k] = entry;
                return true;
            }
        }
        return false;
    }

    [[gnu::always_inline]] inline void push_back_if(bool cond, const EntryT& entry) noexcept {
        push_next_if(cond, entry);
    }

    [[gnu::always_inline]] inline void push_back_if(const EntryT& entry) noexcept {
        push_next_if(true, entry);
    }

    inline void clear() noexcept {
        for (usize k = 0; k < WayCount; ++k) {
            if constexpr (requires { entries[k].clear(); }) {
                entries[k].clear();
            } else {
                std::memset(&entries[k], 0, sizeof(EntryT));
            }
        }
    }
};

// ============================================================================
// 12. Chunk<T, MaskT = u64, Size = 4>: Cấu Trúc Phân Lát Miền Thời Gian / Không Gian
// Căn lề Cacheline (64 bytes), Zero-Loop SIMD / SWAR branchless interval slicing
// ============================================================================
template <typename T = void, typename MaskT = Mask<u64[1]>, usize Size = 4>
struct alignas(sizeof(T) + sizeof(MaskT) * Size <= 32 ? 32 : 64) Chunk {
    static constexpr usize kSize = Size;
    using ValueType = T;
    using MaskType  = MaskT;

    union {
        MultiArray<MaskT, Size> mask; // Bitboards / Lát cắt trạng thái
        MultiArray<MaskT, Size> bb;
    };
    T payload;                    // Dữ liệu chuyên biệt (Transitions, Zobrist, Occlusion, Audio)

    constexpr Chunk() noexcept : mask{}, payload{} {}

    [[nodiscard]] [[gnu::always_inline]] inline MaskT& operator[](usize i) noexcept {
        return mask[i];
    }
    [[nodiscard]] [[gnu::always_inline]] inline const MaskT& operator[](usize i) const noexcept {
        return mask[i];
    }

    inline void clear() noexcept {
        for (usize i = 0; i < Size; ++i) {
            mask[i] = MaskT{};
        }
        payload = T{};
    }
};

template <typename MaskT, usize Size>
struct alignas(sizeof(MaskT) * Size <= 32 ? 32 : 64) Chunk<void, MaskT, Size> {
    static constexpr usize kSize = Size;
    using MaskType  = MaskT;

    MultiArray<MaskT, Size> mask;

    constexpr Chunk() noexcept : mask{} {}

    [[nodiscard]] [[gnu::always_inline]] inline MaskT& operator[](usize i) noexcept {
        return mask[i];
    }
    [[nodiscard]] [[gnu::always_inline]] inline const MaskT& operator[](usize i) const noexcept {
        return mask[i];
    }

    inline void clear() noexcept {
        for (usize i = 0; i < Size; ++i) {
            mask[i] = MaskT{};
        }
    }
};

// ============================================================================
// 13. Horner<MaxTracks>: Timeline-as-Bytecode ISA (SIMD128 Horner FMA)
// Compiles any elementary interval's animated properties (Linear, EaseIn,
// EaseOut, EaseInOut, Cubic Bezier) into flat 64B-aligned SoA polynomials:
//   Val(tau) = ((c3 * tau + c2) * tau + c1) * tau + c0
// Hot Path: 0 if-branches, 0 easing switches, 0 keyframe binary search,
//           0 divisions — evaluates 4 tracks per 3 SIMD128 mul-add instructions!
// ============================================================================
template <usize MaxTracks = 64u>
struct alignas(64) Horner {
    static_assert((MaxTracks % 4u) == 0u, "MaxTracks must be a multiple of 4 for SIMD128");
    static constexpr usize kMaxTracks = MaxTracks;

    alignas(64) MultiArray<float, MaxTracks> c0; // Constant term  (value at tau=0)
    alignas(64) MultiArray<float, MaxTracks> c1; // Linear term    (tau^1)
    alignas(64) MultiArray<float, MaxTracks> c2; // Quadratic term (tau^2)
    alignas(64) MultiArray<float, MaxTracks> c3; // Cubic term     (tau^3)
    // Tail metadata tightly packed into exact cachelines (Horner<16>: 32B+16B+16B = 64B, ZERO padding!)
    MultiArray<u16,   MaxTracks> targetSlot;
    MultiArray<u8,    MaxTracks> targetReg;
    float tStartMs    = 0.0f;
    float invSpanMs   = 0.0f;
    u32   trackCount  = 0u;
    u32   paddedQuads = 0u; // ceil(trackCount / 4) * 4

    inline void reset(float startMs, float endMs) noexcept {
        tStartMs = startMs;
        const float span = endMs - startMs;
        invSpanMs = (span > 1e-6f) ? (1.0f / span) : 0.0f;
        trackCount = 0u;
        paddedQuads = 0u;
    }

    inline void push_cubic(u16 slot, u8 regAddr, float k0, float k1, float k2, float k3) noexcept {
        const u32 idx = trackCount;
        c0[idx] = k0; c1[idx] = k1; c2[idx] = k2; c3[idx] = k3;
        targetSlot[idx] = slot;
        targetReg[idx]  = regAddr;
        ++trackCount;
        paddedQuads = (trackCount + 3u) & ~3u;
    }

    // Exact polynomial bakes (0 approximation error!)
    inline void bake_linear(u16 slot, u8 regAddr, float a, float b) noexcept {
        push_cubic(slot, regAddr, a, b - a, 0.0f, 0.0f);
    }
    inline void bake_ease_in(u16 slot, u8 regAddr, float a, float b) noexcept {
        push_cubic(slot, regAddr, a, 0.0f, b - a, 0.0f);
    }
    inline void bake_ease_out(u16 slot, u8 regAddr, float a, float b) noexcept {
        const float d = b - a;
        push_cubic(slot, regAddr, a, 2.0f * d, -d, 0.0f);
    }
    inline void bake_ease_in_out(u16 slot, u8 regAddr, float a, float b) noexcept {
        const float d = b - a;
        push_cubic(slot, regAddr, a, 0.0f, 3.0f * d, -2.0f * d);
    }

    // Universal degree-3 polynomial basis bake: Val(tau) = a + (b - a) * (((k[3]*tau + k[2])*tau + k[1])*tau + k[0])
    [[gnu::always_inline]] inline void bake_cubic_coeffs(const float k[4], u16 slot, u8 regAddr, float a, float b) noexcept {
        const float d = b - a;
        push_cubic(slot, regAddr, a + d * k[0], d * k[1], d * k[2], d * k[3]);
    }

    // Compile-time unrolled SIMD128 Horner FMA (0 loop-bound branches -> < 15ns for 64 tracks!)
    template <u32 Quads>
    [[gnu::always_inline]] inline void eval_tau_fixed(float tau, float* __restrict outVals) const noexcept {
        static_assert(Quads * 4u <= MaxTracks, "Quads exceeds Horner MaxTracks");
#if defined(__wasm_simd128__)
        const v128_t vt = wasm_f32x4_splat(tau);
        #pragma clang loop unroll(full)
        for (u32 q = 0u; q < Quads; ++q) {
            const u32 i = q * 4u;
            const v128_t v3 = wasm_v128_load(&c3[i]);
            const v128_t v2 = wasm_v128_load(&c2[i]);
            const v128_t v1 = wasm_v128_load(&c1[i]);
            const v128_t v0 = wasm_v128_load(&c0[i]);
            v128_t acc = wasm_f32x4_add(wasm_f32x4_mul(v3, vt), v2);
            acc        = wasm_f32x4_add(wasm_f32x4_mul(acc, vt), v1);
            acc        = wasm_f32x4_add(wasm_f32x4_mul(acc, vt), v0);
            wasm_v128_store(&outVals[i], acc);
        }
#else
        #pragma clang loop unroll(full)
        for (u32 i = 0u; i < Quads * 4u; ++i) {
            outVals[i] = ((c3[i] * tau + c2[i]) * tau + c1[i]) * tau + c0[i];
        }
#endif
    }

    // Hot Path: Pure Straight-Line SIMD128 Horner FMA (0 if, 0 switch, 0 div)
    [[gnu::always_inline]] inline void eval_tau(float tau, float* __restrict outVals) const noexcept {
#if defined(__wasm_simd128__)
        const v128_t vt = wasm_f32x4_splat(tau);
        for (u32 i = 0u; i < paddedQuads; i += 4u) {
            const v128_t v3 = wasm_v128_load(&c3[i]);
            const v128_t v2 = wasm_v128_load(&c2[i]);
            const v128_t v1 = wasm_v128_load(&c1[i]);
            const v128_t v0 = wasm_v128_load(&c0[i]);
            v128_t acc = wasm_f32x4_add(wasm_f32x4_mul(v3, vt), v2);
            acc        = wasm_f32x4_add(wasm_f32x4_mul(acc, vt), v1);
            acc        = wasm_f32x4_add(wasm_f32x4_mul(acc, vt), v0);
            wasm_v128_store(&outVals[i], acc);
        }
#else
        for (u32 i = 0u; i < paddedQuads; ++i) {
            outVals[i] = ((c3[i] * tau + c2[i]) * tau + c1[i]) * tau + c0[i];
        }
#endif
    }

    [[gnu::always_inline]] inline void eval_at_ms(float nowMs, float* __restrict outVals) const noexcept {
        const float tau = clamp((nowMs - tStartMs) * invSpanMs, 0.0f, 1.0f);
        eval_tau(tau, outVals);
    }
};

// ============================================================================
// RangePacker<MaxRanges>: 1D SWAR Carry-Ripple Contiguous Byte-Range DMA Packer
// ============================================================================
template <usize MaxRanges = 32u>
struct alignas(16) RangePacker {
    struct alignas(16) Range {
        u32 byteOffset;
        u32 byteSize;
        u16 slotStart;
        u16 slotCount;
        u32 slotEnd;
    };
    static_assert(sizeof(Range) == 16 && alignof(Range) == 16, "Range must be 16B aligned for std430");

    MultiArray<Range, MaxRanges> ranges;
    u32 rangeCount = 0u;
    u32 totalSlots = 0u;
    u32 totalSlotsQueued = 0u;

    inline void clear() noexcept {
        rangeCount = 0u;
        totalSlots = 0u;
        totalSlotsQueued = 0u;
    }

    inline void pack_u64(u64 dirtyBB, u32 baseSlot = 0u, u32 slotBytes = 64u) noexcept {
        u64 bb = dirtyBB;
        u32 rc = rangeCount;
        u32 tot = 0u;
        Range* __restrict dst = ranges.data();
        while (bb != 0ULL) {
            const u32 startBit = BitOps<u64>::lsb(bb);
            const u64 lsbBit   = bb & (~bb + 1ULL);
            const u64 nextBB   = bb & (bb + lsbBit);
            const u64 runBits  = bb ^ nextBB;
            const u32 actualRun = (BitOps<u64>::msb(runBits) + 1u) - startBit;
            const u32 slotStart = baseSlot + startBit;
            assert(rc < MaxRanges);
            Range& r = dst[rc++];
            r.slotStart  = static_cast<u16>(slotStart);
            r.slotCount  = static_cast<u16>(actualRun);
            r.byteOffset = slotStart * slotBytes;
            r.byteSize   = actualRun * slotBytes;
            r.slotEnd    = slotStart + actualRun;
            tot         += actualRun;
            bb = nextBB;
        }
        rangeCount        = rc;
        totalSlots       += tot;
        totalSlotsQueued += tot;
    }

    [[gnu::always_inline]] inline u32 pack_dma(u64 dirtyZRankBB, u32 strideBytes = 64u) noexcept {
        clear();
        pack_u64(dirtyZRankBB, 0u, strideBytes);
        return totalSlots * strideBytes;
    }

    template <detail::BitSource Src>
    inline void pack_mask(const Src& mask, u32 slotBytes = 64u) noexcept {
        clear();
        const u32 n = mask.word_count();
        for (u32 b = 0u; b < n; ++b) {
            const u64 w = mask.word(b);
            if (w != 0ULL) pack_u64(w, b << 6, slotBytes);
        }
    }
};

// Generic geometrically-growing branchless command/event batch (zero +1 O(N^2) realloc!)
template <typename T, u32 InitialCap = 256u>
struct alignas(64) DynamicBatch {
    alignas(64) MultiArray<T[], InitialCap> commands;
    u32 count = 0u;

    DynamicBatch() noexcept { commands.ensure_zeroed(InitialCap); }

    [[gnu::always_inline]] inline void ensure_slot() noexcept {
        if (count >= commands.capacity()) [[unlikely]] {
            const u32 nextCap = stockcut::max<u32>(commands.capacity() * 2u, count + 1u);
            commands.ensure_zeroed(nextCap);
        }
    }

    [[gnu::always_inline]] inline void push_if(const T& item, bool valid) noexcept {
        ensure_slot();
        commands[count] = item;
        count += static_cast<u32>(valid);
    }

    inline void clear_batch() noexcept {
        count = 0u;
    }
};

// Reusable Small-Buffer Vector (zero heap alloc <= InlineN, unlimited geometric heap growth above InlineN)
template <typename T, usize InlineN = 8u>
struct List {
    static_assert(std::is_trivially_copyable_v<T>, "List<T> requires trivially copyable T");
    MultiArray<T, InlineN> inlineBuf{};
    AlignedPtr<T[]>        heapBuf{};
    u32                    len = 0u;
    u32                    cap = static_cast<u32>(InlineN);

    [[nodiscard]] [[gnu::always_inline]] inline T* data() noexcept {
        return heapBuf ? heapBuf.get() : inlineBuf.data();
    }
    [[nodiscard]] [[gnu::always_inline]] inline const T* data() const noexcept {
        return heapBuf ? heapBuf.get() : inlineBuf.data();
    }
    [[nodiscard]] [[gnu::always_inline]] inline u32 size() const noexcept { return len; }
    [[nodiscard]] [[gnu::always_inline]] inline bool empty() const noexcept { return len == 0u; }
    inline void clear() noexcept { len = 0u; }
    inline void resize(u32 n, const T& val = T{}) noexcept {
        if (!ensure(n)) return;
        T* p = data();
        for (u32 i = len; i < n; ++i) p[i] = val;
        len = n;
    }
    [[nodiscard]] inline bool ensure(u32 need) noexcept {
        if (need <= cap) return true;
        u32 nextCap = cap * 2u;
        while (nextCap < need) nextCap *= 2u;
        AlignedPtr<T[]> next = make_unique_aligned_uninit<T[]>(nextCap);
        if (!next) return false;
        if (len > 0u) std::memcpy(next.get(), data(), static_cast<usize>(len) * sizeof(T));
        heapBuf = std::move(next);
        cap = nextCap;
        return true;
    }
    [[nodiscard]] inline bool push(const T& v) noexcept {
        if (!ensure(len + 1u)) return false;
        data()[len++] = v;
        return true;
    }
    [[nodiscard]] [[gnu::always_inline]] inline T& operator[](u32 i) noexcept { return data()[i]; }
    [[nodiscard]] [[gnu::always_inline]] inline const T& operator[](u32 i) const noexcept { return data()[i]; }
};

// Generic Lazy Sparse Slot Pool (0 B heap until at least 1 slot populates; pool[0] is sentinel)
template <typename T>
struct Sparse {
    MultiArray<u16[], 0> slotIdx{};
    MultiArray<T[], 0>   pool{};
    u16                  count = 0u;

    inline void sync_slots(u32 newCap) noexcept {
        slotIdx.ensure_zeroed(newCap);
    }
    inline void clear() noexcept {
        slotIdx.clear();
        count = (count > 0u) ? 1u : 0u;
    }
    inline void erase(u32 slot) noexcept {
        if (slot < slotIdx.capacity()) slotIdx[slot] = 0u;
    }
    [[nodiscard]] [[gnu::always_inline]] inline bool has(u32 slot) const noexcept {
        return (slot < slotIdx.capacity()) && (slotIdx[slot] != 0u);
    }
    [[nodiscard]] inline const T& get(u32 slot, const T& defVal) const noexcept {
        if (slot < slotIdx.capacity()) {
            const u16 id = slotIdx[slot];
            if (id != 0u && id < count) return pool[id];
        }
        return defVal;
    }
    [[nodiscard]] [[gnu::always_inline]] inline T* find(u32 slot) noexcept {
        if (slot < slotIdx.capacity()) {
            const u16 id = slotIdx[slot];
            if (id != 0u && id < count) return &pool[id];
        }
        return nullptr;
    }
    [[nodiscard]] [[gnu::always_inline]] inline const T* find(u32 slot) const noexcept {
        if (slot < slotIdx.capacity()) {
            const u16 id = slotIdx[slot];
            if (id != 0u && id < count) return &pool[id];
        }
        return nullptr;
    }
    [[nodiscard]] inline T& ensure_slot(u32 slot, const T& initVal, u32 initCap = 8u) noexcept {
        if (slot >= slotIdx.capacity()) sync_slots(slot + 1u);
        if (count == 0u) [[unlikely]] {
            pool.ensure_capacity(initCap, initVal);
            count = 1u;
        }
        u16 id = slotIdx[slot];
        if (id == 0u) {
            id = count++;
            if (count > pool.cap_) [[unlikely]] {
                pool.ensure_capacity(count, initVal);
            }
            slotIdx[slot] = id;
            pool[id] = initVal;
        }
        return pool[id];
    }
};

namespace spatial {
    template <usize MaxRanges = 32u>
    using RangePacker = ::stockcut::RangePacker<MaxRanges>;
} // namespace spatial

} // namespace stockcut

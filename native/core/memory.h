// ============================================================================
// CoreEngine - Memory Subsystem & Continuous Allocator (Stockfish memory.h)
// ----------------------------------------------------------------------------
// [STOCKFISH DATA-STRUCTURE-CENTRIC & MEMORY CONTAINERS]:
// - Quản lý bộ nhớ căn lề Cache Line (64 bytes) và Large Pages (2MB/4KB).
// - MultiArray<T, Sizes...>: Mảng phẳng N chiều tại compile-time, 100% liên tục.
//   TUYỆT ĐỐI KHÔNG GÁN {} để tránh ép CPU zero-init vô nghĩa trên stack.
// - SentinelArray<T, Size>: Mảng tĩnh có Kẻ Gác Cổng Hai Đầu (Two-Sided Gatekeeper).
// - ValueList<T, MaxSize>: Danh sách tĩnh với +16 SIMD Tail Padding và push_back_if.
// - LinearStream<T, MaxCount>: Dãy con trỏ liên tục không rẽ nhánh (Continuous Pointer-Bump).
// - Span<T>: View bộ nhớ phẳng 16-byte không cấp phát động.
// ============================================================================
#pragma once
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

#if defined(_WIN32)
    #if !defined(NOMINMAX)
        #define NOMINMAX
    #endif
    #include <windows.h>
#endif

namespace stockcut {

using u64   = unsigned long long;
using u32   = unsigned int;
using u16   = unsigned short;
using u8    = unsigned char;
using usize = __SIZE_TYPE__;

void* std_aligned_alloc(usize alignment, usize size);
void  std_aligned_free(void* ptr);
void* aligned_large_pages_alloc(usize size);
void  aligned_large_pages_free(void* mem);

// ----------------------------------------------------------------------------
// Stockfish memory_deleter & memory_deleter_array (memory.h)
// ----------------------------------------------------------------------------
template<typename T, typename FREE_FUNC>
void memory_deleter(T* ptr, FREE_FUNC free_func) {
    if (!ptr) return;
    if constexpr (!std::is_trivially_destructible_v<T>)
        ptr->~T();
    free_func(ptr);
}

template<typename T, typename FREE_FUNC>
void memory_deleter_array(T* ptr, FREE_FUNC free_func) {
    if (!ptr) return;
    const usize array_offset = std::max<usize>(64u, alignof(T));
    char* raw_memory = reinterpret_cast<char*>(ptr) - array_offset;
    if constexpr (!std::is_trivially_destructible_v<T>) {
        const usize size = *reinterpret_cast<usize*>(raw_memory);
        for (usize i = size; i-- > 0;)
            ptr[i].~T();
    }
    free_func(raw_memory);
}

template<typename T, typename ALLOC_FUNC, typename... Args>
inline std::enable_if_t<!std::is_array_v<T>, T*> memory_allocator(ALLOC_FUNC alloc_func, Args&&... args) {
    void* raw_memory = alloc_func(sizeof(T));
    if (raw_memory == nullptr) return nullptr;
    return new (raw_memory) T(std::forward<Args>(args)...);
}

template<typename T, typename ALLOC_FUNC>
inline std::enable_if_t<std::is_array_v<T>, std::remove_extent_t<T>*>
memory_allocator(ALLOC_FUNC alloc_func, usize num) {
    using ElementType = std::remove_extent_t<T>;
    const usize array_offset = std::max<usize>(64u, alignof(ElementType));
    const usize bytes = array_offset + num * sizeof(ElementType);
    char* raw_memory = reinterpret_cast<char*>(alloc_func(bytes));
    if (raw_memory == nullptr) return nullptr;
    new (raw_memory) usize(num);
    for (usize i = 0; i < num; ++i)
        new (raw_memory + array_offset + i * sizeof(ElementType)) ElementType();
    return reinterpret_cast<ElementType*>(raw_memory + array_offset);
}

// Stockfish-grade raw aligned array allocator: skips value-initialization for trivially copyable types
// (eliminates redundant memory.fill when caller immediately copies/fills/memsets the buffer).
template<typename T, typename ALLOC_FUNC>
inline std::enable_if_t<std::is_array_v<T>, std::remove_extent_t<T>*>
memory_allocator_uninit(ALLOC_FUNC alloc_func, usize num) {
    using ElementType = std::remove_extent_t<T>;
    const usize array_offset = std::max<usize>(64u, alignof(ElementType));
    const usize bytes = array_offset + num * sizeof(ElementType);
    char* raw_memory = reinterpret_cast<char*>(alloc_func(bytes));
    if (raw_memory == nullptr) return nullptr;
    new (raw_memory) usize(num);
    if constexpr (!std::is_trivially_copyable_v<ElementType>) {
        for (usize i = 0; i < num; ++i)
            new (raw_memory + array_offset + i * sizeof(ElementType)) ElementType;
    }
    return reinterpret_cast<ElementType*>(raw_memory + array_offset);
}

// ----------------------------------------------------------------------------
// Stockfish LargePagePtr & make_unique_large_page (memory.h)
// ----------------------------------------------------------------------------
template<typename T>
struct LargePageDeleter {
    void operator()(T* ptr) const { memory_deleter<T>(ptr, aligned_large_pages_free); }
};

template<typename T>
struct LargePageArrayDeleter {
    void operator()(T* ptr) const { memory_deleter_array<T>(ptr, aligned_large_pages_free); }
};

template<typename T>
using LargePagePtr =
    std::conditional_t<std::is_array_v<T>,
                       std::unique_ptr<T, LargePageArrayDeleter<std::remove_extent_t<T>>>,
                       std::unique_ptr<T, LargePageDeleter<T>>>;

template<typename T, typename... Args>
std::enable_if_t<!std::is_array_v<T>, LargePagePtr<T>> make_unique_large_page(Args&&... args) {
    T* obj = memory_allocator<T>(aligned_large_pages_alloc, std::forward<Args>(args)...);
    return LargePagePtr<T>(obj);
}

template<typename T>
std::enable_if_t<std::is_array_v<T>, LargePagePtr<T>> make_unique_large_page(usize num) {
    using ElementType = std::remove_extent_t<T>;
    ElementType* memory = memory_allocator<T>(aligned_large_pages_alloc, num);
    return LargePagePtr<T>(memory);
}

// ----------------------------------------------------------------------------
// Stockfish AlignedPtr & make_unique_aligned (memory.h)
// ----------------------------------------------------------------------------
template<typename T>
struct AlignedDeleter {
    void operator()(T* ptr) const { memory_deleter<T>(ptr, std_aligned_free); }
};

template<typename T>
struct AlignedArrayDeleter {
    void operator()(T* ptr) const { memory_deleter_array<T>(ptr, std_aligned_free); }
};

template<typename T>
using AlignedPtr =
    std::conditional_t<std::is_array_v<T>,
                       std::unique_ptr<T, AlignedArrayDeleter<std::remove_extent_t<T>>>,
                       std::unique_ptr<T, AlignedDeleter<T>>>;

template<typename T, typename... Args>
std::enable_if_t<!std::is_array_v<T>, AlignedPtr<T>> make_unique_aligned(Args&&... args) {
    const auto func = [](usize size) { return std_aligned_alloc(alignof(T) > 64 ? alignof(T) : 64, size); };
    T* obj = memory_allocator<T>(func, std::forward<Args>(args)...);
    return AlignedPtr<T>(obj);
}

template<typename T>
std::enable_if_t<std::is_array_v<T>, AlignedPtr<T>> make_unique_aligned(usize num) {
    using ElementType = std::remove_extent_t<T>;
    const auto func = [](usize size) { return std_aligned_alloc(alignof(ElementType) > 64 ? alignof(ElementType) : 64, size); };
    ElementType* memory = memory_allocator<T>(func, num);
    return AlignedPtr<T>(memory);
}

template<typename T>
std::enable_if_t<std::is_array_v<T>, AlignedPtr<T>> make_unique_aligned_uninit(usize num) {
    using ElementType = std::remove_extent_t<T>;
    const auto func = [](usize size) { return std_aligned_alloc(alignof(ElementType) > 64 ? alignof(ElementType) : 64, size); };
    ElementType* memory = memory_allocator_uninit<T>(func, num);
    return AlignedPtr<T>(memory);
}

// ============================================================================
// 1. Sentinel<T, Size, HeadPad, TailPad>: Lớp Cha Gốc Của Mọi Collector
// ----------------------------------------------------------------------------
// - HeadPad = 0, TailPad = 0: Mảng phẳng chuẩn (MultiArray), 0 byte overhead.
// - HeadPad = 0, TailPad = 1: Mảng có Lính Canh Đuôi / Hố Đen (TailSentinel / Sink).
// - HeadPad = 1, TailPad = 1: Mảng Kẻ Gác Cổng Hai Đầu (Two-Sided Moment Gatekeeper).
// - HeadPad = 0, TailPad = 16: Đệm Đuôi SIMD & Push Không Rẽ Nhánh (ValueList / LinearStream).
// ============================================================================
template<typename T, usize Size, usize HeadPad = 0, usize TailPad = 0>
struct Sentinel {
    static constexpr usize CAPACITY    = Size;
    static constexpr usize HEAD_PAD    = HeadPad;
    static constexpr usize TAIL_PAD    = TailPad;
    static constexpr usize RAW_SIZE    = HeadPad + Size + TailPad;
    static constexpr usize BYTE_SIZE   = Size * sizeof(T);
    static constexpr usize BLOCK_COUNT = (Size + 63) / 64;

    T storage[RAW_SIZE]; // KHÔNG CÓ {} để bảo toàn nguyên tắc Zero-Init của Stockfish

    [[gnu::always_inline]] constexpr T& operator[](usize index) noexcept {
        return storage[HeadPad + index];
    }
    [[gnu::always_inline]] constexpr const T& operator[](usize index) const noexcept {
        return storage[HeadPad + index];
    }
    [[gnu::always_inline]] constexpr void fill(const T& val) noexcept {
        for (T* p = storage + HeadPad, *const e = storage + HeadPad + Size; p < e; ++p) {
            *p = val;
        }
    }
    [[gnu::always_inline]] constexpr void clear() noexcept {
        if constexpr (std::is_trivially_copyable_v<T>) {
            std::memset(storage, 0, sizeof(storage));
        } else {
            for (T* p = storage + HeadPad, *const e = storage + HeadPad + Size; p < e; ++p) {
                if constexpr (requires { p->clear(); }) p->clear();
                else *p = T{};
            }
        }
    }
    [[gnu::always_inline]] constexpr usize size() const noexcept { return Size; }
    [[gnu::always_inline]] constexpr T* data() noexcept { return storage + HeadPad; }
    [[gnu::always_inline]] constexpr const T* data() const noexcept { return storage + HeadPad; }
    [[gnu::always_inline]] constexpr const T* begin() const noexcept { return storage + HeadPad; }
    [[gnu::always_inline]] constexpr const T* end() const noexcept { return storage + HeadPad + Size; }
    [[gnu::always_inline]] constexpr T* begin() noexcept { return storage + HeadPad; }
    [[gnu::always_inline]] constexpr T* end() noexcept { return storage + HeadPad + Size; }

    // --- Quản lý Lính Canh Đầu & Đuôi tự chủ ---
    [[gnu::always_inline]] constexpr T& left_sentinel() noexcept {
        static_assert(HeadPad >= 1, "left_sentinel requires HeadPad >= 1");
        return storage[0];
    }
    [[gnu::always_inline]] constexpr const T& left_sentinel() const noexcept {
        static_assert(HeadPad >= 1, "left_sentinel requires HeadPad >= 1");
        return storage[0];
    }
    [[gnu::always_inline]] constexpr T& right_sentinel(usize count = Size) noexcept {
        static_assert(TailPad >= 1, "right_sentinel requires TailPad >= 1");
        return storage[HeadPad + count];
    }
    [[gnu::always_inline]] constexpr const T& right_sentinel(usize count = Size) const noexcept {
        static_assert(TailPad >= 1, "right_sentinel requires TailPad >= 1");
        return storage[HeadPad + count];
    }
    [[gnu::always_inline]] constexpr T* sentinel_begin() noexcept { return storage; }
    [[gnu::always_inline]] constexpr const T* sentinel_begin() const noexcept { return storage; }
    [[gnu::always_inline]] constexpr T& sentinel_at(usize rawIdx) noexcept { return storage[rawIdx]; }
    [[gnu::always_inline]] constexpr const T& sentinel_at(usize rawIdx) const noexcept { return storage[rawIdx]; }

    [[gnu::always_inline]] constexpr void seal_bounds(
        usize activeCount, const T& headVal, const T& tailVal
    ) noexcept {
        static_assert(HeadPad >= 1 && TailPad >= 1, "seal_bounds requires HeadPad >= 1 and TailPad >= 1");
        storage[0] = headVal;
        storage[HeadPad + activeCount] = tailVal;
    }

    [[gnu::always_inline]] constexpr void seal_tail(usize activeCount, const T& tailVal) noexcept {
        static_assert(TailPad >= 1, "seal_tail requires TailPad >= 1");
        storage[HeadPad + activeCount] = tailVal;
    }

    [[gnu::always_inline]] constexpr void write_or_sink(bool cond, usize index, const T& val) noexcept {
        static_assert(TailPad >= 1, "write_or_sink requires TailPad >= 1");
        storage[cond ? (HeadPad + index) : (HeadPad + Size)] = val;
    }

    // --- Truy vấn Khoảng Khắc tự chủ (Self-Managed Moment Horizon & Two-Sided Walk) ---
    template<typename CursorT, typename TimeT, typename TimeProj>
    [[gnu::always_inline]] static constexpr const T* step_raw_moment(
        const T* rawBase, CursorT& cursorRawIdx, TimeT t, TimeProj&& proj, bool* outChanged = nullptr
    ) noexcept {
        const T* kf = rawBase + cursorRawIdx;
        const auto t0 = proj(*kf);
        const auto t1 = proj(*(kf + 1));
        if (__builtin_expect(static_cast<u64>(t - t0) < static_cast<u64>(t1 - t0), 1)) {
            if (outChanged) *outChanged = false;
            return kf;
        }
        while (t < proj(*kf))        --kf;
        while (t >= proj(*(kf + 1))) ++kf;
        cursorRawIdx = static_cast<CursorT>(kf - rawBase);
        if (outChanged) *outChanged = true;
        return kf;
    }

    template<typename TimeT, typename TimeProj>
    [[nodiscard]] [[gnu::always_inline]] constexpr u32 walk_cursor(
        u32 hintIdx, TimeT t, TimeProj proj
    ) const noexcept {
        u32 cur = hintIdx;
        step_raw_moment(storage, cur, t, proj);
        return cur;
    }

    template <typename Mask, typename Op>
    [[gnu::always_inline]] inline void for_each_active(const Mask& mask, Op&& op) const noexcept {
        mask.for_each_active([this, &op](u32 idx) {
            if constexpr (Size < Mask::BITS) {
                if (idx < Size) op(storage[HeadPad + idx], idx);
            } else {
                op(storage[HeadPad + idx], idx);
            }
        });
    }

    template <typename Mask, typename Op>
    [[gnu::always_inline]] inline void for_each_active_mut(const Mask& mask, Op&& op) noexcept {
        mask.for_each_active([this, &op](u32 idx) {
            if constexpr (Size < Mask::BITS) {
                if (idx < Size) op(storage[HeadPad + idx], idx);
            } else {
                op(storage[HeadPad + idx], idx);
            }
        });
    }
};

// ============================================================================
// 2. MultiArray<T, Sizes...>: Kế thừa trực tiếp từ Sentinel (0 Byte Overhead)
// ============================================================================
template<typename T, usize Size, usize... Sizes>
struct MultiArray : public Sentinel<MultiArray<T, Sizes...>, Size, 0, 0> {
    using ChildType = MultiArray<T, Sizes...>;

    constexpr MultiArray() noexcept = default;
    constexpr MultiArray(const ChildType (&arr)[Size]) noexcept {
        for (usize i = 0; i < Size; ++i) {
            this->storage[i] = arr[i];
        }
    }

    constexpr void fill(const T& val) noexcept {
        for (usize i = 0; i < Size; ++i) {
            this->storage[i].fill(val);
        }
    }
};

template<typename T, usize Size>
struct MultiArray<T, Size> : public Sentinel<T, Size, 0, 0> {
    constexpr MultiArray() noexcept = default;
    constexpr MultiArray(const T (&arr)[Size]) noexcept {
        for (usize i = 0; i < Size; ++i) {
            this->storage[i] = arr[i];
        }
    }

    constexpr operator T*() noexcept { return this->storage; }
    constexpr operator const T*() const noexcept { return this->storage; }
};

// ============================================================================
// 2b. MultiArray<T[], InitialCap>: Mảng Động Tự Co Giãn Đồng Bộ Bội Số 64
//     Chuẩn Stockfish std::is_array (đồng bộ 1-1 với Mask<u64[], Blocks> & AlignedPtr<T[]>)
//     - operator[] đọc trực tiếp ptr_[i] (1 chu kỳ, 0 nhánh)
//     - ensure_capacity() noinline mở rộng căn lề 64B theo bội số 64, giữ 100% dữ liệu cũ
// ============================================================================
template<typename T, usize InitialCap>
struct MultiArray<T[], InitialCap> {
    static_assert(!std::is_array_v<T>, "MultiArray<T[], InitialCap> requires non-array element type");

    AlignedPtr<T[]> storage_;
    u32             cap_ = 0u;

    MultiArray() noexcept = default;

    MultiArray(const MultiArray& o) noexcept {
        if (o.cap_ > 0u && o.storage_) {
            storage_ = make_unique_aligned_uninit<T[]>(o.cap_);
            cap_ = o.cap_;
            if constexpr (std::is_trivially_copyable_v<T>) {
                std::memcpy(storage_.get(), o.storage_.get(), static_cast<usize>(cap_) * sizeof(T));
            } else {
                for (u32 i = 0u; i < cap_; ++i) storage_[i] = o.storage_[i];
            }
        }
    }

    MultiArray& operator=(const MultiArray& o) noexcept {
        if (this == &o) return *this;
        if (o.cap_ == 0u || !o.storage_) {
            storage_.reset();
            cap_ = 0u;
            return *this;
        }
        if (cap_ < o.cap_) {
            storage_ = make_unique_aligned_uninit<T[]>(o.cap_);
            cap_ = o.cap_;
        }
        if constexpr (std::is_trivially_copyable_v<T>) {
            std::memcpy(storage_.get(), o.storage_.get(), static_cast<usize>(o.cap_) * sizeof(T));
        } else {
            for (u32 i = 0u; i < o.cap_; ++i) storage_[i] = o.storage_[i];
        }
        return *this;
    }

    MultiArray(MultiArray&&) noexcept = default;
    MultiArray& operator=(MultiArray&&) noexcept = default;

    [[nodiscard]] [[gnu::always_inline]] inline T& operator[](usize i) noexcept { return storage_[i]; }
    [[nodiscard]] [[gnu::always_inline]] inline const T& operator[](usize i) const noexcept { return storage_[i]; }
    [[nodiscard]] [[gnu::always_inline]] inline T* data() noexcept { return storage_.get(); }
    [[nodiscard]] [[gnu::always_inline]] inline const T* data() const noexcept { return storage_.get(); }
    [[nodiscard]] [[gnu::always_inline]] inline T* begin() noexcept { return storage_.get(); }
    [[nodiscard]] [[gnu::always_inline]] inline const T* begin() const noexcept { return storage_.get(); }
    [[nodiscard]] [[gnu::always_inline]] inline T* end() noexcept { return storage_.get() + cap_; }
    [[nodiscard]] [[gnu::always_inline]] inline const T* end() const noexcept { return storage_.get() + cap_; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u32 capacity() const noexcept { return cap_; }
    [[nodiscard]] [[gnu::always_inline]] constexpr usize size() const noexcept { return cap_; }
    [[nodiscard]] [[gnu::always_inline]] inline bool empty() const noexcept { return cap_ == 0u; }

    [[gnu::noinline]] void ensure_capacity(u32 needed, const T& fillVal = T{}) noexcept {
        if (needed <= cap_ && storage_) return;
        const u32 minStart = (InitialCap > 0u) ? static_cast<u32>(InitialCap) : 64u;
        u32 newCap = (cap_ > 0u) ? cap_ : minStart;
        while (newCap < needed) newCap <<= 1u;
        newCap = (newCap + 63u) & ~63u;
        AlignedPtr<T[]> next = make_unique_aligned_uninit<T[]>(newCap);
        if (storage_ && cap_ > 0u) {
            if constexpr (std::is_trivially_copyable_v<T>) {
                std::memcpy(next.get(), storage_.get(), static_cast<usize>(cap_) * sizeof(T));
            } else {
                for (u32 i = 0u; i < cap_; ++i) next[i] = std::move(storage_[i]);
            }
        }
        if constexpr (std::is_trivially_copyable_v<T>) {
            for (u32 i = cap_; i < newCap; ++i) next[i] = fillVal;
        } else {
            for (u32 i = cap_; i < newCap; ++i) next[i] = fillVal;
        }
        storage_ = std::move(next);
        cap_ = newCap;
    }

    [[gnu::noinline]] void ensure_zeroed(u32 needed) noexcept {
        if constexpr (!std::is_trivially_copyable_v<T>) {
            ensure_capacity(needed);
            return;
        }
        if (needed <= cap_ && storage_) return;
        const u32 minStart = (InitialCap > 0u) ? static_cast<u32>(InitialCap) : 64u;
        u32 newCap = (cap_ > 0u) ? cap_ : minStart;
        while (newCap < needed) newCap <<= 1u;
        newCap = (newCap + 63u) & ~63u;
        AlignedPtr<T[]> next = make_unique_aligned_uninit<T[]>(newCap);
        if (storage_ && cap_ > 0u) {
            std::memcpy(next.get(), storage_.get(), static_cast<usize>(cap_) * sizeof(T));
        }
        std::memset(next.get() + cap_, 0, static_cast<usize>(newCap - cap_) * sizeof(T));
        storage_ = std::move(next);
        cap_ = newCap;
    }

    [[gnu::always_inline]] inline T& at_grow(u32 idx, const T& fillVal = T{}) noexcept {
        if (idx >= cap_) [[unlikely]] ensure_capacity(idx + 1u, fillVal);
        return storage_[idx];
    }

    inline void fill(const T& val) noexcept {
        if (!storage_ || cap_ == 0u) return;
        for (u32 i = 0u; i < cap_; ++i) storage_[i] = val;
    }

    inline void clear() noexcept {
        if (!storage_ || cap_ == 0u) return;
        if constexpr (std::is_trivially_copyable_v<T>) {
            std::memset(storage_.get(), 0, static_cast<usize>(cap_) * sizeof(T));
        } else {
            for (u32 i = 0u; i < cap_; ++i) {
                if constexpr (requires { storage_[i].clear(); }) storage_[i].clear();
                else storage_[i] = T{};
            }
        }
    }
};

// ============================================================================
// 3. ValueList<T, MaxSize>: Kế thừa trực tiếp từ Sentinel<T, MaxSize, 0, 16>
// ============================================================================
template<typename T, usize MaxSize>
class alignas(alignof(T) > 16 ? alignof(T) : 16) ValueList : public Sentinel<T, MaxSize, 0, 16> {
    using Base = Sentinel<T, MaxSize, 0, 16>;
    usize size_ = 0;
public:
    constexpr ValueList() noexcept = default;
    constexpr usize size() const noexcept { return size_; }
    constexpr bool  empty() const noexcept { return size_ == 0; }
    constexpr usize capacity() const noexcept { return MaxSize; }
    constexpr void  clear() noexcept { size_ = 0; }

    template <bool Cond>
    constexpr void push_back_if(const T& value) noexcept {
        if constexpr (Cond) {
            push_back(value);
        }
    }
    template <bool Cond>
    constexpr bool push_next_if(const T& value) noexcept {
        if constexpr (Cond) {
            return push_next(value);
        } else {
            return false;
        }
    }
    constexpr void push_back_if(const T& value, bool cond) noexcept {
        this->storage[size_] = value;
        size_ += (cond && (size_ < MaxSize));
    }
    constexpr void push_back_if(bool cond, const T& value) noexcept {
        this->storage[size_] = value;
        size_ += (cond && (size_ < MaxSize));
    }
    constexpr bool push_next_if(bool cond, const T& value) noexcept {
        const bool canPush = cond && (size_ < MaxSize);
        this->storage[size_] = value;
        size_ += canPush;
        return canPush;
    }
    constexpr void push_back(const T& value) noexcept {
        const bool canPush = (size_ < MaxSize);
        this->storage[size_] = value;
        size_ += canPush;
    }
    constexpr bool push_next(const T& value) noexcept {
        const bool canPush = (size_ < MaxSize);
        this->storage[size_] = value;
        size_ += canPush;
        return canPush;
    }
    constexpr T* make_space(usize count) noexcept {
        T* res = this->storage + size_;
        size_ += count;
        return res;
    }
    constexpr const T* begin() const noexcept { return this->storage; }
    constexpr const T* end() const noexcept { return this->storage + size_; }
    constexpr T*       begin() noexcept { return this->storage; }
    constexpr T*       end() noexcept { return this->storage + size_; }
};

// ============================================================================
// 3b. ValueList<T[], MaxSize>: Lazy Dynamic ValueList / Unbounded Stack (0B until first push!)
//     - MaxSize > 0: Bounded lazy list (compile-time cap via if constexpr)
//     - MaxSize == 0: Unbounded growable list/stack (Stack<T> = ValueList<T[], 0>)
//     Matches ValueList<T, MaxSize> API identically; copy ctor copies [0..size_) only.
// ============================================================================
template<typename T, usize MaxSize>
class ValueList<T[], MaxSize> {
    AlignedPtr<T[]> data_;
    u32             cap_  = 0u;
    u32             size_ = 0u;

    [[gnu::noinline]] bool grow(u32 needed) noexcept {
        if constexpr (MaxSize > 0u) {
            if (needed > static_cast<u32>(MaxSize)) return false;
        }
        u32 newCap = (cap_ > 0u) ? (cap_ << 1u) : 16u;
        while (newCap < needed) newCap <<= 1u;
        if constexpr (MaxSize > 0u) {
            if (newCap > static_cast<u32>(MaxSize)) newCap = static_cast<u32>(MaxSize);
        }
        AlignedPtr<T[]> next = make_unique_aligned_uninit<T[]>(newCap);
        if (!next) return false;
        if (data_ && size_ > 0u) {
            if constexpr (std::is_trivially_copyable_v<T>) {
                std::memcpy(next.get(), data_.get(), static_cast<usize>(size_) * sizeof(T));
            } else {
                for (u32 i = 0u; i < size_; ++i) next[i] = std::move(data_[i]);
            }
        }
        data_ = std::move(next);
        cap_ = newCap;
        return true;
    }

public:
    ValueList() noexcept = default;
    ValueList(const ValueList& o) noexcept {
        if (o.size_ > 0u && o.data_ && grow(o.size_)) {
            size_ = o.size_;
            if constexpr (std::is_trivially_copyable_v<T>) {
                std::memcpy(data_.get(), o.data_.get(), static_cast<usize>(size_) * sizeof(T));
            } else {
                for (u32 i = 0u; i < size_; ++i) data_[i] = o.data_[i];
            }
        }
    }
    ValueList& operator=(const ValueList& o) noexcept {
        if (this == &o) return *this;
        size_ = 0u;
        if (o.size_ > 0u && o.data_) {
            if (cap_ >= o.size_ || grow(o.size_)) {
                size_ = o.size_;
                if constexpr (std::is_trivially_copyable_v<T>) {
                    std::memcpy(data_.get(), o.data_.get(), static_cast<usize>(size_) * sizeof(T));
                } else {
                    for (u32 i = 0u; i < size_; ++i) data_[i] = o.data_[i];
                }
            }
        }
        return *this;
    }
    ValueList(ValueList&&) noexcept = default;
    ValueList& operator=(ValueList&&) noexcept = default;

    [[nodiscard]] [[gnu::always_inline]] inline u32   size() const noexcept { return size_; }
    [[nodiscard]] [[gnu::always_inline]] inline bool  empty() const noexcept { return size_ == 0u; }
    [[nodiscard]] constexpr usize capacity() const noexcept { return MaxSize; }
    [[nodiscard]] [[gnu::always_inline]] inline u32   allocated_capacity() const noexcept { return cap_; }
    [[gnu::always_inline]] inline void clear() noexcept { size_ = 0u; }
    inline void reserve(u32 needed) noexcept {
        if (needed > cap_) [[unlikely]] (void)grow(needed);
    }

    [[gnu::always_inline]] inline void push_back(const T& value) noexcept {
        if constexpr (MaxSize > 0u) {
            if (size_ >= static_cast<u32>(MaxSize)) return;
        }
        if (size_ >= cap_) [[unlikely]] {
            if (!grow(size_ + 1u)) return;
        }
        data_[size_++] = value;
    }
    [[gnu::always_inline]] inline bool push_next(const T& value) noexcept {
        if constexpr (MaxSize > 0u) {
            if (size_ >= static_cast<u32>(MaxSize)) return false;
        }
        if (size_ >= cap_) [[unlikely]] {
            if (!grow(size_ + 1u)) return false;
        }
        data_[size_++] = value;
        return true;
    }
    [[gnu::always_inline]] inline void push(const T& value) noexcept { push_back(value); }
    [[gnu::always_inline]] inline T pop() noexcept {
        assert(size_ > 0u);
        return data_[--size_];
    }
    [[nodiscard]] [[gnu::always_inline]] inline T& top() noexcept {
        assert(size_ > 0u);
        return data_[size_ - 1u];
    }
    [[nodiscard]] [[gnu::always_inline]] inline const T& top() const noexcept {
        assert(size_ > 0u);
        return data_[size_ - 1u];
    }
    [[nodiscard]] [[gnu::always_inline]] inline T& back() noexcept { return top(); }
    [[nodiscard]] [[gnu::always_inline]] inline const T& back() const noexcept { return top(); }

    [[gnu::always_inline]] inline T& operator[](usize i) noexcept { return data_[i]; }
    [[gnu::always_inline]] inline const T& operator[](usize i) const noexcept { return data_[i]; }
    [[gnu::always_inline]] inline T* data() noexcept { return data_.get(); }
    [[gnu::always_inline]] inline const T* data() const noexcept { return data_.get(); }
    [[gnu::always_inline]] inline const T* begin() const noexcept { return data_.get(); }
    [[gnu::always_inline]] inline const T* end() const noexcept { return data_.get() + size_; }
    [[gnu::always_inline]] inline T*       begin() noexcept { return data_.get(); }
    [[gnu::always_inline]] inline T*       end() noexcept { return data_.get() + size_; }
};

// Unbounded 64B-aligned Stack<T> alias (0B until first push, 0 fixed depth limit!)
template<typename T>
using Stack = ValueList<T[], 0>;

// ============================================================================
// 3c. ResourcePool<T>: Generic Bitset-Tracked Transient Hardware Resource Pool
//     - Zero extra `inUse` byte polluting T (1-bit per slot in inUseBits_[])
//     - O(words) free-slot scan via CTZ on (~word), unlimited dynamic scaling
//     - Concrete pools (e.g. SurfacePool = ResourcePool<PassRenderTarget>) are 1-line `using`!
// ============================================================================
template<typename T>
class ResourcePool {
    ValueList<T[], 0>   items_{};
    MultiArray<u64[], 0> inUseBits_{};

public:
    ResourcePool() noexcept = default;

    [[nodiscard]] inline u32 size() const noexcept { return items_.size(); }
    [[nodiscard]] inline bool empty() const noexcept { return items_.empty(); }
    [[nodiscard]] [[gnu::always_inline]] inline T& operator[](u32 idx) noexcept {
        assert(idx < items_.size());
        return items_[idx];
    }
    [[nodiscard]] [[gnu::always_inline]] inline const T& operator[](u32 idx) const noexcept {
        assert(idx < items_.size());
        return items_[idx];
    }

    // Picks the lowest-cost free entry (scoreFn(const T&) -> u64; 0 = exact match),
    // or appends a fresh zero-initialized T{} when all slots are busy.
    template<typename ScoreFn>
    [[nodiscard]] inline u32 acquire(ScoreFn&& scoreFn) noexcept {
        const u32 n = items_.size();
        const u32 words = (n + 63u) >> 6u;
        u32 bestIdx = 0xFFFFFFFFu;
        u64 bestScore = ~0ULL;
        for (u32 w = 0u; w < words; ++w) {
            const u32 base = w << 6u;
            const u32 rem = n - base;
            const u64 validMask = (rem >= 64u) ? ~0ULL : ((1ULL << rem) - 1ULL);
            u64 freeBits = (~inUseBits_[w]) & validMask;
            while (freeBits != 0ULL) {
                const u32 bit = static_cast<u32>(__builtin_ctzll(freeBits));
                freeBits &= (freeBits - 1ULL);
                const u32 idx = base + bit;
                const u64 sc = scoreFn(items_[idx]);
                if (sc < bestScore) {
                    bestScore = sc;
                    bestIdx = idx;
                    if (sc == 0ULL) goto found_slot;
                }
            }
        }
    found_slot:
        if (bestIdx == 0xFFFFFFFFu) {
            bestIdx = n;
            items_.push_back(T{});
            const u32 needWords = (bestIdx >> 6u) + 1u;
            if (needWords > inUseBits_.capacity()) [[unlikely]] {
                inUseBits_.ensure_zeroed(needWords);
            }
        }
        inUseBits_[bestIdx >> 6u] |= (1ULL << (bestIdx & 63u));
        return bestIdx;
    }

    [[gnu::always_inline]] inline void release(u32 idx) noexcept {
        assert(idx < items_.size());
        inUseBits_[idx >> 6u] &= ~(1ULL << (idx & 63u));
    }

    inline void release_all() noexcept {
        inUseBits_.clear();
    }

    template<typename DestroyFn>
    inline void clear_with(DestroyFn&& destroyFn) noexcept {
        const u32 n = items_.size();
        for (u32 i = 0u; i < n; ++i) {
            destroyFn(items_[i]);
        }
        items_.clear();
        inUseBits_.clear();
    }
};

// ============================================================================
// 4. LinearStream<T, MaxCount>: Kế thừa trực tiếp từ Sentinel<T, MaxCount, 0, 16>
// ============================================================================
template<typename T, usize MaxCount>
class alignas(64) LinearStream : public Sentinel<T, MaxCount, 0, 16> {
    using Base = Sentinel<T, MaxCount, 0, 16>;
    T* cursor_ = this->storage;
public:
    constexpr LinearStream() noexcept = default;

    template <typename U = T>
    inline void terminate_sentinel(u16 sentinelOp = 0xFFu) noexcept {
        if constexpr (requires(U u) { u.opCode; }) {
            cursor_->opCode = static_cast<decltype(cursor_->opCode)>(sentinelOp);
        }
    }

    inline void reset() noexcept {
        cursor_ = this->storage;
        terminate_sentinel();
    }

    [[nodiscard]] inline usize size() const noexcept {
        return static_cast<usize>(cursor_ - this->storage);
    }

    [[nodiscard]] inline bool empty() const noexcept {
        return cursor_ == this->storage;
    }

    [[nodiscard]] constexpr usize capacity() const noexcept {
        return MaxCount;
    }

    [[nodiscard]] inline T* cursor() noexcept {
        return cursor_;
    }

    [[nodiscard]] inline const T* cursor() const noexcept {
        return cursor_;
    }

    template <bool Checked = true>
    inline auto push_next(const T& val) noexcept {
        if constexpr (Checked) {
            const bool canPush = (cursor_ < this->storage + MaxCount);
            *cursor_ = val;
            cursor_ += canPush;
            return canPush;
        } else {
            *cursor_++ = val;
        }
    }

    template <bool Checked = true>
    inline T* next_slot() noexcept {
        T* slot = cursor_;
        if constexpr (Checked) {
            cursor_ += (cursor_ < this->storage + MaxCount);
        } else {
            ++cursor_;
        }
        return slot;
    }

    template <bool Cond>
    inline T* next_slot_if() noexcept {
        if constexpr (Cond) {
            return next_slot();
        } else {
            return cursor_;
        }
    }

    inline T* next_slot_if(bool cond) noexcept {
        T* slot = cursor_;
        cursor_ += (cond && (cursor_ < this->storage + MaxCount));
        return slot;
    }

    template <bool Cond>
    inline bool push_next_if(const T& val) noexcept {
        if constexpr (Cond) {
            return push_next(val);
        } else {
            return false;
        }
    }

    inline bool push_next_if(bool cond, const T& val) noexcept {
        const bool canPush = cond && (cursor_ < this->storage + MaxCount);
        *cursor_ = val;
        cursor_ += canPush;
        return canPush;
    }

    inline void advance(usize count) noexcept {
        cursor_ += count;
    }

    inline void set_size(usize s) noexcept {
        cursor_ = this->storage + (s <= MaxCount ? s : MaxCount);
    }

    inline T* begin() noexcept { return this->storage; }
    inline T* end() noexcept { return cursor_; }
    inline const T* begin() const noexcept { return this->storage; }
    inline const T* end() const noexcept { return cursor_; }
};

// ============================================================================
// 5. Span<T>: View bộ nhớ phẳng 16-byte không cấp phát động
// ============================================================================
template <typename T>
struct Span {
    const T* ptr = nullptr;
    usize len = 0;

    constexpr Span() noexcept = default;
    constexpr Span(const T* p, usize l) noexcept : ptr(p), len(l) {}

    template <usize N>
    constexpr Span(const MultiArray<T, N>& arr) noexcept : ptr(arr.data()), len(N) {}

    [[nodiscard]] constexpr usize size() const noexcept { return len; }
    [[nodiscard]] constexpr bool empty() const noexcept { return len == 0; }
    [[nodiscard]] constexpr const T* data() const noexcept { return ptr; }
    [[nodiscard]] constexpr const T* begin() const noexcept { return ptr; }
    [[nodiscard]] constexpr const T* end() const noexcept { return ptr + len; }

    constexpr const T& operator[](usize idx) const noexcept { return ptr[idx]; }

    // 1. Compile-Time Known Intent: Subspan with compile-time Offset & Count (Zero Runtime Math)
    template <usize Offset, usize Count = usize(-1)>
    [[nodiscard]] constexpr Span<T> subspan() const noexcept {
        if constexpr (Offset == 0 && Count == usize(-1)) {
            return *this;
        } else if constexpr (Count == usize(-1)) {
            return Span<T>(ptr + Offset, len - Offset);
        } else {
            return Span<T>(ptr + Offset, Count);
        }
    }

    // 2. Intent-Specialized Subspan:
    // IsZeroOffset: If caller knows offset == 0, eliminates 'ptr + offset' arithmetic.
    // CheckBounds: If caller already knows bounds are safe (default), eliminates 'offset >= len' branch!
    template <bool IsZeroOffset = false, bool CheckBounds = false>
    [[nodiscard]] constexpr Span<T> subspan(usize offset, usize count = usize(-1)) const noexcept {
        if constexpr (CheckBounds) {
            if constexpr (IsZeroOffset) {
                const usize actualCount = count < len ? count : len;
                return Span<T>(ptr, actualCount);
            } else {
                if (offset >= len) return Span<T>(nullptr, 0);
                const usize available = len - offset;
                const usize actualCount = count < available ? count : available;
                return Span<T>(ptr + offset, actualCount);
            }
        } else {
            if constexpr (IsZeroOffset) {
                const usize actualCount = (count == usize(-1)) ? len : count;
                return Span<T>(ptr, actualCount);
            } else {
                const usize actualCount = (count == usize(-1)) ? (len - offset) : count;
                return Span<T>(ptr + offset, actualCount);
            }
        }
    }

    [[nodiscard]] constexpr const T& front() const noexcept { return ptr[0]; }
    [[nodiscard]] constexpr const T& back() const noexcept { return ptr[len > 0 ? len - 1 : 0]; }
    [[nodiscard]] constexpr bool contains(usize idx) const noexcept { return idx < len; }
};

} // namespace stockcut

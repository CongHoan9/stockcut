// ============================================================================
// CoreEngine - Zobrist 64-bit Hashing Implementation
// ============================================================================
#include "zobrist.h"
#include "calc.h"
#include "ds.h"

namespace stockcut {
    template <usize ItemCapacity = 1024, usize SpinAngles = 3600>
    class ZobristTables
    {
    public:
        alignas(64) MultiArray<Key, ItemCapacity> itemsTable;
        alignas(64) MultiArray<Key, 4> tiersTable;
        alignas(64) MultiArray<Key, SpinAngles> spinTable;
        alignas(64) MultiArray<Key, ItemCapacity> fxTable;
        alignas(64) MultiArray<Key, 256> colorTable;

        ZobristTables() noexcept { init(HASH_GOLDEN_64); }

        void init(u64 seed = HASH_GOLDEN_64)
        {
            u64 smState = seed;
            for (Key* k = itemsTable.begin(); k < itemsTable.end(); ++k) *k = splitmix64(smState);
            for (Key* k = tiersTable.begin(); k < tiersTable.end(); ++k) *k = splitmix64(smState);
            for (Key* k = spinTable.begin(); k < spinTable.end(); ++k)   *k = splitmix64(smState);
            for (Key* k = fxTable.begin(); k < fxTable.end(); ++k)       *k = splitmix64(smState);
            for (Key* k = colorTable.begin(); k < colorTable.end(); ++k) *k = splitmix64(smState);
        }

        template <usize UNROLL = 4>
        inline Key computeFrameHash(
            u32 W, u32 H, u32 styleEpoch, u32 fontsVer,
            u32 styleVer, u32 mediaVer, u32 bgHash,
            const Key *__restrict itemKeys,
            usize count) const noexcept
        {
            Key h = HASH_GOLDEN_64;
            h ^= static_cast<Key>(W) * ZOBRIST_MUL_A;
            h ^= static_cast<Key>(H) * ZOBRIST_MUL_B;
            h = hzobrist_mix_env_fields(h, styleEpoch, fontsVer, styleVer, mediaVer, bgHash);
            h ^= static_cast<Key>(count) * SPLITMIX_MUL2;
            usize i = 0;
            for (; i + UNROLL <= count; i += UNROLL)
            {
                #pragma unroll
                for (usize u = 0; u < UNROLL; ++u) {
                    const usize idx = i + u;
                    h ^= itemKeys[idx] ^ (static_cast<Key>(idx + 1) * ZOBRIST_MUL_A);
                }
            }
            for (; i < count; ++i) {
                h ^= itemKeys[i] ^ (static_cast<Key>(i + 1) * ZOBRIST_MUL_A);
            }
            return h == 0ULL ? 1ULL : h;
        }
    };

namespace {
struct alignas(64) ZobristShell {
    alignas(64) ZobristTables<1024, 3600> tables{};
    alignas(64) MultiArray<Key, ZOBRIST_ITEM_KEY_CAPACITY> itemKeys{};
};

inline ZobristShell& zobrist_shell() noexcept {
    static ZobristShell shell{};
    return shell;
}
} // namespace

void zobrist_init(u64 seed) { zobrist_shell().tables.init(seed); }
Key* zobrist_get_item_keys_buf() { return zobrist_shell().itemKeys.data(); }
u32 zobrist_get_item_keys_capacity() { return ZOBRIST_ITEM_KEY_CAPACITY; }

Key zobrist_compute(u32 W, u32 H, u32 styleEpoch, u32 fontsVer, u32 styleVer, u32 mediaVer, u32 bgHash, u32 count) {
    count = min(count, ZOBRIST_ITEM_KEY_CAPACITY);
    ZobristShell& sh = zobrist_shell();
    return sh.tables.computeFrameHash(W, H, styleEpoch, fontsVer, styleVer, mediaVer, bgHash, sh.itemKeys.data(), count);
}
Key zobrist_item_key(u32 idx) {
    const Key base = zobrist_shell().tables.itemsTable[idx & 1023u];
    return (idx < 1024u) ? base : splitmix64_mix(base ^ (static_cast<u64>(idx >> 10) * HASH_GOLDEN_64));
}
Key zobrist_tier_key(u32 tier) { return zobrist_shell().tables.tiersTable[tier & 3u]; }
Key zobrist_spin_key(u32 ang10) { return zobrist_shell().tables.spinTable[ang10 % 3600u]; }
Key zobrist_fx_key(u32 idx) {
    const Key base = zobrist_shell().tables.fxTable[idx & 1023u];
    return (idx < 1024u) ? base : splitmix64_mix(base ^ (static_cast<u64>(idx >> 10) * ZOBRIST_MUL_A));
}
Key zobrist_color_key(u32 idx) { return zobrist_shell().tables.colorTable[idx & 255u]; }
} // namespace stockcut

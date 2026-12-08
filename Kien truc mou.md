# Thiết Kế Tái Cấu Trúc Toàn Diện `Position` & Execution Pipeline (StockCut Engine)

## 1. Chẩn Đoán Gốc Rễ: Hai Vấn Đề Của `Position` Hiện Tại

`Position` hiện tại đang gặp đồng thời **hai nút thắt kiến trúc**:

1. **Ô nhiễm mặt bằng bộ nhớ (Memory Temperature Mixing):**
   Nhồi chung dữ liệu khai báo nguội (`TimelineItem`, `KfArena`, 9 Subsystem Arenas), dữ liệu biên dịch tĩnh (`TemporalRegimeTable`, `zBuckets`) và trạng thái khung hình nóng (`evalBox4_`, `historyRing_`) vào một class hơn 60 biến thành viên.

2. **Luồng thực thi hướng Slot (Slot-Centric Funnel) & Đa nguồn chân lý (Multi-SSOT):**
   * **Luồng chạy:** Lấy từng `slot` đẩy qua một hàm phễu khổng lồ (`evaluate_slot_T` $\to$ `eval_ctrl_hook`) với hàng chục nhánh `if` lặp lại bên trong vòng lặp (`isHooked?`, `pureBoxSlotsBB_?`, `surfAnimBB_?`, `fxArena.has_kf()?`, `ua.has(s)?`), sinh hàng chục bản copy template `Mode × Type × HasBass` làm loãng I-Cache.
   * **Dữ liệu trùng lặp:** Tọa độ của một slot bị nhân bản ở **4 nơi** (`TimelineItem::baseX/Y/W/H`, `Slot::aabb`, `baseSlotBlocks[s].reg[0..3]`, `activeSlotBlocks[s].reg[0..3]`), buộc mọi hàm sửa dữ liệu phải gọi các bản vá đồng bộ thủ công (`sync_slot_block_spatial_defaults`, xóa 6 bitboard/cache rời rạc).

---

## 2. Ba Trụ Cột Của Kiến Trúc Mới (Không Đi Theo Lối Mòn ECS/OOP)

Thay vì dùng ECS truyền thống (gây indirection qua entity/component map), ta tận dụng trực tiếp sức mạnh nguyên bản của **StockCut (`Block` thanh ghi vô danh + `Mask` bitboard Radix-64)** qua 3 cuộc cách mạng luồng:

### Trụ Cột 1: Nguồn Chân Lý Duy Nhất 1 Chiều (Strict Unidirectional SSOT)
Triệt tiêu hoàn toàn dữ liệu trùng lặp và các hàm đồng bộ ngược xuôi:

```
[ Authoring SSOT ]        [ Compiled Read-Only ]       [ Write-Only Output ]
  TimelineItem (32B)  ──►      RegimeBook        ──►      EvalPlanes (SoA)
  baseSlotBlocks[s]         (Baked Bitboards)            (box4, xform4, meta)
```

* **`TimelineItem` thu gọn từ 64B xuống 32B (2 items / L1 Cacheline):**
  Xóa bỏ hoàn toàn `baseX`, `baseY`, `baseW`, `baseH`, `rotateDeg` khỏi `TimelineItem`. Nó chỉ giữ định danh thời gian và cấu trúc:
  `{ uid, startMs, endMs, zIndex, resourceId, type, tier, flags }`.
* **`baseSlotBlocks[s]` là SSOT duy nhất cho mọi thuộc tính không gian & hiển thị:**
  `reg[0..3]` luôn là AABB `{x0, y0, x1, y1}`, `reg[4]` là `rotateDeg`, `reg[6]` là `opacity`. Không bao giờ tồn tại bản sao thứ hai của hình học tĩnh.
* **`EvalPlanes` là vùng nhớ đầu ra chỉ-ghi (Write-Only) của Kernels:**
  Không một hàm authoring hay warm-mutation nào được phép ghi trực tiếp vào `evalBox4_` hay `evalXform4_`.

---

### Trụ Cột 2: Đảo Chiều Vòng Lặp Sang "Bitboard-Driven Micro-Kernels"
Thay vì `for (slot)` rồi bên trong hỏi `if (có tính năng X)`, ta **phép giao bitboard `Mask` ngay ngoài vòng lặp** để kích hoạt các **Micro-Kernel đồng nhất, thẳng tuột (straight-line), không nhánh rẽ**:

```cpp
// LUỒNG MỚI: Mỗi Kernel chỉ chạm đúng 1-2 mảng dữ liệu liên tục, 0 lệnh if phân loại bên trong!
void Position::execute_kernels(const Mask& varying, TimePoint nowMs, StateInfo<Mask>& outSt) noexcept {
    // Kernel 1: Pure Box4 Kinematic (chỉ chạm tracks + slotPoly4 + evalBox4_ -> 4 slots/CL)
    if (const auto m = varying & book_->pureBoxBB; m.any()) [[likely]]
        kernel_kinematic_box4(m, nowMs, outSt);

    // Kernel 2: Harmonic Spin (chỉ chạm baseSlotBlocks[reg 4, spin] + evalXform4_.x -> SIMD)
    if (const auto m = varying & book_->harmonicSpinBB; m.any())
        kernel_harmonic_spin(m, nowMs);

    // Kernel 3: General Multi-Register Track (nội suy Horner SIMD128 cho các slot động phức tạp)
    if (const auto m = varying & book_->generalTrackBB; m.any())
        kernel_general_track(m, nowMs, outSt);

    // Kernel 4: Text Steps & Inline Flow (chỉ chạy trên subset Text có step/flow)
    if (const auto m = varying & book_->textFlowStepBB; m.any())
        kernel_text_flow_step(m, nowMs);

    // Kernel 5: Bass-Reactive Palette (chỉ kích hoạt khi có slot Bass đang active)
    if (const auto m = varying & book_->bassReactiveBB; m.any())
        kernel_bass_color(m, nowMs);

    // Kernel 6, 7, 8: Sparse Subsystem Kernels (0 chi phí khi scene không dùng tính năng đó)
    if (const auto m = varying & book_->surfAnimBB; m.any())  kernel_surface_eval(m, nowMs);
    if (const auto m = varying & book_->fxKfSubBB; m.any())   kernel_fx_eval(m, nowMs);
    if (const auto m = varying & book_->hookedUnitBB; m.any()) kernel_hooks_and_units(m, nowMs);
}
```

**Hiệu quả vật lý so với kiến trúc cũ:**
* **Xóa sổ 300+ dòng template bùng nổ (`Mode × Type × HasBass`):** Kích thước mã máy WASM giảm mạnh, toàn bộ hot kernels nằm gọn trong L1 Instruction Cache.
* **Tăng mật độ L1D Cache:** Khi `kernel_kinematic_box4` chạy, CPU chỉ nạp tuần tự `tracks` và `evalBox4_` (16B/slot), không nạp nhầm một byte nào của `TextBlock` (128B) hay `EvalMeta`.

---

### Trụ Cột 3: Hàng Rào Dữ Liệu Bẩn Một Cổng (`Dirty-Plane Barrier`)
Chấm dứt vĩnh viễn tình trạng xóa cache rải rác ở 10 hàm khác nhau và lỗi *"1-frame black flash"* khi `update_slot_text_bounds` chạy giữa khung hình.

Mọi thao tác thay đổi dữ liệu (dù từ JSON, UI kéo thả, hay text shaping giữa frame) **tuyệt đối không chạm vào `st`, `rootState_` hay xóa cache thủ công**. Chúng chỉ bật bit vào đúng **2 bitboard trong `SceneDeck`**:

1. **`dirtyTopologyBB`:** Bật khi thay đổi làm thay đổi cấu trúc thời gian/không gian toàn cục (`startMs`, `endMs`, `zIndex`, thêm/xóa slot, thêm/xóa `StyleSegment`).
2. **`dirtyValueBB`:** Bật khi thay đổi giá trị nội tại của slot (`baseSlotBlocks`, `Track` keyframes, `update_slot_text_bounds`, `Surface`, `Fx`).

**Cổng đồng bộ duy nhất ở đầu `Position::advance(t)`:**

```cpp
[[gnu::always_inline]] inline void sync_dirty_barrier() noexcept {
    if (__builtin_expect((deck_->dirtyFlags & DIRTY_ANY) == 0u, 1)) [[likely]] {
        return; // 1 phép kiểm tra bit duy nhất ở 99.9% khung hình!
    }
    sync_dirty_slow(); // Xử lý dứt điểm: rebuild book (nếu dirtyTopo) + re-eval dirtyValueBB (nếu dirtyVal)
}
```

---

## 3. Phân Tầng Vật Lý Bộ Nhớ (3 Thực Thể Độc Lập)

### 3.1. `SceneDeck<Mask>` — Kho Khai Báo Khả Biến (Cold / Authoring)
Chứa dữ liệu gốc và toàn bộ Subsystem Arenas. Không có bất kỳ hàm thực thi timeline nào.

```cpp
template <typename Mask = DefaultSlotMask>
struct SceneDeck {
    u32 slotCap = static_cast<u32>(Mask::BITS);
    u32 topLevelCount = 0u;
    TimePoint projectDurationMs = 0;
    float stageW = DEFAULT_STAGE_WIDTH_F32;
    float stageH = DEFAULT_STAGE_HEIGHT_F32;

    // 1. Core Authoring Arrays (SSOT)
    SlotStorage<TimelineItem> items;          // 32B/slot (chỉ thời gian, zIndex, type, flags)
    SlotStorage<TextBlock>    baseSlotBlocks; // 128B/slot (SSOT hình học, màu, opacity, xoay)
    SlotStorage<Track>        tracks;         // 32B/slot
    KfArena                   keyframeArena;
    TextBlock                 baseRootBlock;

    // 2. Style & Sparse Subsystems
    Sentinel<StyleSegment, 32, 0, 1> styleSegments;
    u32                              styleSegmentCount = 0u;
    Sparse<Surface>                  surfaces;
    Sparse<Track>                    surfTracks;
    surf::Slab                       maskSlab;
    css::Planes<limits::Timeline::MAX_HIER_SLOTS> planes;

    // 3. Control Tree & Domain Arenas
    SlotStorage<CtrlNode>      ctrls;
    CtrlNode                   rootCtrl;
    SlotStorage<BassCfg>       bassParams;
    Specs                      specs;
    unit::Arena                units;
    txt::FlowArena             flows;
    txt::StepArena             steps;
    effect_catalog::FxArena    fxArena;
    BassHitArena               bassHits;
    AudioMap                   musicScript;
    timeline::ScopeArena<Mask> scopes;
    path::PathArena            paths;

    // 4. Dirty-Plane Barrier State (Cổng đồng bộ duy nhất)
    u32  dirtyFlags = 0u; // bit 0: DIRTY_VALUE, bit 1: DIRTY_TOPOLOGY
    u32  batchDepth = 0u;
    Mask populatedBB;
    Mask dirtyTopologyBB;
    Mask dirtyValueBB;
};
```

### 3.2. `RegimeBook<Mask>` — Sổ Tay Đã Nướng Bất Biến (Compiled Read-Only)
Được sinh ra bởi `compiler::compile_book(deck, book)`. Hoàn toàn **Read-Only** khi chạy khung hình.

```cpp
template <typename Mask = DefaultSlotMask>
struct alignas(64) RegimeBook {
    // 1. Bảng phân đoạn thời gian O(1)
    TemporalRegimeTable<Mask> temporalTable;

    // 2. Bảng thuộc tính tĩnh đã nướng (64B/slot)
    SlotStorage<CompiledSlot> slots; // staticZobristKey, tileFootprint, innerFootprint, resolvedResource, resolvedOpacity, varyingProps

    // 3. Z-Order & Occlusion Bank
    u32                         zBucketCount = 0u;
    SlotStorage<i32>            zBucketLevels;
    stockcut::Mask<u64[]>::Bank zBuckets;
    stockcut::Mask<u64[]>::Bank zPrefixBelow;
    SlotStorage<u16>            slotZLevel;
    SlotStorage<SlotIdx>        zRankToSlot;
    SlotStorage<SlotIdx>        slotToZRank;
    SlotStorage<Bitboard>       slotVisibleTiles;
    SlotStorage<Rect<float>>    slotScissorBoxes;

    // 4. Bitboard Phân Loại Tĩnh Cho Micro-Kernels (1 lần quét lúc compile)
    ByTypeMask<Mask>        byTypeBB;
    ByDynamicAxisMask<Mask> byDynamicAxisBB;
    Mask visualSlotsBB;
    Mask drawableVisualBB;
    Mask pureBoxBB;          // Dành riêng cho Kernel 1 (16B Box4 SIMD)
    Mask harmonicSpinBB;     // Dành riêng cho Kernel 2 (Spin)
    Mask generalTrackBB;     // Dành riêng cho Kernel 3 (Multi-reg Horner)
    Mask textFlowStepBB;     // Dành riêng cho Kernel 4 (Text Flow/Step)
    Mask bassReactiveBB;     // Dành riêng cho Kernel 5 (Bass)
    Mask surfAnimBB;         // Dành riêng cho Kernel 6 (Surface)
    Mask fxKfSubBB;          // Dành riêng cho Kernel 7 (Fx)
    Mask hookedUnitBB;       // Dành riêng cho Kernel 8 (Hooks & Units)
    Mask mediaOnlyBB;        // Video 16-phase clock
    MultiArray<Mask, 16> mediaPhaseBB;
    Mask staticOccludedBB;
    Mask staticOffscreenBB;
    Mask staticFullscreenBlockersBB;
};
```

### 3.3. `Position<Mask>` — Bộ Máy Thế Trận Hot Path (Chuẩn Stockfish)
Siêu gọn, toàn bộ scalar nóng nằm trọn trong **Cacheline 0 (64 bytes)**.

```cpp
template <typename Mask = DefaultSlotMask>
class alignas(64) Position {
public:
    // === CACHELINE 0 (0..63): HOTTEST HORIZON GATE ===
    TimePoint        horizonStart_        = 1;
    TimePoint        horizonEnd_          = 0;
    Key              staticFrameKey_      = 1ULL;
    Key              runningDynamicZobrist = 0ULL;
    TimePoint        currentTimeMs        = -1;
    StateInfo<Mask>* st                   = nullptr;
    const RegimeBook<Mask>* book_         = nullptr;
    SceneDeck<Mask>*        deck_         = nullptr; // non-const chỉ để clear dirtyFlags tại barrier
    u32              lastRegimeId_        = 0u;
    u32              lastTopoId_          = INVALID_U32;
    u32              historyCursor_       = 0u;
    u32              historyDepth_        = 0u;

    // === CACHELINE 1 (64..127): WARM TOKENS & COUNTERS ===
    u64              regimeToken_         = 1ULL;
    u32              epoch_               = 0u;
    u32              topologyEpoch_       = 0u;

    // === ALIGNED RUNTIME BUFFERS ===
    alignas(64) StateInfo<Mask>                           rootState_;
    alignas(64) MultiArray<StateInfo<Mask>, 8>            historyRing_;
    alignas(64) EvalPlanes<Mask>                          eval_;       // Write-only output cho Renderer
    alignas(64) EvalScratch<Mask>                         scratch_;    // activeSlotBlocks, slotHorner, slotPoly4, activeStyleEnv
};
```

#### Cấu trúc `EvalPlanes<Mask>` (Giao diện duy nhất cho Renderer):
```cpp
enum EvalPlaneBit : u32 {
    EP_VISIBLE      = 0, // Bitboard layer đang hiển thị (opacity > eps && !CSS_HIDDEN)
    EP_INITIALIZED  = 1, // Bitboard layer đã nạp giá trị tĩnh vào EvalPlanes
    EP_CUSTOM_PIVOT = 2, // Bitboard layer dùng tâm xoay tùy chỉnh
    EP_NONZERO_ROT  = 3, // Bitboard layer có góc xoay != 0
    EP_DYNAMIC_MODE = 4, // Bitboard layer đang chạy động
    EP_RAMPING      = 5, // Bitboard layer đang nội suy liên tục
    EP_PREV_KF      = 6, // Bitboard layer có keyframe ở chunk trước
    EP_COUNT        = 7
};

template <typename Mask>
struct alignas(64) EvalPlanes {
    SlotStorage<Vec4f>          box4;    // 16B/slot: x0, y0, x1, y1
    SlotStorage<Vec4f>          xform4;  // 16B/slot: rotDeg, opacity, pivotOx, pivotOy
    SlotStorage<EvalMeta>       meta;    // 16B/slot: resourceId, filter, opCode, flags, shadowBlur
    typename Mask::Bank         bits;    // 7 bit-planes liền kề (xóa toàn bộ bằng 1 lệnh clear_all())
    mutable EvalPlanesAbi       abi{};   // Zero-copy 32B descriptor cho WASM/JS
};
```

---

## 4. So Sánh Trực Diện: Kiến Trúc Cũ vs. Kiến Trúc Mới

| Tiêu chí | Kiến trúc cũ (`position.h`) | Kiến trúc mới (`Deck + Book + Position`) |
| :--- | :--- | :--- |
| **Kích thước `position.h`** | ~1,650 dòng (trộn Cold + Warm + Hot) | **~350 dòng** (100% Hot Runtime) |
| **Độ dài vòng lặp đánh giá** | 1 hàm phễu 220 dòng (`evaluate_slot_T`) + 120 dòng `eval_ctrl_hook` | **8 Micro-Kernels độc lập** (mỗi kernel 15–35 dòng, 0 `if` phân loại) |
| **Nguồn chân lý tọa độ** | Nhân bản ở **4 nơi** (`TimelineItem`, `Slot`, `baseBlock`, `activeBlock`) | **1 nơi duy nhất** (`baseSlotBlocks[s].reg[0..3]`) |
| **Đồng bộ & Xóa cache** | Gọi tay ở **10+ hàm**, dễ gây bug đen 1 frame | **1 cổng `sync_dirty_barrier()` duy nhất** qua `dirtyTopologyBB` / `dirtyValueBB` |
| **Bitboard runtime** | 12 biến `Mask` khai báo rời rạc | **1 `Mask::Bank` duy nhất** (`EP_COUNT = 7`), xóa bằng 1 lệnh |
| **Tương thích ABI ngoài** | Gọi trực tiếp vào `Position` | Giữ nguyên 100% qua lớp bọc mỏng `TimelineSession` ở WASM bridge |

---

## 5. Lộ Trình Triển Khai Từng Bước (4 Giai Đoạn Sạch)

1. **Giai đoạn 1 — Thống nhất SSOT & Gom `EvalPlanes`:**
   * Loại bỏ `baseX/Y/W/H/rotateDeg` khỏi `TimelineItem` (đọc thẳng từ `baseSlotBlocks[s]`).
   * Gom `evalBox4_`, `evalXform4_`, `evalMeta_` và 7 bit-planes vào `EvalPlanes<Mask>`.
2. **Giai đoạn 2 — Chuyển đổi sang Bitboard-Driven Micro-Kernels:**
   * Thay thế `evaluate_slot_T<Mode, Type, HasBass>` và `eval_ctrl_hook` bằng 8 hàm `kernel_*` chuyên biệt chạy theo phép giao bitboard `Mask`.
3. **Giai đoạn 3 — Áp đặt `Dirty-Plane Barrier`:**
   * Thay toàn bộ các lời gọi `touch()` / xóa cache rải rác bằng 2 hàm duy nhất: `deck.mark_value_dirty(s)` và `deck.mark_topology_dirty(s)`.
   * Đặt cổng `sync_dirty_barrier()` ở đầu `Position::advance(t)`.
4. **Giai đoạn 4 — Tách vật lý `SceneDeck` & `RegimeBook`:**
   * Di chuyển phần biên dịch sang `timeline_compiler.cpp` (`compiler::compile_book`).
   * Cắt `SceneDeck` và `RegimeBook` ra khỏi `Position`, nối qua `TimelineSession` tại tầng C-ABI (`runtime.cpp`).
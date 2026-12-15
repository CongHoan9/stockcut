# 08 — FINAL ARCHITECTURE CONVERGENCE (ZERO-GUARD STAGING + 3 CONVERGENCE AXIOMS)

Tài liệu đặc tả 4 trụ cột hội tụ cuối cùng đưa toàn bộ luồng nóng của StockCut Engine về mật độ cô đọng tối đa ngang chuẩn [`native/property/block.h`](file:///c:/Users/84352/Desktop/Video/native/property/block.h), triệt tiêu hoàn toàn guard vá tạm, triệt tiêu rẽ nhánh `switch` trên đường tiêu thụ nóng, thống nhất ranh giới đọc khung hình về một mảng phẳng `const FrameBlock*`, và khóa cứng từ điển thanh ghi tại thời điểm biên dịch.

---

## 1. TRỤ CỘT 0: TRIỆT TIÊU GUARD VÁ `is_batching()` BẰNG DOUBLE-BUFFERED ATOMIC-SWAP STAGING

### 1.1 Bản chất lỗi cũ
Trong kiến trúc nạp tuần tự trước đây, lát cắt `INGEST_APPLYING` xóa và ghi đè trực tiếp lên `Position<>` và `Timeline<>` đang phát (live). Giữa hai lát cắt bất đồng bộ, cảnh đang chạy rơi vào trạng thái dở dang, buộc phải chèn hàng loạt chốt chặn vá tạm:
- `if (pos.is_batching()) [[unlikely]] return 0u;` trong `native/render/renderer.cpp`
- `if (timeline_position().is_batching()) return 0u;` trong `native/app/manager.cpp`
- `if (workerIngestState >= 3 && workerIngestState <= 4) return;` trong `js/render-worker.js`
- `cancelActiveApply_()` và cờ `ingTouchedLiveScene_` trong `compiler.cpp` / `manager.cpp`

### 1.2 Hợp đồng Double-Buffered Atomic Swap (`0` Guard)
Toàn bộ trạng thái nạp mới được dựng biệt lập trong `CompileScratch` (`stagingPos`, `stagingRt`, `stagingMerkle`, cùng hàng đợi tạm `ingStagedTex_`, `ingStagedTextMeta_`, `ingStagedTextChars_`):
- Xuyên suốt `INGEST_EXPANDING`, `INGEST_EMITTING`, và `INGEST_APPLYING`, đối tượng live (`timeline_position()`, `projectRuntime()`, `default_render()`, `slotMerkle_`, `AudioMap`) **không bị chạm một byte nào** — video hiện tại tiếp tục render 60 FPS liên tục mà không cần bất kỳ câu lệnh `if (is_batching())` nào.
- Nếu người dùng hủy hoặc gặp lỗi JSON ở bất kỳ lát cắt nào, `abortIngest()` chỉ đặt lại cờ nội bộ trong $O(1)$, trạng thái live nguyên vẹn 100%.
- Tại lát cắt cuối `INGEST_FINALIZING`, thực hiện duy nhất một phép tráo bộ đệm nguyên tử $O(1)$ tại chỗ (in-place buffer swap) không sao chép sâu, giữ bất biến 100% địa chỉ `&scene()`, `&regime()`, `&flows()`, `&specs()`, `&scopes()`, `&fx_arena()`, `&music_script()` cho mọi worker SMP và tham chiếu bên ngoài:
  - [`Position::adopt_from`](file:///c:/Users/84352/Desktop/Video/native/timeline/position.h): `scene_->swap_with(*staging.scene_)` và `regime_->swap_with(*staging.regime_)` + `reset_runtime_state()` trên cả hai `Position` (đồng bộ dung lượng `pose_.mask` / `pose_.bake` / `regime_.mask` trong `sync_capacity()`).
  - [`Timeline::adopt_from`](file:///c:/Users/84352/Desktop/Video/native/timeline/runtime/runtime.h): tráo trực tiếp toàn bộ bộ đệm phẳng và `bind_scene(targetPos)`.
  - Xả danh sách texture/text đã gom tạm sang `Render`.

---

## 2. TRỤ CỘT 1: HỘI TỤ BẢNG ĐIỀU PHỐI (DISPATCH CONVERGENCE)

1. **Xóa vật lý `native/property/prop_switch.inl`:** Mọi điểm gọi chuyển thẳng về `prop::lookup(...)` (bảng FNV-1a tạo bằng `consteval` trong [`native/property/props.h`](file:///c:/Users/84352/Desktop/Video/native/property/props.h)).
2. **Triệt tiêu 100% `switch` điều phối tại 9 mô-đun tiêu thụ nóng (`18 -> 0` switches trong tầng dispatch/property/timeline/render; chỉ còn `12` switch giải mã bytecode cố định trong máy ảo `native/core/vm.cpp` và bộ biên dịch `native/jit/wasm.h`):**
   - [`native/property/props.h`](file:///c:/Users/84352/Desktop/Video/native/property/props.h) (`6 -> 0`): thay toàn bộ chuỗi `switch` phân rã trục `decode_axis_pack` / `resolve_key` bằng bảng `consteval` đóng gói `u64` (`kAxisSuffixLut[128]`, `kRoot1Lut[32]`, `kRoot2Lut[32]`), chứng minh 100% lúc biên dịch bởi `static_assert(verify_factored_keys())`.
   - [`native/property/block.h`](file:///c:/Users/84352/Desktop/Video/native/property/block.h) (`3 -> 0`): nướng sẵn 27 mảnh đa thức/bounce 16B-aligned trong `consteval kBuiltinPieces[27]` (xóa sạch tính toán nghịch đảo bounce tại runtime) và thay toàn bộ `switch` trong `resolve_sub_tau` / `load_piece_coeffs` bằng 3 bảng con trỏ hàm O(1) (`kSubTauDispatch[16]`, `kPolySubTauDispatch[16]`, `kLoadPieceDispatch[16]`).
   - [`native/timeline/runtime/runtime.cpp`](file:///c:/Users/84352/Desktop/Video/native/timeline/runtime/runtime.cpp) (`3 -> 0`): thay `switch (route)` và `switch (bakedEffectHashMask)` bằng 3 bảng con trỏ hàm tĩnh O(1) (`kStandaloneRouteLut[8]`, `kAttachedRouteLut[8]`, `kFxHashLut[6]`).
   - [`native/render/spec.h`](file:///c:/Users/84352/Desktop/Video/native/render/spec.h) (`1 -> 0`), [`native/effect/fuse.cpp`](file:///c:/Users/84352/Desktop/Video/native/effect/fuse.cpp) (`1 -> 0`), [`native/core/ctrl.h`](file:///c:/Users/84352/Desktop/Video/native/core/ctrl.h) (`3 -> 0`), [`native/core/unit.h`](file:///c:/Users/84352/Desktop/Video/native/core/unit.h) (`1 -> 0`): chuyển sang bảng tra cứu `consteval` O(1) và đệ quy compile-time `if constexpr`.

---

## 3. TRỤ CỘT 2: HỘI TỤ TRẠNG THÁI TRUNG GIAN (`Position / Pose / Bake -> const FrameBlock*`)

Định nghĩa khối khung hình phẳng chuẩn GPU Uniform Buffer (0 struct mới — thuần `using` alias trong [`native/timeline/pose.h`](file:///c:/Users/84352/Desktop/Video/native/timeline/pose.h)):

```cpp
using FrameBlock = Block<12, 1>; // Exact 64 bytes = 1 L1 cacheline, alignof == 16
```

- **Tương thích tiền tố 1:1 với `BIT_AND_REGISTER_DICTIONARY.txt`:**
  - `reg[0..3] = {x0, y0, x1, y1}`, `reg[4] = rotateDeg`, `reg[5] = pivotX`, `reg[6] = opacity`, `reg[7] = pivotY`, `reg[8] = resourceId`, `reg[9] = colorRGBA`, `reg[10] = textBgRGBA`, `reg[11] = shadowBlur`.
  - `bits[0..55]` nướng sẵn toàn bộ bit trạng thái và năng lực tĩnh (`VISIBLE`, `CUSTOM_PIVOT`, `NON_ZERO_ROT`, `PURE_BOX`, `HAS_SURFACE`, `HAS_SPEC`, `HW_BLEND`, `NO_PULL`, `HAS_UNITS`, `FLOW_TEXT`, `HAS_TEXT_BG`, `PATH_STROKE`, `CAN_OPAQUE`, `HAS_PROJECT`, `OPCODE`, `ANIM_PLANES`, `TRACK_MODE`, `MEDIA_TYPE`, `META_FLAGS`).
- **Đồng bộ vi sai $O(|\text{dirtyBB}|)$ và $O(1)$ cache hit:** [`Position::bake_frame_blocks`](file:///c:/Users/84352/Desktop/Video/native/timeline/position.h) chỉ nướng tĩnh 1 lần khi `scene/topo/specs/units epoch` đổi; các khung hình thường chỉ cập nhật đúng slot trong `st.dirtyBB` (riêng `PURE_BOX` chỉ sao chép đúng 1 vector SIMD128 `16B`).
- **Tách hoàn toàn tầng `render/`:** [`QuadStream`](file:///c:/Users/84352/Desktop/Video/native/render/command.h) giảm từ **37 xuống 24** truy cập `Position` (xóa sạch 3 phép dò `specs/units/surface` trên mỗi quad cùng `resolve_slot_color`, `resolve_text_bg_color`, `slot_block`, `pure_box_slots_bb`, `anim_plane_mask`, `mode_of`), còn [`renderer.cpp`](file:///c:/Users/84352/Desktop/Video/native/render/renderer.cpp) đọc thẳng `HAS_SURFACE`, `TEXT_BG`, `OPACITY` từ con trỏ `const FrameBlock*`. Xuất zero-copy qua `wasm_pos_get_frame_blocks_ptr()`.

---

## 4. TRỤ CỘT 3: ĐÓNG BĂNG TỪ ĐIỂN THANH GHI (ABI FREEZE) & BỘ GIẢI THUẦN SỐ HỌC

1. **Dấu ấn đóng băng ABI tại compile-time ([`native/property/abi_freeze.h`](file:///c:/Users/84352/Desktop/Video/native/property/abi_freeze.h)):**
   - Khóa cứng toàn bộ kích thước khối (`Image/Video/Audio = 80B`, `Text/Path = 112B`, `Surface = 96B`, `CtrlNode = 32B`, `Fx = 32B align32`, `FrameBlock = 64B`, `AffineBox = 64B`), mọi chỉ mục thanh ghi và bit từ Section 2.1 đến 2.11, cùng toàn bộ `187` mục `prop::kSchemas`.
   - Tính mã băm FNV-1a 64-bit tại `consteval`: **`ABI_FREEZE_HASH = 0x7AB72E2FBEAF986D`** (đã mở rộng bao phủ cả `PathBlock`, `Spec`, và `AffineBox`), khóa chặt trong `abi_freeze.h`, đóng dấu tại Phần 0 của [`BIT_AND_REGISTER_DICTIONARY.txt`](file:///c:/Users/84352/Desktop/Video/BIT_AND_REGISTER_DICTIONARY.txt), và đối chiếu chéo tự động bởi `scripts/audit_7_laws.py` (Law Q10).
   - Quá trình đóng băng đã phát hiện và sửa triệt để sai lệch cũ tại mục `2.3 TextBlock` trong `BIT_AND_REGISTER_DICTIONARY.txt` so với [`native/property/text.h`](file:///c:/Users/84352/Desktop/Video/native/property/text.h).
2. **Bộ giải ràng buộc thuần số học Block-to-Bake (`0 if`, `0 for`, `0 alloc` trong [`native/property/box.h`](file:///c:/Users/84352/Desktop/Video/native/property/box.h)):**
   - `box::solve_text_block_boxes(const Block<24, 1>&, ...)`: đọc thẳng thanh ghi `[0..3, 7..8]` của `TextBlock`.
   - `box::project_block_to_frame(const Block<24, 1>&, Block<12, 1>&)`: chiếu thẳng thanh ghi bằng SIMD128 (`1.03 ns/op`).
   - `box::solve_box_inset_to_frame(..., Block<12, 1>&)`: giải trực tiếp W3C CSS Box Inset và ghi thẳng vào `FrameBlock::reg[0..3]` (`3.59 ns/op`).

---

## 5. KẾT QUẢ KIỂM CHỨNG 5 CỔNG (VERIFIED MEASUREMENTS)

| Cổng kiểm chứng | Công cụ | Kết quả đo thật |
| :--- | :--- | :--- |
| Cổng 1: Static Control-Flow & 11 Laws | `audit_math_kernels.py --strict` + `audit_7_laws.py --strict` | **23/23 kernel PASS** (`0` violations); **Q1–Q11 = 0 violations** (`static_assert = 382`, `if_constexpr = 482`, `engine_structs = 434/434`, `timeline_switches = 0`, `0` `is_batching`, `prop_switch.inl` đã xóa, ABI hash khớp 100%, Q11 `0` raw `.reg[`/`.bits.words`/`.active.words` ngoài `block.h`) |
| Cổng 2: Math Axiom & ABI Freeze | `run_logic.py math --label candidate` | **441 / 441 PASS (0 Failed)**; `ABI_FREEZE_HASH = 0x7AB72E2FBEAF986D`; `project_block_to_frame = 1.03 ns/op`, `solve_box_inset_to_frame = 3.59 ns/op`, `law::apply_media_law<Text> = 0.92 ns/op` |
| Cổng 3: Core Audit & Frame Throughput | `run_logic.py both --label candidate` | **483 / 483 PASS (0 Failed)** (gồm `Round20b` chứng minh toàn bộ F1–F6, Staging `CtrlReg` + `styles` sentinel, Pull-Cleared `DirtyDomain`, Differential `undo_step`, Differential `wasm_clock_seek`, Seek Plateau/Over-Ramp/Selective-BgEdge); `master_1x = 990.1 ns/frame`, `master_4x = 3,518.0 ns/frame`, `master_16x = 17,412.1 ns/frame` (**57,431 FPS CPU**), `diff4096_play = 1,925.5 ns/frame` (**519,346 FPS CPU**), `diff4096_seek = 59,026.6 ns/frame` (**16,941 FPS CPU**) |
| Cổng 4: Production Publish & Node ABI | `build_native.py --publish` + 6/6 `tests/*.cjs` | **6 / 6 PASS**; `1,024 obj = 0.185 ms/frame (5,398 FPS CPU)`, `4,096 obj = 0.144 ms/frame (6,948 FPS CPU)`, Chunked 1,024 obj `maxSlice = 1.63 ms` parity 100% bit-exact |

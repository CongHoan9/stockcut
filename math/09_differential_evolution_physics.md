# 09 — DIFFERENTIAL-EVOLUTION PHYSICS & STRICT BLOCK ENCAPSULATION (AXIOMS F1–F6)

Tài liệu đặc tả hệ tiên đề toán học cho quá trình hội tụ luồng nóng StockCut Engine về **Hệ Thống Vật Lý Tiến Hóa Vi Sai Thuần Túy**, nơi mọi chuyển động, bố cục, thay đổi trạng thái và tua thời gian (seek) đều vận hành theo luật biến đổi gia tăng (`state <- state + delta` / `dirty +- delta`), tuyệt đối không tính lại phần bất biến, và khóa chặt biên đóng gói `Block::get_value` / `Block::set_value` trên toàn bộ đường nóng.

---

## 1. HỆ TIÊN ĐỀ NỀN TẢNG (`F1`–`F6`)

### Tiên đề F1 — Tách biệt Tuyệt đối Dữ liệu Gốc Bất Biến (`Genesis`) vs Trạng thái Tiến Hóa Sống (`Live`)
Mọi vật thể $s$ thuộc kiểu $\mathcal{T} \in \{\text{Div}, \text{Text}, \text{Image}, \text{Video}, \text{Path}, \text{Background}\}$ có trạng thái tại thời điểm $t$:

$$S_s(t) = B_{s,0} \;\oplus\; \Delta_s(t)$$

1. **`Genesis` (Dữ liệu Gốc Bất Biến — nạp đúng 1 lần từ JSON):**
   - Bao gồm toàn bộ bản chụp tĩnh của thế giới dự án: `Scene`, `Regime`, `CtrlReg` (bản chụp JSON/inst tách riêng khỏi cảnh đang phát), `TemplateArena`, `AudioMap`, và bảng sentinel `styles[styleCount] = TIME_MAX_SENTINEL_I64`.
   - Mọi vật thể **không có keyframe (`kfMask == 0`)** đã hoàn thiện 100% giá trị xuất ngay lúc nạp `Genesis` vào `LiveBlock[s]`. Trong toàn bộ quá trình phát và tua, chi phí tính toán trên thuộc tính bất biến của nó bằng **0 lệnh, 0 byte đọc, 0 byte ghi**.
   - Quá trình nạp dự án mới (`beginIngest -> stepIngest -> INGEST_FINALIZING`) dựng trọn vẹn một `Genesis` mới hoàn toàn biệt lập (bao gồm cả `CtrlReg` và `TemplateArena` staging); cảnh đang phát giữ nguyên trạng thái bất biến 100% cho tới đúng phép tráo nguyên tử $O(1)$ tại `INGEST_FINALIZING`, và không bao giờ bị làm hỏng nếu `abortIngest()` hoặc gặp lỗi cú pháp.
2. **`Live` (Trạng thái Tiến Hóa Sống — 1 nguồn sự thật duy nhất):**
   - Hợp nhất toàn bộ trạng thái đầu ra từng khung về **1 mảng phẳng `LiveBlock` (`FrameBlock = Block<12, 1>`, 64B = 1 L1 cacheline)** được cập nhật tại chỗ bởi các toán tử vi sai, kèm vùng **Pull-Cleared `DirtyDomain`**.

---

### Tiên đề F2 — Định Luật Affine Chính Tắc Theo `MediaType` (0 `if (hasSize)`, 0 Dò Tồn Tại)
Mọi ràng buộc không gian 1D của W3C CSS (§10.3.7, §10.6.4, `left`/`right`/`top`/`bottom`/`inset`/dual-edge stretch/`margin: auto`/canvas center-anchor/`position: relative`/HarfBuzz auto-size) được biên dịch **đúng 1 lần ở `Genesis`** thành 6 hệ số affine thực lưu trong `Block`:

$$w_{\text{raw}} = \alpha_w \cdot P_w + \beta_w + \gamma_w \cdot w_{\text{intr}}, \qquad w = \text{clamp}(w_{\text{raw}},\; w_{\min},\; w_{\max})$$
$$x_0 = P_0 + \alpha_x \cdot P_w + \beta_x - \lambda_x \cdot w, \qquad x_1 = x_0 + w$$

- Mặc định khi không khai báo biên kẹp: $w_{\min} = 0$, $w_{\max} = \text{FLT\_MAX}$.
- **Dạng vi sai (Delta Propagation):** khi khung cha thay đổi $(\Delta P_0, \Delta P_w)$, keyframe dịch chuyển $(\Delta \beta_x, \Delta \beta_w)$, hoặc HarfBuzz đổi độ rộng chữ $\Delta w_{\text{intr}}$:

$$\Delta w_{\text{raw}} = \alpha_w \Delta P_w + \Delta \beta_w + \gamma_w \Delta w_{\text{intr}}$$
$$\Delta x_0 = \Delta P_0 + \alpha_x \Delta P_w + \Delta \beta_x - \lambda_x \Delta w, \qquad \Delta x_1 = \Delta x_0 + \Delta w$$

- Hệ quả trực tiếp:
  - Khi cha `div` tịnh tiến thuần ($\Delta P_w = 0$): mỗi con chỉ chạy đúng 1 phép cộng SIMD128 `live.add_value<0>(Vec4f{dPx, dPy, dPx, dPy})`.
  - Khi `Text` neo cạnh phải (`right: 23%`) đổi nội dung ($\Delta w_{\text{intr}} \ne 0$): với $(\gamma_w = 1, \lambda_x = 1)$, cùng một định luật duy nhất tự động giữ $\Delta x_1 = 0$ mà không có bất kỳ nhánh vá `if (rightAnchored)` nào.
  - Mọi `Law<MediaType>` trên đường nóng có **0 `if` runtime**, **0 `for`/`while`**, **0 biến cờ `hasSize`/`hasStart`/`hasEnd`/`autoStart`/`autoEnd`**.

---

### Tiên đề F3 — Tách Bạch Tuyệt Đối 2 Lớp: "Luồng Định Luật Bất Biến" vs "Vùng Hỗ Trợ Dirty"
1. **Nguồn sự thật cho biến thiên (`kfProps` & `animPlanes` từ JSON):**
   - Toàn bộ tập thuộc tính biến thiên theo thời gian của mỗi slot được xác định tĩnh lúc biên dịch JSON `tracks`/`keyframes` thành mặt nạ bit (`Scene::kfProps`, `Track::animRegMaskLo`, `Regime::Slot::varyingProps`, `Regime::Slot::animPlanes`) và phân vùng thành bitboard hỗ trợ trong `Regime` (`CachedKf`, `CachedVarying`, `CachedXform`, `CachedOpacity`, `CachedContent`, `PureBox`).
   - Không bao giờ dò động `blk.has_prop()` hay hỏi ngược cấu trúc thô trong `Block` để đoán xem thuộc tính có được cấu hình hay không.
2. **Phân vai bất biến:**
   - **Vùng hỗ trợ Dirty (`Regime` support bitboards + `Pose::BakeDirty` / `Pose::RenderDirty`):** Chọn chính xác tập slot $S_{\text{dirty}}$ và nhóm kênh $C_{\text{dirty}}$ cần tiến hóa ở bước $t_0 \to t_1$.
   - **Luồng Định Luật Bất Biến (`law::apply_media_law<MT>`, `law::eval_affine_box`, `law::propagate_delta_affine`, `law::propagate_delta_translate`, `law::resolve_sharp_text_bg`):** Thực thi công thức thuần toán học trên `Block` thông qua `get_value` / `set_value` / `add_value` cho đúng các slot mà Vùng Hỗ Trợ đã khoanh vùng — toàn bộ 6/6 hạt nhân được đấu nối trực tiếp trên luồng sản xuất (`position.h`, `command.h`, `renderer.cpp`).

---

### Tiên đề F4 — Định Lý Tua Thời Gian = Thuần `dirty +- delta` (`evolve(t0 -> t1)`)
Cả phát liên tiếp ($t \to t + \Delta t$), lùi bước ngắn (`undo_step`), lẫn tua nhảy bất kỳ ($t_0 \to t_1$) đều đi qua **1 toán tử tiến hóa vi sai duy nhất**:

1. **Vi sai Topo (1 phép `XOR` SIMD128):**
   $$\Delta_{\text{topo}} = A(t_0) \oplus A(t_1), \qquad E^- = A(t_0) \setminus A(t_1), \qquad E^+ = A(t_1) \setminus A(t_0), \qquad P = A(t_0) \cap A(t_1)$$
   - Slot rời khung ($E^-$): chỉ tắt bit `fb_bit::VISIBLE` trong `LiveBlock[s]` và XOR trừ khóa Zobrist. **0 tính lại.**
   - Slot tĩnh vào khung ($E^+ \cap \text{staticBB}$): dữ liệu trong `LiveBlock[s]` đã hoàn thiện từ `Genesis` (hoặc lần cuối trước khi rời khung) $\implies$ chỉ bật bit `fb_bit::VISIBLE` và XOR cộng khóa Zobrist. **0 tính lại.**
   - Slot tĩnh đang hiện diện ($P \cap \text{staticBB}$): **0 lệnh thực thi.**
2. **Cắt tỉa Bình Nguyên Khi Tua (Seek Plateau Pruning):**
   - Với slot động persisting ($s \in P \cap \text{dynamicBB}$): nếu `seg(t0) == seg(t1)` và `invSpan[seg] == 0.0f` (đoạn trước KF đầu, sau KF cuối, hoặc `CURVE_HOLD`) $\implies$ $\Delta_s(t_0 \to t_1) \equiv 0$, **bỏ qua ngay trong $O(1)$ kể cả khi tua qua hàng trăm giây.**
3. **Tiến hóa Kênh Không Trôi Số Học:**
   - **Kênh tuyến tính / xoay đều:** Neo tại nút đoạn $v(t_1) = v_{\text{knot}} + \text{vel}\cdot(t_1 - t_{\text{knot}})$ (1 FMA, sai số tích lũy $= 0$, bất biến với mọi bước nhảy $\Delta t$).
   - **Kênh bậc 2–3 (`Poly4`):** Đánh giá đúng các kênh nằm trong `kfRegMask`, so sánh SIMD `v_new != v_old`; chỉ ghi `LiveBlock` và bật cờ dirty khi giá trị thực sự biến đổi.
   - **Khóa Zobrist giao hoán (Abelian XOR):** $K(t_1) = K(t_0) \oplus \bigoplus_{s \in E^-} h_s \oplus \bigoplus_{s \in E^+} h_s \oplus \bigoplus_{s \in \Delta_{\text{mut}}} (h_{s,\text{old}} \oplus h_{s,\text{new}})$.

---

### Tiên đề F5 — Một `LiveBlock` Duy Nhất & Mặt Nạ Dirty Rút Theo Consumer (`Pull-Cleared DirtyDomain`)
- Xóa bỏ cơ chế đồng bộ trễ dựa trên `st.dirtyBB` 1-frame vốn dễ mất đồng bộ khi `advance()` nhiều lần liên tiếp, `undo_step()`, đột biến `Specs` runtime, chuyển đoạn `Style`, hay đọc trực tiếp `wasm_pos_get_frame_blocks_ptr()`.
- `Pose` duy trì các hàng bitboard tích lũy bền vững trong `Pose::mask`:
  - `Pose::BakeDirty` (tích lũy mọi slot vừa tiến hóa trạng thái, chỉ xóa sau khi đồng bộ thẳng vào `LiveBlock`, hoặc ghi thẳng `LiveBlock` tại chỗ trong cùng vòng lặp để triệt tiêu lượt duyệt thừa!).
  - `Pose::RenderDirty` (chỉ xóa khi `QuadStream` / `Render` thực sự tiêu thụ xong).
- Các đường cập nhật nóng (`eval_pure_box_varying`, `eval_mode_slot`, `undo_step`, `apply_style_segment`, `Specs::mut/push_gpu_fx`, `update_slot_text_bounds`) đều cập nhật trực tiếp `LiveBlock[s]` hoặc đánh dấu `BakeDirty` một cách khép kín $\implies$ `LiveBlock` luôn khớp 100% ở mọi thời điểm.

---

### Tiên đề F6 — Đóng Gói Tuyệt Đối `Block::get_value` / `Block::set_value` / `Block::add_value` (Law Q11)
- Mọi thao tác đọc, ghi, và cộng dồn vi sai (`+= delta`) lên dữ liệu thanh ghi và bit của `Block<N, B>` bên ngoài định nghĩa `Block` (tại `property/law.h`, `property/box.h`, `timeline/position.h`, `render/command.h`, `render/renderer.cpp`) **BẮT BUỘC** đi qua:
  - `blk.get_value<T, Addr, BitWidth>()` (hỗ trợ trực tiếp `Vec4f` SIMD128 1 lệnh `wasm_v128_load` khi `Addr % 4 == 0`),
  - `blk.set_value<Addr, BitWidth>(val)` (hỗ trợ trực tiếp `Vec4f` SIMD128 1 lệnh `wasm_v128_store` khi `Addr % 4 == 0`),
  - `blk.add_value<Addr>(delta)` (tiến hóa vi sai trực tiếp tại chỗ bằng `wasm_f32x4_add` hoặc cộng scalar).
- **Cấm tuyệt đối** truy cập thô `.reg[...]` và `.bits.words[...]` tại tầng định luật, tầng đánh giá khung, và tầng render tiêu thụ. Vi phạm bị bắt cứng tại bước kiểm toán tĩnh (`scripts/audit_7_laws.py`, Law Q11).

---

## 2. MỤC TIÊU BĂNG THÔNG & CHỐNG PHẢN TÁC DỤNG (NON-REGRESSION CONTRACT)

Mọi thay đổi chỉ được chấp nhận khi thỏa mãn đồng thời:
1. **Không tăng số vòng duyệt nóng:** Ghi thẳng `LiveBlock` ngay trong bước tiến hóa (đặc biệt trên `eval_pure_box_varying`: 1 lệnh `fb.set_value<fb_reg::X0>(bx4)`), kết hợp chốt 1-byte tại Cacheline 1 (`hasBakeDirty_` / `hasRenderDirty_`) giúp `visual64_unified_bypass` giảm từ `38.6 ns` (mốc `08_final_convergence` trước khi ghi thẳng `LiveBlock`) xuống **`32.4 ns/frame`** (`-16.1%`, so với mốc tiền-UBO `2026-12-08` là `24.1 ns`), đồng thời `master_1x` đạt **`990.1 ns/frame`** và tải sản xuất 4,096 vật thể tăng từ `5,563` lên **`6,948 FPS CPU` (`+24.9%`)**.
2. **Cắt giảm băng thông RAM khi tua & tải lớn:** Trên kịch bản 4,096 vật thể (`diff4096`: 4,028 tĩnh + 64 keyframe + 4 background bán trong suốt), xóa bỏ hoàn toàn `invalidate_history()` / `quadStream.reset()` trên đường seek sản xuất (`shared.cpp`, `renderer.cpp`), số slot phải tính toán lại chỉ bằng $O(|E^+ \cap \text{dyn}| + |P \cap \text{ramping}|)$ thay vì $O(|A(t_1)|)$.
3. **100% tương thích bit-exact:** Toàn bộ 6 digest legacy (`empty`, `small`, `sparse64`, `dense64`, `seek64`, `dense256`) và 3 thế chuẩn `master_1x/4x/16x` khớp bit-exact, `483/483` `audit`, `441/441` `math_bench`, `6/6` `tests/*.cjs`, 0 vi phạm `audit_7_laws.py` (Q1–Q11) và `audit_math_kernels.py` (23/23 kernels).

---

## 3. KẾT QUẢ KIỂM CHỨNG THỰC ĐO (VERIFIED MEASUREMENTS)

| Cổng kiểm chứng | Công cụ | Kết quả đo thật |
| :--- | :--- | :--- |
| Cổng 1: Static Control-Flow & 11 Laws | `audit_math_kernels.py --strict` + `audit_7_laws.py --strict --verbose` | **23/23 kernel PASS** (`0` runtime `if`, `0` loop cho cả 6 kernel `law::*`); **Q1–Q11 = 0 violations** (`engine_structs = 434/434`, `static_assert = 382`, `if_constexpr = 482`, `timeline_switches = 0`, **Q11 Strict Block Encapsulation = 0 violations** trên toàn bộ `native/`) |
| Cổng 2: Math Axiom & Differential Kernels | `run_logic.py math --label candidate` | **441 / 441 PASS (0 Failed)**; `ABI_FREEZE_HASH = 0x7AB72E2FBEAF986D`; `law::apply_media_law<Text> = 0.92 ns/op`, `law::resolve_sharp_text_bg = 1.45 ns/op`, `law::propagate_delta_trans = 1.91 ns/op`, `law::propagate_delta_affine = 2.47 ns/op`, `law::eval_affine_box = 4.43 ns/op` |
| Cổng 3: Core Audit & Frame Throughput | `run_logic.py both --label candidate` | **483 / 483 PASS (0 Failed)**; 6/6 legacy digests bit-exact (`empty 53.1ns`, `small 38.7ns`, `sparse64 112.6ns`, `dense64 199.1ns`, `seek64 268.0ns`, `dense256 341.0ns`, `visual64_unified_bypass 32.4ns`); `master_1x = 990.1 ns/frame`, `master_4x = 3,518.0 ns/frame`, `master_16x = 17,412.1 ns/frame` (**57,431 FPS CPU**); **`diff4096_play = 1,925.5 ns/frame` (519,346 FPS CPU)**, **`diff4096_seek = 59,026.6 ns/frame` (16,941 FPS CPU)** |
| Cổng 4: Production Publish & Node ABI | `build_native.py --publish` + 6/6 `tests/*.cjs` | **6 / 6 PASS**; `1,024 obj = 0.185 ms/frame (5,398 FPS CPU)`, **`4,096 obj = 0.144 ms/frame (6,948 FPS CPU)`**, Chunked 1,024 obj `maxSlice = 1.63 ms` parity 100% bit-exact |

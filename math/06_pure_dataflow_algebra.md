# TIEN DE F1-F6: DAI SO DONG CHAY DU LIEU VO DANH & TOAN HOC THUAN TUY TOAN LUONG

Tài liệu này là bản thiết kế toán học gốc và lộ trình kỹ thuật chi tiết theo từng pha để đưa **toàn bộ** lõi C++20/WASM SIMD128 (`480` struct hiện có trong `native/`, không tính `woff2/` vendor) từ kiến trúc nhiều `struct` tường minh rời rạc về **một dòng chảy dữ liệu vô danh thuần túy duy nhất** (mở rộng triệt để triết lý [`block.h`](file:///c:/Users/84352/Desktop/Video/native/property/block.h), [`mask.h`](file:///c:/Users/84352/Desktop/Video/native/core/mask.h), và [`planes.h`](file:///c:/Users/84352/Desktop/Video/native/property/planes.h)).

---

## 1. CHẨN ĐOÁN 6 ĐỨT GÃY THẬT TRONG MÃ NGUỒN HIỆN TẠI

Kết quả kiểm kê trực tiếp trên toàn bộ `native/` (`480` struct hiện hành):

| Đứt gãy | Hiện trạng thực tế trong codebase | Hệ quả làm mất toán học thuần túy |
| :--- | :--- | :--- |
| **G1. 3 kho dữ liệu song song cho cùng 1 thực thể** | 1 slot `s` đồng thời lưu ở `Scene::items[s]` (`Item`, 64B AoS), `Scene::blocks[s]` (`TextBlock = Block<24,1>`, 112B AoS), và `Scene::planes` (`css::Planes<4096>`, 22 cột `Vec4f` SoA), cộng thêm `Sparse<Surface>`, `Sparse<BoxPad>`, `CurveArena`. | Compiler phải ghi 3 lần (`put_item` + `set_slot_text_block` + `planes.sync_from_bag`); vòng lặp nóng đọc chéo từ nhiều vùng nhớ khác nhau. |
| **G2. 6 kiểu hình học cho cùng 1 nhóm Lie $\text{Aff}(3)$** | `Matrix4` (`core/mat4.h`), `Transform2D` (`effect/monoid.h`), `Affine2D` (`geom/rect.h`), `MathOp` (`timeline/effect.h`), `Proj` (`effect/registry.h`), `GlyphPlacement` (`geom/curve.h`), kèm `BoxPad`, `RenderScale`, `ZoomVal`, `ShakeVal`, `IntroState`. | 6 hàm `compose()` khác nhau, 6 kiểu tính AABB khác nhau, sinh lớp chuyển đổi keo dính giữa Group / Item / Effect / Curved Glyph. |
| **G3. 5 đại số màu / mặt nạ / gộp rời rạc** | `ColorRGBA` (`property/color.h`), `ColorOp` (`effect/monoid.h`), `ColorMatrix64B` (`core/calc.h`), `compose_grade_simd` (`planes.h`), `lerp_rgba8` (`block.h`) vs `lerp_color_rgba` (`core/calc.h` trùng lặp), và `eval_porter_duff` / `eval_mask_channel` (`box.h`). | Cùng một phép biến đổi tuyến tính / song tuyến tính trên $\mathbb{R}^4$ nhưng phân mảnh thành nhiều kiểu và hàm nội suy. |
| **G4. 7 bộ đánh giá thời gian độc lập** | `Track::eval_direct` (`block.h`), `ScopeArena::evaluate_groups` (`group.h`), `FlowArena::solve_flow` (`flow.h`), `unit::Arena::eval_units` (`unit.h`), `EffectArena::eval_kf` (`effect/arena.h`), `AudioDsp::VolEnv` (`audio/dsp.h`), `Planes::eval_time_windows_simd` (`planes.h`). | 7 kiểu track, 7 vòng lặp nội suy, 7 cơ chế báo bẩn cho cùng một đa thức Hermite/Bezier bậc 3 $y(t) = c_0 + \tau(c_1 + \tau(c_2 + \tau c_3))$. |
| **G5. 3 lượt tuần tự hóa JSON text giữa Compiler** | `source` -> `desugaredJson_` -> `outputJson` (`emitCompiledItems`) -> `JsonReader` đọc lại lần 3 ở `applyTimeline_T`, kéo theo ~27 struct tạm trong `compiler.cpp` (`SceneEntry`, `SceneGroupContext`, `SceneLayout`, `Cell`, `OutputItemSpan`, `CompiledSpan`, ...). | Phí CPU parse/format chuỗi 3 lần và tạo ra hàng chục struct trung gian không mang tính đại số. |
| **G6. 4 nhánh GPU song song & 3 hệ Effect tách biệt** | `renderer.cpp` giữ 4 đường vẽ (`Pull-Compositor` / `DirectNoPost` / `Dirty-256` / `Legacy MultiPass`); hệ effect tách làm `runtime.cpp` (3.5k), `fuse.cpp` (4.0k), `graph.cpp` (1.4k) với ~72 struct. | Nhiều luồng thực thi chồng lấn, khó khép kín thành 1 đồ thị phép toán thuần nhất. |

---

## 2. HỆ TIÊN ĐỀ TOÁN HỌC THUẦN TÚY (`F1`–`F6`)

### Tiên Đề `F1` — Không Gian Dữ Liệu Vô Danh Duy Nhất (Universal Anonymous State Space)
Mọi trạng thái trong toàn bộ hệ thống không tồn tại dưới dạng `struct` đặt tên nghiệp vụ, mà là một điểm trong tích trực tiếp của đúng **3 không gian đại số sơ cấp**:

$$\mathcal{F} \;=\; \bigl(\mathcal{B}, \; \mathcal{R}, \; \mathcal{U}, \; \mathcal{K}, \; \mathcal{G}\bigr)$$

trong đó:
- $\mathcal{B} \subseteq \mathbb{F}_2^{W \times 64}$ (`Mask<u64[W]>`): Mặt phẳng tập hợp Boole cho sự tồn tại, năng lực (capabilities), cờ bẩn (dirty), và che khuất (occlusion).
- $\mathcal{R} \subseteq (\mathbb{R}^4)^{C \times N}$ (`Tensor<Cols, N>` SoA và `Block<N, B>` AoS): Dòng thanh ghi thực căn lề 16 byte (`Vec4f` / WASM SIMD128).
- $\mathcal{U} \subseteq (\mathbb{Z}_{2^{32}})^{K \times N}$: Bảng chỉ mục quan hệ tô-pô (`parent[i] < i`), thứ tự vẽ `zRank[i]`, handle tài nguyên, lát cắt đường cong, và từ cờ đóng gói bit.
- $\mathcal{K}$ (`PolyStream`): Dòng đa thức bậc 3 phẳng (hệ số Horner `Vec4f` + địa chỉ đích `(row, col, lane)`).
- $\mathcal{G}$: Tập hữu hạn các toán tử thuần toán ánh xạ $\mathcal{F} \to \mathcal{F}$ (không chứa nhánh nghiệp vụ đoán sự tồn tại).

**Định Luật Địa Chỉ 0-Chi-Phí (Zero-Cost Coordinate Law):**
Mọi tên trường chỉ tồn tại ở tầng biên dịch dưới dạng tọa độ hằng `constexpr usize` (hoặc token zero-size `SlotCoord<Col, Lane, T>`), khóa cứng bằng `static_assert` không chồng lấn. Mã máy đầu ra chỉ thao tác trực tiếp trên địa chỉ thanh ghi `v128` và từ bit `u64`.

---

### Tiên Đề `F2` — Nguồn Sự Thật Tensor Duy Nhất (Single Storage Truth)
Hợp nhất 3 kho (`Item` + `Block` + `Planes`) thành **1 Tensor vật lý phân tầng tần suất duy nhất**:
- **Tầng Tĩnh / Bố Cục (Cold/Layout Lanes):** `TIME(start, end, trim, rate)`, `PAD(t, r, b, l)`, `MAR(t, r, b, l)`, `INSET(t, r, b, l)`, `CLAMP(minW, maxW, minH, maxH)`, `TYPO(fontSize, lineH, letterSp, wordGap)`, `RADIUS(tl, tr, br, bl)`, `BORDER(t, r, b, l)`.
- **Tầng Khung Hình (Hot 60–240 FPS Lanes):** `BOX(x, y, w, h)`, `POSE(pivotX, pivotY, rotRad, depthZ)`, `SCALE(sx, sy, skewX, skewY)`, `COLOR(r, g, b, a)`, `GRADE(bright, contrast, sat, opacity)`, `FILTER(blur, hue, gray, invert)`.
- **Tầng Thưa (0 byte khi không dùng):** `Sparse<Block<N, 1>>` cho Surface/Mask nâng cao và `CurveArena` cho `textPath`.

Hệ quả: Mỗi thực thể được ghi đúng **1 lần** ở Cold Path và đọc tuần tự SIMD128 trên 1 vùng nhớ liên tục ở Hot Path.

---

### Tiên Đề `F3` — Nhóm Biến Đổi Hình Học Duy Nhất (Unified Affine-Projective Lie Group)
Mọi phép biến đổi vị trí, xoay, tỉ lệ, nghiêng, nhóm cha-con, hiệu ứng `zoom`/`shake`/`camera`, và đặt glyph trên đường cong (`SE(2)`) đều là phần tử của **1 nhóm vị tự duy nhất**:

$$M \in GL(4, \mathbb{R}) \quad \text{(trường hợp phẳng } Z = 0 \text{ đồng nhất với } \text{Aff}(2) = (a, b, c, d, t_x, t_y)\text{)}$$

với quy tắc nhân kết hợp duy nhất trên cây tô-pô (`parent[i] < i`):

$$M_{\text{world}}[i] = M_{\text{world}}[\text{parent}[i]] \cdot M_{\text{local}}[i], \qquad \text{AABB}_{\text{world}}[i] = \text{Arvo}\bigl(M_{\text{world}}[i],\; \text{Box}[i]\bigr)$$

Xóa bỏ toàn bộ các struct hình học song trùng: `Transform2D`, `Affine2D`, `MathOp`, `BoxPad`, `RenderScale`, `GlyphPlacement`, `ZoomVal`, `ShakeVal`, `IntroState`.

---

### Tiên Đề `F4` — Toán Tử Màu & Gộp Song Tuyến Tính Duy Nhất (Unified $\mathbb{R}^4$ Color & Composition)
Mọi biến đổi màu sắc, độ mờ, phân cấp ánh sáng, mặt nạ kênh, và phép gộp Boolean Porter-Duff quy về đúng **2 phép toán tuyến tính / song tuyến tính trên `Vec4f` (`0 if`, `0 for`)**:

1. **Biến đổi đơn phần tử (Grade / Tint / ColorOp / Mask Dot):**
   $$\mathbf{c}' = \operatorname{clamp}_{[0,1]}\!\bigl(\mathbf{M}\,\mathbf{c} + \mathbf{b}\bigr), \qquad \alpha_{\text{mask}} = \alpha_{\text{base}} \cdot \operatorname{clamp}_{[0,1]}(\mathbf{w}_m \cdot \mathbf{c} + b_m)$$
2. **Gộp nhị phân (Hardware Blend / Porter-Duff / Light Sweep):**
   $$\mathbf{c}_{\text{out}} = \operatorname{clamp}_{[0,1]}\!\bigl(F_s(d_a)\,\mathbf{c}_s + F_d(s_a)\,\mathbf{c}_d\bigr)$$

Đồng bộ 1:1 giữa bảng trọng số SIMD128 CPU `kPorterDuffWeights[13][2]`, bảng phần cứng WebGL2 `kBlendFactors[13]`, và shader kéo `fuse.cpp`. Xóa `ColorRGBA`, `ColorOp`, `MaskChannelWeight`, và hàm trùng `lerp_color_rgba`.

---

### Tiên Đề `F5` — Dòng Đa Thức Thời Gian Duy Nhất (Universal Polynomial Stream $\mathcal{K}$)
Thay vì 7 bộ nội suy riêng lẻ, mọi kênh biến thiên theo thời gian (Item, Div Group, Text Span, Unit/Char, Effect Param, `textPath.startOffset`, Transition Track, Audio Volume) đều biên dịch về **1 dòng phẳng `PolyStream`**:

$$\forall k \in \mathcal{K}_{\text{active}}(t): \quad \tau_k = (t - t_{0,k})\,\Delta_k^{-1}, \qquad \mathcal{R}\bigl[\text{dst}_k\bigr] \leftarrow c_{0,k} + \tau_k\Bigl(c_{1,k} + \tau_k\bigl(c_{2,k} + \tau_k c_{3,k}\bigr)\Bigr)$$

Kết hợp với bất biến đường chân trời tĩnh (Static Horizon `[hMin, hMax]`): khi $t \in [h_{\min}, h_{\max})$ và không có phần tử liên tục, toàn bộ bước $\mathcal{K}_{\text{poly}}(t)$ bị bỏ qua trong $O(1)$ (`0` vòng lặp).

---

### Tiên Đề `F6` — Khung Hình Là Một Phép Hợp Hàm Thuần Túy (End-to-End Function Composition)
Toàn bộ luồng thực thi mỗi khung hình $t$ là **đúng 1 chuỗi hợp 5 toán tử thuần toán không nhánh đoán**:

$$\text{Frame}(t) \;=\; \Bigl(\Pi_{\text{GPU}} \;\circ\; \mathcal{C}_{\text{comp}} \;\circ\; \mathcal{M}_{\text{topo}} \;\circ\; \mathcal{K}_{\text{poly}}(t) \;\circ\; \mathcal{W}_{\text{time}}(t)\Bigr)(\mathcal{F}_0)$$

---

## 3. BIỂU ĐỒ LUỒNG DÒNG CHẢY THUẦN TÚY 1:1 (TARGET END-TO-END FLOW)

```mermaid
flowchart TD
    classDef cold fill:#1e1b4b,stroke:#818cf8,color:#e0e7ff,stroke-width:1.5px
    classDef state fill:#052e16,stroke:#22c55e,color:#bbf7d0,stroke-width:2px
    classDef op fill:#0c4a6e,stroke:#38bdf8,color:#e0f2fe,stroke-width:1.5px
    classDef sink fill:#3b0764,stroke:#c084fc,color:#f3e8ff,stroke-width:1.5px

    subgraph COLD["COLD PATH: 1-PASS DIRECT-TO-TENSOR COMPILER (0 JSON RE-SERIALIZATION)"]
        direction TD
        J0["Source JSON Bytes (Read-Only Span)"]:::cold
        J1["Factored KeyPack O(1) + Sequence/Transition Interval Algebra (E1, E3)"]:::cold
        J2["0-if CSS Box/Flex/Grid Solver (A1-A4) + SVG ArcCurve 256-LUT (B1)"]:::cold
        J3["Direct Write -> Tensor F0 (B, R, U, K) + Sparse Slabs (0 Named Temp Structs)"]:::cold
        J0 --> J1 --> J2 --> J3
    end

    subgraph STATE["SINGLE SOURCE OF TRUTH: ANONYMOUS TENSOR STATE F"]
        F0["B: Mask Bitboards | R: Vec4f Tensor & Block<N,B> | U: Topo parent[i]<i & Handles | K: PolyStream"]:::state
    end

    subgraph HOT["HOT PATH: FRAME(t) = Pi_GPU o C_comp o M_topo o K_poly(t) o W_time(t)"]
        direction TD
        O1["W_time(t): 1 SIMD Window Pass -> liveBB = (start <= t < end)"]:::op
        O2["K_poly(t): Static Horizon O(1) Gate -> 1 SIMD Horner Pass over active PolyStream"]:::op
        O3["M_topo: 1 Top-Down Pass (parent<i) -> Matrix4 World + Arvo AABB + Grade Mul + Zobrist XOR"]:::op
        O4["L0/L1 Zobrist Breaker Skip (Exact Hash Hit -> 0 GPU Redraw)"]:::state
        O5["C_comp: Tile Occlusion Bitboard (drawBB = liveBB & ~occBB) + Linear/Bilinear Blend Law (E2/C3)"]:::op
        O6["Pi_GPU: Zero-Copy Vec4f* VBO Stream + Minimal IsolatedRt/PostFx DAG -> WebGL2 Present"]:::sink
        O1 --> O2 --> O3 --> O4
        O4 -- "hit (0 draw)" --> O6
        O4 -- "miss" --> O5 --> O6
    end

    J3 --> F0 --> O1
```

---

## 4. LỘ TRÌNH THỰC THI 6 PHA (MỖI PHA ĐỘC LẬP, 100% XANH AUDIT + BENCH + TESTS)

Mọi pha đều tuân thủ hợp đồng: sau khi kết thúc pha phải đạt **`audit_math_kernels.py --strict` = 0**, **`audit_7_laws.py --strict` = 0**, **`math_bench` = 100% PASS**, **`audit.cpp` = 481/481 PASS**, **`tests/*.cjs` = 6/6 PASS**, không làm tụt tốc độ nền, và giảm rõ rệt số `struct` + LOC.

### Pha 1 — Hợp Nhất Toán Học & Hình Học Sơ Cấp (Mục tiêu: `-18` struct, `0` rủi ro ABI)
- **Phạm vi:** `native/property/box.h`, `native/property/color.h`, `native/core/calc.h`, `native/geom/rect.h`, `native/geom/curve.h`, `native/effect/monoid.h`, `native/effect/fxmath.h`.
- **Hành động cụ thể:**
  1. Xóa `BoxPad`, `AxisMarginResult`, `ResolvedTextBoxes`, `MaskChannelWeight` trong `box.h` -> thay bằng `Vec4f` (`using Pad = Vec4f`), `MultiArray<double, 2>`, `MultiArray<Vec4f, 2>`, `Vec4f[5][2]`.
  2. Xóa `ColorRGBA` (`property/color.h`) và `lerp_color_rgba` trùng lặp (`core/calc.h`) -> 1 hàm thuần toán trên `Vec4f` + `lerp_rgba8` (`block.h`).
  3. Xóa `GlyphPlacement` (`curve.h`) -> `MultiArray<Vec4f, 2>` (`[0]={quadX, quadY, quadW, quadH}`, `[1]={pivotX, pivotY, rotRad, visMask}`).
  4. Hợp nhất `Transform2D`, `Affine2D`, `RenderScale`, `ColorOp`, `ZoomVal`, `ShakeVal`, `IntroState` thành `Vec4f` / `Matrix4` / `MultiArray<Vec4f, 2>` (chỉ còn đúng 1 phép `compose` trên `Matrix4` + 1 phép affine màu trên `Vec4f`).
- **Tiêu chí nghiệm thu:** `git diff` giảm $\ge 15$ struct; toàn bộ 12 kernel giữ nguyên `0 if, 0 for`; `345/345` + `481/481` + `6/6` PASS.

### Pha 2 — Hợp Nhất Dòng Chảy Thực Thi Nóng Thành 1 Template `Tensor<Vec4Cols, U32Cols>` (Mục tiêu: `-20` struct)
- **Phạm vi:** `native/core/tensor.h` (1 template vô danh tổng quát mới thay thế ~20 struct SoA/AoS nóng), `native/timeline/pose.h`, `native/timeline/group.h`, `native/text/flow.h`, `native/core/unit.h`, `native/render/command.h`, `native/timeline/runtime/runtime.h`.
- **Hành động cụ thể:**
  1. Dựng đúng 1 template `Tensor<Vec4Cols, U32Cols>` căn lề 64B, hỗ trợ truy cập cột `vec4<Col>(i)` và `u32<Col>(i)` bằng tọa độ `constexpr usize` + phép SIMD128 hàng loạt (`mul_col`, `add_col`, `zobrist_fold`).
  2. Chuyển `QuadPlanes`, `GroupEval`, `SpanEval`, `unit::Dyn`, `FrameItem`, `FlowGlyph`, `GlyphQuad` sang lát cắt `using` trên `Tensor` / `Block<N, 1>`.
  3. Hợp nhất `evaluate_groups` và `Pose` thành 1 pass tô-pô top-down duy nhất (`M_topo`) dùng chung `Matrix4::compose` & `Arvo AABB`.
- **Tiêu chí nghiệm thu:** Tốc độ `frame_logic.cpp` và `4,096 obj` giữ nguyên hoặc nhanh hơn; `481/481` + `6/6` PASS.

### Pha 3 — Hợp Nhất 3 Kho Thực Thể (`Item` + `Block` + `Planes`) Thành 1 SSOT Tensor (Mục tiêu: `-15` struct, giảm ~30% bộ nhớ nóng)
- **Phạm vi:** `native/timeline/scene.h`, `native/property/planes.h`, `native/timeline/position.h`, `native/timeline/bake.h`, `native/render/spec.h`, `native/timeline/group.h`.
- **Hành động cụ thể:**
  1. Loại bỏ lưu trữ trùng lặp giữa `Item`, `Block`, và `css::Planes`: `Scene` giữ 1 `Tensor` chính (Static/Layout/Frame columns) + `Sparse<Block<N, 1>>` cho thuộc tính thưa (`Surface`, `Spec`, `Curve`).
  2. Chuyển `GroupDesc`, `Spec`, `RenderPass`, `BloomOp`, `UniformJob`, `DynFxJob`, `FxComp` thành `using` trên các bậc `Block<N, B>` có sẵn của `block.h`.
  3. Giữ nguyên 100% lớp cầu ABI WASM (`wasm.cpp`) đọc thẳng từ con trỏ cột của Tensor (zero-copy!).
- **Tiêu chí nghiệm thu:** Giảm mạnh thời gian `compile` 1,024 / 4,096 vật thể và tăng hit rate L1D/L2; `481/481` + `6/6` PASS.

### Pha 4 — Hợp Nhất 7 Bộ Đánh Giá Thời Gian Về 1 `PolyStream` Duy Nhất (Mục tiêu: `-12` struct, `-1,500+` LOC)
- **Phạm vi:** `native/property/block.h`, `native/timeline/position.h`, `native/timeline/group.h`, `native/text/flow.h`, `native/core/unit.h`, `native/effect/arena.h`, `native/audio/dsp.h`.
- **Hành động cụ thể:**
  1. Tổng quát hóa `Horner` + `Track` thành 1 dòng phẳng `PolyStream` lưu hệ số bậc 3 `Vec4f` và tọa độ đích `(row, col, lane)`.
  2. Chuyển keyframe của Item, Div Group (`GroupAnimTrack`), Text Span (`HornerCache`), Effect Params (`EffectArena::eval_kf`), và Audio Volume (`VolEnv`) về cùng 1 nhân `PolyStream::eval_simd(t)`!
- **Tiêu chí nghiệm thu:** Chỉ còn đúng 1 vòng đánh giá đa thức thời gian cho toàn hệ thống; `481/481` + `345/345` + `6/6` PASS.

### Pha 5 — Hợp Nhất Cold Path Compiler & Bỏ Vòng Lặp Tuần Tự Hóa JSON Text (Mục tiêu: `-30` struct, tăng tốc compile `2x`)
- **Phạm vi:** `native/timeline/project/compiler.cpp`, `native/app/manager.cpp`, `native/effect/registry.h`.
- **Hành động cụ thể:**
  1. Chuyển toàn bộ ~25 struct tạm trong `compiler.cpp` (`SceneEntry`, `SceneGroupContext`, `SceneLayout`, `Cell`, `OutputItemSpan`, `CompiledSpan`, `FieldSpan`, `GroupTimeWindow`, `ParsedTrackPointMeta`, `FilterStep`, ...) thành `using` của `Block<N, 1>`.
  2. Tách biên dịch lõi sang **1-Pass Direct-to-Tensor**: ghi thẳng vào `Scene` Tensor + `PolyStream` không đi qua chuỗi `outputJson` trung gian (chỉ sinh JSON theo yêu cầu khi JS debug/export cần, giữ nguyên ABI contract!).
- **Tiêu chí nghiệm thu:** Compile 4,096 vật thể giảm từ `~180ms` xuống `< 90ms`; `481/481` + `6/6` PASS.

### Pha 6 — Hợp Nhất Đường Vẽ GPU & Khóa Luật Kiểm Toán Tự Động (Mục tiêu: `-40` struct, khóa vĩnh viễn không tái phình)
- **Phạm vi:** `native/render/renderer.cpp`, `native/effect/fuse.cpp`, `native/effect/graph.cpp`, `native/timeline/runtime/runtime.cpp`, `scripts/audit_7_laws.py`, `SYSTEM_FLOW_1TO1.md`.
- **Hành động cụ thể:**
  1. Thu gọn 4 nhánh GPU trong `renderer.cpp` về 1 đồ thị pass tuyến tính thuần nhất (0-FBO trực tiếp khi `isoBB == 0`, tự động mở RT tối thiểu chỉ cho bit đang bật trong `isoBB`).
  2. Bổ sung luật **Q8 (Anonymous Dataflow Enforcement)** vào `scripts/audit_7_laws.py`: chặn mọi PR/commit thêm mới `struct` túi trường dữ liệu tường minh, bắt buộc dùng `using` trên `Block<N, B>`, `Tensor<...>`, `Vec4f`, `Matrix4`, hoặc `MultiArray`.
  3. Cập nhật lại toàn bộ biểu đồ 1:1 trong [`SYSTEM_FLOW_1TO1.md`](file:///c:/Users/84352/Desktop/Video/SYSTEM_FLOW_1TO1.md) và [`COMPLIANCE_GUARANTEE.md`](file:///c:/Users/84352/Desktop/Video/math/COMPLIANCE_GUARANTEE.md).

---

## 5. RÀNG BUỘC AN TOÀN & BẤT BIẾN KIẾN TRÚC

1. **Không bao giờ đánh đổi độ phân giải hay kịch bản hiệu ứng** (Rule 8 trong `GEMINI.md`).
2. **Không bao giờ dùng fallback hay nuốt lỗi** (Q1, Q4, Q5): mọi địa chỉ thanh ghi kiểm chứng 100% tại compile-time bằng `static_assert`.
3. **Mọi pha đều hoàn tất với bộ 5 cổng xanh tuyệt đối:** `audit_math_kernels.py --strict`, `audit_7_laws.py --strict`, `math_bench`, `audit.cpp` (481/481), và 6/6 `tests/*.cjs` trên `js/stockcut.wasm`.

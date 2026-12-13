# TIÊN ĐỀ 03: HÌNH HỌC ĐỒNG NHẤT $\mathbb{P}^3$, MONOID `Matrix4` & ĐẠI SỐ KÊNH KHÔNG NHÁNH

Tài liệu này cung cấp nền tảng đại số cho **Unified Pure-Math Geometry Pipeline** ([`KIEN_TRUC_UNIFIED_GEOMETRY_PIPELINE_MASTER.md`](file:///c:/Users/84352/Desktop/Video/KIEN_TRUC_UNIFIED_GEOMETRY_PIPELINE_MASTER.md)), thống nhất 2D (đa tạp phẳng $Z = 0$) và không gian 3D trong cùng hệ tọa độ xạ ảnh đồng nhất $\mathbb{P}^3$.

---

## 1. Hệ Tiên Đề Toán Học

### Tiên Đề C1 — Nhóm Monoid Biến Đổi Không Gian $(PGL(4, \mathbb{R}), \circ, I_4)$
Cấu trúc `Matrix4` (64 bytes, `alignas(64)` — vừa khít 1 dòng L1 Cache và 4 thanh ghi `v128_t`) thỏa mãn các tiên đề Monoid:
1. **Phần tử đơn vị:** $I_4 \circ M = M \circ I_4 = M$.
2. **Tính kết hợp:** $(A \circ B) \circ C = A \circ (B \circ C)$ cho phép gộp toàn bộ cây `div` lồng nhau bất kỳ độ sâu, phép biến đổi cục bộ TRS $(T \cdot R_z R_y R_x \cdot S)$, và phép chiếu Camera $(P_{\text{cam}} \cdot V_{\text{cam}})$ thành **1 ma trận 64B duy nhất**.
3. **Suy biến 2D $Z = 0$ chính xác từng bit:**
   Với đối tượng 2D có tâm xoay $(p_x, p_y)$, góc $\theta_z$, co giãn $(s_x, s_y)$ và tịnh tiến $(t_x, t_y)$:
   $$M_{2D \hookrightarrow 3D} = T(p_x + t_x, p_y + t_y, 0)\; R_z(\theta_z)\; S(s_x, s_y, 1)\; T(-p_x, -p_y, 0)$$
   Mọi điểm $(x, y, 0, 1)^T$ biến đổi dưới $M_{2D \hookrightarrow 3D}$ cho kết quả đồng nhất tuyệt đối với công thức xoay 2D phẳng, đồng thời sẵn sàng nhận `rotateX`, `rotateY`, `translateZ`, và `perspective` mà không thay đổi đường ống.
4. **Phép Chiếu Xuyên Tâm / Song Song Là Phần Tử Của $PGL(4, \mathbb{R})$:**
   Quy luật vật lý của `projection.zip`: $\mathbf{P}' = \mathbf{C} + k(\mathbf{P} - \mathbf{C}) + \boldsymbol{\Delta}$ với $k = \frac{A+B}{A}$ chính là phép biến đổi đồng nhất:
   $$M_{\text{proj}}(C_x, C_y, k, \Delta_x, \Delta_y) = \begin{pmatrix} k & 0 & 0 & (1 - k) C_x + \Delta_x \\ 0 & k & 0 & (1 - k) C_y + \Delta_y \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix}$$
   **Kết quả:** Phép chiếu bề mặt và bóng đổ phẳng gộp thẳng vào `Matrix4` với 0 FBO trung gian khi không có blur.

---

### Tiên Đề C2 — Chiếu Hộp Giới Hạn 3D Vào Bitboard Không Gian Radix-64 (Arvo Affine-Interval)
Cho Local AABB $[\mathbf{b}_{\min}, \mathbf{b}_{\max}] \subset \mathbb{R}^3$ (với 2D: $b_{\min, z} = b_{\max, z} = 0$) và ma trận chiếu $M_{\text{clip}} = P_{\text{cam}} V_{\text{cam}} M_{\text{world}}$.

Với ma trận affine ($M_{3,0} = M_{3,1} = M_{3,2} = 0, M_{3,3} = 1$), tâm $\mathbf{c} = \frac{1}{2}(\mathbf{b}_{\min} + \mathbf{b}_{\max})$ và nửa độ rộng $\mathbf{e} = \frac{1}{2}(\mathbf{b}_{\max} - \mathbf{b}_{\min})$ chiếu thẳng sang hộp bao màn hình trong **0 vòng lặp, 0 lệnh `if`** bằng tích trị tuyệt đối hàng (Arvo 1990):
$$\mathbf{c}' = M_{0..2, 0..2}\, \mathbf{c} + \mathbf{t}, \qquad \mathbf{e}' = |M_{0..2, 0..2}|\, \mathbf{e}$$
$$\text{AABB}_{\text{screen}} = [\mathbf{c}' - \mathbf{e}',\; \mathbf{c}' + \mathbf{e}'] \;\xrightarrow{\;\text{1-IMUL}\;}\; \text{Spatial}\langle 64 \rangle$$

Với ma trận phối cảnh tổng quát ($w$ biến thiên), chiếu 8 đỉnh hộp qua phép cắt gần $w \ge w_{\text{near}} > 0$ (xử lý 4 đỉnh / lượt trên SIMD128) thu được hộp bao màn hình bảo thủ và khoảng chiều sâu $[z_{\min}^{\text{ndc}}, z_{\max}^{\text{ndc}}]$ để cấp thẳng cho `Spatial<64>`, `FrameDirty` và `TileZBarrier`.

---

### Tiên Đề C3 — Đại Số Kênh Mặt Nạ Không Rẽ Nhánh (Channel-First Masking)
Mọi nguồn mặt nạ 4 kênh $\mathbf{m} = (R, G, B, A) \in [0, 1]^4$ (từ SDF, Gradient, Raster Texture, hoặc FBO Sub-graph khác) kết hợp với độ mờ gốc $\alpha_{\text{base}}$ bằng một tích vô hướng duy nhất với cặp trọng số tĩnh $(\mathbf{w}, b) \in \mathbb{R}^4 \times \mathbb{R}$:
$$\alpha_{\text{out}} = \alpha_{\text{base}} \cdot \text{clamp}\bigl(\langle \mathbf{m}, \mathbf{w} \rangle + b,\; 0,\; 1\bigr)$$
- `None` (Identity): $\mathbf{w} = (0,0,0,0), b = 1$.
- `Alpha`: $\mathbf{w} = (0,0,0,1), b = 0$.
- `InvAlpha`: $\mathbf{w} = (0,0,0,-1), b = 1$.
- `Luminance` (Rec.709): $\mathbf{w} = (0.2126, 0.7152, 0.0722, 0), b = 0$.
- `InvLuminance`: $\mathbf{w} = (-0.2126, -0.7152, -0.0722, 0), b = 1$.

**Độ phức tạp & Ràng buộc Nhánh:** **0 lệnh `if` runtime**, **0 vòng lặp `for`**, 1 lệnh `dot` + `fma` duy nhất trên cả CPU SIMD128 lẫn GPU ALU.

---

## 2. Tự Đối Chiếu Điểm Nghẽn -> Tái Thiết Kế Triệt Tiêu

| Điểm nghẽn cũ | Vi phạm Tiên đề | Tái thiết kế Triệt tiêu |
| :--- | :--- | :--- |
| `Matrix4::mul` (`native/core/mat4.cpp:50-59`) phải `transpose(m2)` rồi chạy 16 lần `vec4_dot_fast` (mỗi lần 2 shuffle + 2 add), thiếu `rotation_x`, `rotation_y`, `from_trs`, `planar_projection`, `project_aabb`. | Vi phạm C1 & C2 | Viết lại `Matrix4::compose` bằng phép nhân cột tuyến tính SIMD128 (`splat` + `mul` + `add`: 16 `mul` + 12 `add`, **0 transpose, 0 horizontal shuffle**), bổ sung đầy đủ toán tử $SE(3)/PGL(4)$ và Arvo AABB projection. |
| `kCssSurfaceSdfFS` rẽ nhánh `if (mMode == 2)` để chọn Alpha vs Luminance. | Vi phạm C3 | Chuẩn hóa bảng trọng số tĩnh `kMaskChannelWeights[5]` (5 x 16B) cho phép đánh giá bằng tích vô hướng 0 nhánh. |

# TIÊN ĐỀ 02: HÌNH HỌC VI PHÂN & ĐỘ DÀI CUNG CHO VĂN BẢN UỐN CONG TÙY Ý (`TextPath`)

Tài liệu này xác lập cơ sở toán học cho cơ chế **văn bản uốn cong theo đường cong SVG bất kỳ** (ví dụ vòng tròn `<path d="M 250,250 m 250,0 a -250,250 0 1,0 -500,0 a -250,250 0 1,0 500,0">`, đường sóng, trái tim, Bezier bậc 2/3, đa giác mở/đóng) chạy trực tiếp trên **Instanced WebGL2 VBO Batcher (`render::Batch`)** mà không cần rasterize FBO phụ.

---

## 1. Hệ Tiên Đề Toán Học

### Tiên Đề B1 — Tái Tham Số Hóa Theo Độ Dài Cung Chính Tắc (Canonical Arc-Length LUT)
Cho đường cong phân đoạn trơn $\Gamma: [0, 1] \to \mathbb{R}^2$ sinh bởi chuỗi lệnh SVG 20 toán tử chuẩn W3C (`M/m, L/l, H/h, V/v, C/c, S/s, Q/q, T/t, A/a, Z/z`, với quy ước cung elip lấy $|r_x|, |r_y|$ theo W3C SVG 2 §9.5.1).

1. **Làm phẳng bảo toàn độ chính xác (Cold Path — 1 lần duy nhất khi nạp project):**
   Đường cong $\Gamma$ được xấp xỉ bởi đường gấp khúc $\mathbf{q}_0, \mathbf{q}_1, \dots, \mathbf{q}_M$ với sai số dây cung $\varepsilon < 0.25\text{ px}$ và hàm độ dài tích lũy đơn điệu tăng:
   $$\ell_0 = 0, \qquad \ell_k = \sum_{j=1}^{k} \|\mathbf{q}_j - \mathbf{q}_{j-1}\|_2, \qquad L = \ell_M > 0$$
2. **Tái lấy mẫu đều theo độ dài cung (Uniform Arc-Length Resampling):**
   Chia đều $[0, L]$ thành $N = 2^K$ khoảng ($K = 8 \implies N = 256$, bảng mẫu gồm $N + 1$ điểm hoặc $N$ điểm tuần hoàn, kích thước đúng $256 \times 16\text{ B} = 4\text{ KiB}$ nằm trọn trong L1 Data Cache). Tại mỗi mốc đều $s_m = \frac{m}{N} L$:
   $$E[m] = \bigl(\gamma_x(s_m),\; \gamma_y(s_m),\; T_x(s_m),\; T_y(s_m)\bigr) \in \mathbb{R}^4, \qquad \|\mathbf{T}(s_m)\|_2 = 1$$
   Với tiếp tuyến đơn vị trung bình trọng số góc tại đỉnh để đảm bảo tính liên tục $C^1$ cục bộ (không giật góc quay glyph tại ranh giới đoạn).

---

### Tiên Đề B2 — Lấy Mẫu $O(1)$ Không Nhánh & Không Vòng Lặp Trên Đường Nóng
Với bước nghịch đảo nướng sẵn ở Cold Path $\text{invStep} = \frac{N}{L}$, để truy xuất vị trí và tiếp tuyến tại bất kỳ độ dài cung $s \in \mathbb{R}$ nào:

$$u = s \cdot \text{invStep}$$
- **Chế độ Đóng / Tuần hoàn (`wrap = 1`, mặt nạ 32-bit $M_{\text{wrap}} = \text{0xFFFFFFFF}$):**
  $$k_0 = \lfloor u \rfloor \mathbin{\&} (N - 1), \qquad k_1 = (k_0 + 1) \mathbin{\&} (N - 1), \qquad f_{\text{wrap}} = u - \lfloor u \rfloor$$
- **Chế độ Hở / Kẹp biên (`wrap = 0`, mặt nạ $M_{\text{wrap}} = 0$):**
  $$u_c = \text{clamp}(u,\; 0,\; N - 1 - 10^{-5}), \qquad k_0^{\text{open}} = \lfloor u_c \rfloor, \qquad k_1^{\text{open}} = k_0^{\text{open}} + 1, \qquad f_{\text{open}} = u_c - k_0^{\text{open}}$$
- **Hợp nhất Không Rẽ Nhánh (Bitwise Selection):**
  $$i_0 = (k_0 \mathbin{\&} M_{\text{wrap}}) \mid (k_0^{\text{open}} \mathbin{\&} \sim M_{\text{wrap}}), \qquad i_1 = (k_1 \mathbin{\&} M_{\text{wrap}}) \mid (k_1^{\text{open}} \mathbin{\&} \sim M_{\text{wrap}})$$
  $$f = \text{mix}(f_{\text{open}},\; f_{\text{wrap}},\; w_{\text{wrap}})$$
- **Nội suy Vector SIMD128 (`wasm_f32x4`):**
  $$\mathbf{v}(s) = (1 - f)\, E[i_0] + f\, E[i_1] = E[i_0] + f\,(E[i_1] - E[i_0])$$
  $$\hat{\mathbf{T}}(s) = \frac{(v_2, v_3)}{\sqrt{v_2^2 + v_3^2 + \epsilon}}, \qquad \hat{\mathbf{N}}(s) = (-\hat{T}_y(s),\; \hat{T}_x(s))$$
- **Mặt nạ Hiển thị Không Rẽ Nhánh (Open-Path Visibility Gate):**
  $$\nu(s) = \max\bigl(w_{\text{wrap}},\; \mathbb{I}[s \ge 0] \cdot \mathbb{I}[s \le L]\bigr) \in \{0, 1\}$$

**Độ phức tạp & Ràng buộc Nhánh:** $O(1)$ cho mỗi glyph, **0 lệnh `if` runtime**, **0 vòng lặp `for`/`while`**.

---

### Tiên Đề B3 — Khung Frenet-Serret & Phép Hợp Nhất $SE(2)$ Cho Từng Glyph
Cho mỗi glyph $i$ đã qua HarfBuzz shaping (bảo toàn 100% kerning, ligatures và dấu tiếng Việt) nằm trên dòng $l$ có chiều rộng $W_l$, tâm ngang trên dòng $x_{\text{mid}, i} = x_i + 0.5\,w_i$, độ lệch pháp tuyến so với baseline $y_{\perp, i} = (y_{\text{top}, i} + 0.5\,h_i) - y_{\text{base}, l}$ (hệ tọa độ màn hình $Y$ hướng xuống), độ lệch khởi đầu $s_0$ (`startOffset`, hỗ trợ `%` theo $L$ hoặc `px` và hỗ trợ keyframe 60 FPS), hệ số căn lề `text-anchor` $\lambda \in \{0, 0.5, 1\}$, và hệ số chiều $\sigma \in \{+1, -1\}$ (`side`/`reverse`):

1. **Tọa độ Độ dài Cung của Glyph $i$:**
   $$s_i = s_0 + \sigma \cdot \bigl(x_{\text{mid}, i} - \lambda W_l\bigr)$$
2. **Đặt Tâm Glyph trên Khung Frenet-Serret (Độ lệch dòng đa dòng + `baselineOffset`):**
   $$\mathbf{C}_{\text{local}, i} = \gamma(s_i) + \bigl(\sigma \cdot y_{\perp, i} + d_{\text{base}} + l \cdot H_{\text{line}}\bigr) \cdot \hat{\mathbf{N}}(s_i)$$
   $$\theta_{\text{local}, i} = \operatorname{atan2}\bigl(\sigma\,\hat{T}_y(s_i),\; \sigma\,\hat{T}_x(s_i)\bigr)$$
3. **Ánh xạ Khung Chiếu `viewBox` -> Hộp Biên Text (Affine Co giãn Đồng đều / Vừa khít):**
   $$\mathbf{C}_{\text{stage}, i} = \mathbf{O}_{\text{box}} + S_{\text{vb}} \odot (\mathbf{C}_{\text{local}, i} - \mathbf{V}_{\min})$$
4. **Hợp nhất Monoid Nhóm Phép Biến Đổi Cứng $SE(2)$ với Xoay Khung Cha $(\mathbf{P}_{\text{item}}, \theta_{\text{item}})$:**
   $$\mathbf{C}_{\text{world}, i} = R(\theta_{\text{item}})(\mathbf{C}_{\text{stage}, i} - \mathbf{P}_{\text{item}}) + \mathbf{P}_{\text{item}}, \qquad \theta_{\text{world}, i} = \theta_{\text{item}} + \theta_{\text{local}, i}$$
   Đẩy trực tiếp hình chữ nhật $(\mathbf{C}_{\text{world}, i} - \frac{1}{2}(w_i, h_i),\; w_i, h_i,\; \mathbf{C}_{\text{world}, i},\; \theta_{\text{world}, i})$ vào `render::Batch` (`push_batch_quad`)!

---

## 2. Tự Đối Chiếu Điểm Nghẽn -> Tái Thiết Kế Triệt Tiêu

| Điểm nghẽn Truyền thống | Vi phạm Tiên đề | Tái thiết kế Triệt tiêu |
| :--- | :--- | :--- |
| Tìm nhị phân `O(log M)` trong bảng polyline độ dài không đều trên mỗi glyph, gây rẽ nhánh vòng lặp `while` và lệch dự đoán nhánh. | Vi phạm B1 & B2 | Nướng 1 lần thành bảng LUT đều 256 mẫu `ArcCurve::lut_` (4 KiB L1); lấy mẫu bằng đúng 1 phép nhân `s * invStep` + SIMD `f32x4` lerp: **0 `if`, 0 `for`**. |
| Rasterize chữ cong qua SVG/Canvas 2D hoặc cấp phát FBO riêng rồi bẻ cong texture (mờ pixel khi phóng to, tốn VRAM). | Vi phạm B3 & Quy tắc 8 `GEMINI.md` | Đặt từng glyph HarfBuzz vector theo khung Frenet-Serret và hợp nhất $SE(2)$ thẳng vào `render::Batch`: **100% độ sắc nét gốc, 0 FBO phụ, 1 draw call instanced**. |
| Kiểm tra `if (hasCurve)` bên trong vòng lặp từng glyph làm chậm văn bản thẳng thông thường. | Vi phạm Tiên đề Thực thi Theo Sự tồn tại (Tiên đề 04) | Tách biệt hoàn toàn bằng `CurveArena::activeBB` (Lazy 0B nếu không có chữ cong): văn bản thẳng chạy luồng gốc không chạm 1 byte nào của `CurveArena`; văn bản cong chạy thẳng `emit_curved_text_glyphs`. |

# TIEN DE TOAN HOC 05: DAI SO THUOC TINH TACH ROI, GOP VAT THE PORTER-DUFF & CHUYEN CANH GIAO DIEM

Tài liệu này xác lập 3 tiên đề toán học mới (`E1`, `E2`, `E3`) bổ sung trực tiếp vào hệ tiên đề `math/01..04`, bảo đảm mọi cơ chế mở rộng đều đạt **0-if / 0-for** trên đường nóng (Hot Path), **1 Nguồn Sự Thật Duy Nhất (SSOT)**, và **0 nợ kỹ thuật / 0 cấu trúc trùng lặp**.

---

## TIÊN ĐỀ E1 — ĐẠI SỐ TÍCH THUỘC TÍNH RỜI RẠC (`Root × Axis/LaneMask`)

### 1. Điểm nghẽn cũ (Bùng nổ tích Descartes)
Nếu mỗi tổ hợp $(\text{Thuộc tính gốc}, \text{Hướng})$ là một `prop::Key` riêng, không gian enum phình theo $O(|R| \times |A|)$:
`padding-{top,right,bottom,left,x,y,t,r,b,l,inline,block}` sinh ra 12 enum rời rạc cho cùng một `Vec4f` trong `css::Planes`.

### 2. Công thức phân tách đại số
Mọi tên thuộc tính mang tính hướng được phân tích **1 lần duy nhất tại Cold Path** thành tích trực tiếp:
$$\Phi(\text{name}) = (\text{RootFamily}, \; M \in \{0, 1\}^4)$$
trong đó mặt nạ hướng $M = (m_0, m_1, m_2, m_3)$ chọn tập con các làn vật lý (Top/Row/X/TL = bit 0, Right/Col/Y/TR = bit 1, Bottom/BR = bit 2, Left/BL = bit 3):

| Hậu tố hướng (`Axis`) | Ngữ nghĩa Box 4-cạnh | Ngữ nghĩa 2-trục (`gap`/`scale`/`translate`/`skew`/`overflow`) | Ngữ nghĩa 4-góc (`radius`) | Mặt nạ 4-bit $M$ |
| :--- | :--- | :--- | :--- | :---: |
| *(không có)* | T, R, B, L | X, Y | TL, TR, BR, BL | `0b1111` / `0b0011` |
| `-top` / `-t` | Top | — | — | `0b0001` |
| `-right` / `-r` | Right | — | — | `0b0010` |
| `-bottom` / `-b` | Bottom | — | — | `0b0100` |
| `-left` / `-l` | Left | — | — | `0b1000` |
| `-x` / `-inline` | Left + Right | Trục X (`lane 0`) | — | `0b1010` (Box) / `0b0001` (2D) |
| `-y` / `-block` | Top + Bottom | Trục Y (`lane 1`) | — | `0b0101` (Box) / `0b0010` (2D) |
| `-inline-start` / `-start` | Left | Start (`lane 0`) | — | `0b1000` (Box) / `0b0001` (2D) |
| `-inline-end` / `-end` | Right | End (`lane 1`) | — | `0b0010` |
| `-block-start` | Top | — | — | `0b0001` |
| `-block-end` | Bottom | — | — | `0b0100` |
| `-tl` / `-top-left` | — | — | TL | `0b0001` |
| `-tr` / `-top-right` | — | — | TR | `0b0010` |
| `-br` / `-bottom-right` | — | — | BR | `0b0100` |
| `-bl` / `-bottom-left` | — | — | BL | `0b1000` |

### 3. Bất biến bảo toàn CSS Cascade
- Mỗi làn vật lý $i \in \{0,1,2,3\}$ trỏ trực tiếp tới 1 `prop::Key` gốc sẵn có (SSOT trong `prop::Bag`, không tạo bản sao cấu trúc lưu trữ!).
- Khi tách 2 token trên trục cặp (`-x`/`-y`/`-inline`/`-block` như `padding-x: 10px 20px`), hàm bảo toàn độ sâu ngoặc đơn (`box::split_css_shorthand_tokens`) phân phối token 0 vào làn đầu, token 1 (hoặc token 0 nếu chỉ có 1 token) vào làn thứ hai, giữ nguyên tuyệt đối thứ tự ưu tiên `!important` và thứ tự khai báo (`make_prec_key`).
- **Hiệu quả:** Hỗ trợ toàn bộ biến thể hướng (`padding-x/y/t/r/b/l`, `margin-x/y/t/r/b/l`, `inset-x/y/t/r/b/l`, `border-x/y/t/r/b/l`, `border-width-x/y/t/r/b/l`, `radius-tl/tr/br/bl`, `gap-x/y`, `scale-x/y`, `translate-x/y`, `skew-x/y`, `overflow-x/y`, `grid-column/row-start/end`) với **0 enum mới** (thậm chí xóa bỏ 6 enum thừa `PROP_*_INLINE/BLOCK` và bảng `PairRule` cũ!).

---

## TIÊN ĐỀ E2 — ĐẠI SỐ GỘP VẬT THỂ BOOLEAN / PORTER-DUFF (0-IF HARDWARE BLEND)

### 1. Mô hình toán học trên màu Premultiplied RGBA
Cho lớp tích lũy bên dưới $A = (C_A, \alpha_A)$ và lớp tác động $B = (C_B, \alpha_B)$ với $C = c \cdot \alpha \in [0, 1]^3$.
Toán tử gộp $\mathcal{B}_m(A, B)$ là tổ hợp tuyến tính song tuyến của cặp hệ số $(F_s, F_d)$:
$$C_{\text{out}} = F_s^{\text{rgb}}(\alpha_A, \alpha_B) \cdot C_B + F_d^{\text{rgb}}(\alpha_A, \alpha_B) \cdot C_A$$
$$\alpha_{\text{out}} = F_s^{\alpha}(\alpha_A, \alpha_B) \cdot \alpha_B + F_d^{\alpha}(\alpha_A, \alpha_B) \cdot \alpha_A$$

### 2. Bảng SSOT 1:1 giữa đại số tập hợp và phần cứng WebGL2 (`native/render/spec.h`)
Không tạo struct/field trùng lặp mới: mở rộng trực tiếp bảng `Blend` + `kBlendFactors[]` sẵn có (8B/entry, tra cứu $O(1)$, **0 `if`**, **0 `switch`**):

| Toán tử `Blend` | Tên JSON (`composite` / `blend`) | Tập hợp | $(F_s^{\text{rgb}}, F_d^{\text{rgb}}, F_s^{\alpha}, F_d^{\alpha})$ | Lớp bất biến tại $\alpha_B = 0$ |
| :--- | :--- | :---: | :--- | :--- |
| `Blend::Normal` (0) | `union`, `over` | $A \cup B$ | $(1, \; 1-\alpha_B, \; 1, \; 1-\alpha_B)$ | Bảo toàn $A$ (vẽ trực tiếp in-place) |
| `Blend::Erase` (5) | `subtract`, `cut`, `erase`, `dst-out` | $A \setminus B$ | $(0, \; 1-\alpha_B, \; 0, \; 1-\alpha_B)$ | Bảo toàn $A$ (vẽ trực tiếp in-place) |
| `Blend::Sweep` (7) | `sweep`, `atop`, `source-atop` | $A \cup (B \cap A)$ | $(\alpha_A, \; 1-\alpha_B, \; 0, \; 1)$ | Bảo toàn $A$ (vẽ trực tiếp in-place) |
| `Blend::SweepAdd` (8) | `sweep-add`, `atop-add` | $A + (B \cap A)$ | $(\alpha_A, \; 1, \; 0, \; 1)$ | Bảo toàn $A$ (vẽ trực tiếp in-place) |
| `Blend::Intersect` (9) | `intersect`, `in`, `source-in` | $B \cap A$ | $(\alpha_A, \; 0, \; \alpha_A, \; 0)$ | **Triệt tiêu $A$ ngoài $B$** (cần phủ toàn khung nhóm) |
| `Blend::Clip` (10) | `clip`, `dst-in` | $A \cap B$ | $(0, \; \alpha_B, \; 0, \; \alpha_B)$ | **Triệt tiêu $A$ ngoài $B$** (cần phủ toàn khung nhóm) |
| `Blend::SubtractInv` (11) | `subtract-inv`, `out`, `source-out` | $B \setminus A$ | $(1-\alpha_A, \; 0, \; 1-\alpha_A, \; 0)$ | **Triệt tiêu $A$ ngoài $B$** (cần phủ toàn khung nhóm) |
| `Blend::Exclude` (12) | `exclude`, `xor` | $A \oplus B$ | $(1-\alpha_A, \; 1-\alpha_B, \; 1-\alpha_A, \; 1-\alpha_B)$ | Bảo toàn $A$ (vẽ trực tiếp in-place) |

### 3. Định lý Bất Biến Miền Rỗng (Annihilating-at-Zero Theorem)
- Nhóm **Bảo toàn tại $\alpha_B = 0$** (`Normal`, `Erase`/`Subtract`, `Sweep`, `SweepAdd`, `Exclude`): vẽ thẳng quad của $B$ lên `IsolatedRt` của `div` (**0 scratch RT phụ**, **1 draw call**). Riêng `Sweep` / `SweepAdd` tạo hiệu ứng dải ánh sáng quét (Light Sweep) lên bất kỳ `text`, `lyric spans`, `textPath`, `image`, `video`, `path` nào ở 60–240 FPS không lem viền ngoài!
- Nhóm **Triệt tiêu tại $\alpha_B = 0$** (`Intersect`, `Clip`, `SubtractInv`): vì $F_d^{\text{rgb}} = 0$ hoặc $F_d = \alpha_B = 0$ tại mọi điểm ngoài $B$, vẽ $B$ vào `scratchRt` (lấy từ `ResourcePool` sẵn có, nền `(0,0,0,0)`) rồi blit 1 fullscreen quad của `scratchRt` lên `groupRt` bằng đúng `kBlendFactors[blend]` -> **đúng 100% toán học trên mọi hình xoay, chữ uốn cong, hay SVG phức tạp!**

### 4. Kernel CPU kiểm chứng 0-if / 0-for (`box::eval_porter_duff`)
Mỗi chế độ biểu diễn bằng 1 vector hệ số tuyến tính 4 thành phần cho hệ số nhân $(1, \alpha_A, \alpha_B)$ -> tính toàn bộ 8 toán tử bằng **0 `if`, 0 `for`, 0 `switch`**, đối chiếu chuẩn xác $< 10^{-6}$ với phần cứng WebGL2.

---

## TIÊN ĐỀ E3 — ĐẠI SỐ KHOẢNG CHUYỂN CẢNH GIAO ĐIỂM (`sequence` & `transitionOut`/`In`)

### 1. Biến đổi khoảng thời gian tại giao điểm $t_{\text{cut}}$
Cho 2 clip liền kề $A = [s_A, e_A]$ và $B = [s_B, e_B]$ gặp nhau tại điểm cắt $t_{\text{cut}} = e_A = s_B$, chuyển cảnh thời lượng $D > 0$ và hệ số neo $\alpha \in [0, 1]$ (mặc định $\alpha = 0.5$ cân giữa giao điểm kiểu CapCut):

$$t_0 = \max\!\left(s_A, \; t_{\text{cut}} - \alpha D\right), \qquad t_1 = \min\!\left(e_B, \; t_{\text{cut}} + (1 - \alpha) D\right)$$

Kernel thuần toán học `box::solve_transition_window(sA, eA, sB, eB, dur, align, isDual)` đạt **0 `if`, 0 `for`** (dùng `std::clamp` / `fmin` / `fmax` thuần số học):
- **Chế độ Dual-Clip (`sequence` giữa $A$ và $B$, hoặc `transitionOut` trên $A$ có clip $B$ nối tiếp tại $e_A$):**
  - Khoảng chồng lấn chuyển cảnh: $[t_0, t_1]$ với tiến độ chuẩn hóa $u(t) = \text{clamp}\!\left(\frac{t - t_0}{t_1 - t_0}, 0, 1\right)$.
  - Với cross-transition (`dissolve`, `fade`, `slide-*`, `zoom-in/out`, `wipe-*`, `fade-black`, `fade-white`): mở rộng cửa sổ hiển thị của $A$ thành $[s_A, t_1]$ và của $B$ thành $[t_0, e_B]$ tại Cold Path, rồi tự sinh keyframe chuyển tiếp chuẩn xác trong $[t_0, t_1]$ (0 shader mới, chạy thẳng qua `Horner` SIMD128!).
  - Với overlay-transition (bất kỳ effect nào trong `EffectRegistry` như `blur`, `bloom`, `shake`, `zoom`, `camera`, `flicker`, ...): tự động sinh 1 thực thể `effect` phủ chính xác $[t_0, t_1]$ gắn đúng `z-index` bao trùm cặp $(A, B)$!
- **Chế độ Single-Clip Edge (`transitionOut` cuối cùng không có $B$, hoặc `transitionIn` đầu tiên không có $A$):**
  - `transitionOut`: $t_0 = \max(s_A, e_A - D), \; t_1 = e_A$.
  - `transitionIn`: $t_0 = s_B, \; t_1 = \min(e_B, s_B + D)$.

### 2. Bất biến Hợp Đồng (Chống nuốt lỗi — Câu hỏi #4 & #5)
- Thời lượng `duration <= 0` hoặc `align` không hữu hạn (`NaN`/`Inf`) **không được nuốt lỗi âm thầm**: trả về mã lỗi biên dịch rõ ràng (`PROJECT_COMPILE_INVALID_TIMELINE_TIME` / diagnostic).
- `type: "sequence"` sử dụng chung 1 mảng con chuẩn `"inlines"` (SSOT đồng nhất với `div`, không tạo thêm trường mảng con song song!).

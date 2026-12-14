# TIÊN ĐỀ 01: ĐẠI SỐ MÔ HÌNH HỘP CSS (TEXT PADDING, SCOPED MARGIN-IN-DIV, MARGIN-AUTO & SYNTAX)

Tài liệu này xác lập nền tảng toán học hình thức cho toàn bộ cơ chế hộp bố cục (CSS Box Model) trong **StockCut CoreEngine**, bao gồm:
1. Đệm nội tại (`padding`) cho `text` (và đồng nhất với mọi loại vật thể).
2. Lề ngoài (`margin`, hỗ trợ giá trị âm và `auto`) cho mọi loại vật thể (`div`, `text`, `image`, `video`, `path`, `background`) với bất biến phạm vi: **chỉ có hiệu lực khi nằm bên trong `div`**.
3. Phân tích cú pháp CSS đầy đủ bảo toàn ngoặc (shorthands 1..4 giá trị, logical shorthands, `calc/min/max/clamp`, đơn vị W3C).

---

## 1. Hệ Tiên Đề Toán Học

### Tiên Đề A1 — Đồng Cấu Triệt Tiêu Phạm Vi Margin (Scoped Margin Functor)
Gọi $U$ là tập các phần tử trên cây khung cảnh (Scene Tree) và $\text{depth}: U \to \mathbb{N}$ là độ sâu lồng nhau bên trong các container `div` ($\text{depth}(u) = 0$ tại tầng gốc sân khấu; $\text{depth}(u) \ge 1$ khi $u$ nằm trong ít nhất một `div`).

Định nghĩa hàm chỉ thị phạm vi:
$$\chi_{\text{div}}(u) = \begin{cases} 1, & \text{depth}(u) \ge 1 \\ 0, & \text{depth}(u) = 0 \end{cases}$$

Với mọi phần tử $u \in U$ (mọi `MediaType`), gọi $\mathbf{m}_{\text{raw}}(u) = (m_T, m_R, m_B, m_L) \in \mathbb{R}^4$ là vector lề khai báo (cho phép âm) và $\mathbf{a}_{\text{raw}}(u) = (a_T, a_R, a_B, a_L) \in \{0, 1\}^4$ là mặt nạ từ khóa `auto`. Vector lề hiệu dụng được định nghĩa duy nhất bởi phép nhân không rẽ nhánh:
$$\mathbf{m}_{\text{eff}}(u) = \chi_{\text{div}}(u) \cdot \mathbf{m}_{\text{raw}}(u), \qquad \mathbf{a}_{\text{eff}}(u) = \chi_{\text{div}}(u) \wedge \mathbf{a}_{\text{raw}}(u)$$

**Hệ quả Bất biến:**
- Nếu $u$ nằm ngoài `div` ($\chi_{\text{div}}(u) = 0$), thì $\mathbf{m}_{\text{eff}}(u) = \mathbf{0}$ và $\mathbf{a}_{\text{eff}}(u) = \mathbf{0}$ bất kể `type`, `position` (`static`/`relative`/`absolute`/`fixed`), hay `inset` của $u$.
- Nếu $u$ nằm trong `div` ($\chi_{\text{div}}(u) = 1$), $\mathbf{m}_{\text{eff}}$ và $\mathbf{a}_{\text{eff}}$ tác động đầy đủ lên mọi loại phần tử và mọi chế độ hiển thị (`default`, `block`, `flex`, `grid`, `absolute`).

---

### Tiên Đề A2 — Bộ Giải Margin Auto Không Rẽ Nhánh (Branchless Auto-Margin Algebra)
Xét một trục đơn chiều có điểm bắt đầu $x_0$, độ dài khe chứa $S \ge 0$, kích thước phần tử $w \ge 0$, cặp lề cố định $(m_0, m_1) \in \mathbb{R}^2$, và cặp bit auto $(a_0, a_1) \in \{0, 1\}^2$.

Đặt:
$$\tilde{m}_k = (1 - a_k)\, m_k \quad (k \in \{0, 1\}), \qquad F = \max(0,\; S - w - \tilde{m}_0 - \tilde{m}_1)$$
Đặt chỉ mục mặt nạ $q = a_0 + 2 a_1 \in \{0, 1, 2, 3\}$ và bảng hằng số chia $\kappa = [0,\; 1,\; 1,\; 0.5]$:
$$m_0^{\star} = \tilde{m}_0 + a_0 \cdot \kappa[q] \cdot F, \qquad m_1^{\star} = \tilde{m}_1 + a_1 \cdot \kappa[q] \cdot F$$
$$x^{\star} = x_0 + m_0^{\star}$$

**Chứng minh tính đúng đắn trên toàn miền $\{0, 1\}^2$:**
1. $(a_0, a_1) = (0, 0) \implies q = 0, \kappa[0] = 0$: $x^{\star} = x_0 + m_0$.
2. $(a_0, a_1) = (1, 0) \implies q = 1, \kappa[1] = 1$: $m_0^{\star} = F = \max(0, S - w - m_1)$, đẩy sát cạnh cuối $x^{\star} = x_0 + \max(0, S - w - m_1)$.
3. $(a_0, a_1) = (0, 1) \implies q = 2, \kappa[2] = 1$: $m_0^{\star} = m_0, m_1^{\star} = F$, giữ sát cạnh đầu $x^{\star} = x_0 + m_0$.
4. $(a_0, a_1) = (1, 1) \implies q = 3, \kappa[3] = 0.5$: $m_0^{\star} = m_1^{\star} = 0.5\,\max(0, S - w)$, căn giữa tuyệt đối $x^{\star} = x_0 + 0.5\,\max(0, S - w)$.
5. Khi $w + \tilde{m}_0 + \tilde{m}_1 > S$ (tràn khe): $F = 0$, lề `auto` suy biến về $0$ đúng chuẩn W3C CSS Box Alignment Level 3 §4.2.

**Độ phức tạp & Ràng buộc Nhánh:** $O(1)$, **0 lệnh `if` runtime**, **0 vòng lặp `for`**, **0 phép chia**.

---

### Tiên Đề A3 — Bảo Toàn Hộp Kép Border/Content Cho Padding Của Text
Cho một thực thể `Text` với vector padding không âm $\mathbf{p} = (p_T, p_R, p_B, p_L) \in \mathbb{R}_{\ge 0}^4$, độ dày viền $b_w \ge 0$, và hàm chỉ thị `box-sizing` $\beta \in \{0, 1\}$ ($\beta = 1$: `border-box`, $\beta = 0$: `content-box`).

Định nghĩa độ nở nội tại:
$$P_x = p_L + p_R + 2 b_w, \qquad P_y = p_T + p_B + 2 b_w$$

Quan hệ song ánh giữa **Hộp Biên (Border Box)** $(x_b, y_b, W_b, H_b)$ và **Hộp Nội Dung (Content Box)** $(x_c, y_c, W_c, H_c)$:
- **Khi kích thước tự động (Auto-Size theo kích thước glyph $(W_g, H_g)$):**
  $$W_b = W_g + P_x, \qquad H_b = H_g + P_y$$
- **Khi có kích thước tường minh $(W_{\text{spec}}, H_{\text{spec}})$:**
  $$W_b = W_{\text{spec}} + (1 - \beta)\, P_x, \qquad H_b = H_{\text{spec}} + (1 - \beta)\, P_y$$
- **Chiếu ngược sang Hộp Nội Dung cho Shaping, Line-Wrapping và Glyph Placement:**
  $$x_c = x_b + p_L + b_w, \qquad y_c = y_b + p_T + b_w, \qquad W_c = \max(0, W_b - P_x), \qquad H_c = \max(0, H_b - P_y)$$
- **Bất biến Bảo toàn Mỏ neo (Anchor Preservation):**
  Khi tái đo sau HarfBuzz shaping với mỏ neo $(\alpha_x, \alpha_y) \in [0, 1]^2$, điểm neo gốc $(O_x, O_y) = (x_b + \alpha_x W_b,\; y_b + \alpha_y H_b)$ bất biến:
  $$x_b' = O_x - \alpha_x W_b', \qquad y_b' = O_y - \alpha_y H_b'$$
- **Bất biến Trung hòa:** Khi $\mathbf{p} = \mathbf{0}, b_w = 0 \implies (x_c, y_c, W_c, H_c) \equiv (x_b, y_b, W_b, H_b)$ — không ảnh hưởng 1 bit nào tới văn bản không khai báo padding.

---

### Tiên Đề A4 — Văn Phạm Tách Token CSS Bảo Toàn Ngoặc & Tầng Ưu Tiên Cascade
Cho chuỗi giá trị rút gọn $s$ của `padding`, `margin`, hoặc `inset`. Phép tách token $T(s) = (t_0, \dots, t_{k-1})$ với $1 \le k \le 4$ chỉ cắt tại ký tự khoảng trắng có độ sâu ngoặc $d(i) = 0$, trong đó:
$$d(i+1) = d(i) + \mathbb{I}[s_i = \text{'('}] - \mathbb{I}[s_i = \text{')'} \wedge d(i) > 0]$$
Ánh xạ 1..4 token sang 4 cạnh $(T, R, B, L)$ dùng bảng chỉ số tĩnh $\Pi \in \{0,1,2,3\}^{4 \times 4}$ (0 nhánh rẽ theo `tc`):
$$\Pi[1] = (0,0,0,0), \quad \Pi[2] = (0,1,0,1), \quad \Pi[3] = (0,1,2,1), \quad \Pi[4] = (0,1,2,3)$$
Độ ưu tiên ghi đè giữa shorthand, logical pair (`margin-inline`/`padding-block`), và longhand (`margin-left`/`margin-inline-start`) tuân theo thứ tự toàn phần của khóa 16-bit `PrecKey = (important << 15) | (origin << 12) | declSeq`.

---

### Tiên Đề A5 — Đại Số Ràng Buộc Không Gian Hộp CSS Toàn Diện (Unified 1D Axis Box Constraint Solver)
Mọi thực thể trên không gian 2D (tầng gốc sân khấu, con trong `div` mặc định, `position: absolute`, `position: fixed`, hay `position: relative`) đều tuân theo **duy nhất 1 hạt nhân tuyến tính không rẽ nhánh** `box::solve_axis_box` (trả về tensor vô danh `AxisBox = MultiArray<double, 4> = {pos, size, anchor, isExplicitSize}`) trên từng trục độc lập $(X, Y)$:

Cho hộp chứa $[O, O + S]$, vị trí tĩnh $p_{\text{st}}$, cặp cạnh khai báo $(e_0, e_1)$ với mặt nạ bit $b_0, b_1 \in \{0, 1\}$ (`edgeMask` $= b_0 + 2 b_1 \in \{0, 1, 2, 3\}$), kích thước tường minh/nội tại $(w_{\text{exp}}, w_{\text{intr}})$ với $b_w \in \{0, 1\}$, biên ràng buộc $[w_{\min}, w_{\max}]$, lề cố định $(m_0, m_1)$ với bit auto $(a_0, a_1)$, cờ chế độ cạnh CSS $\varepsilon \in \{0, 1\}$, mỏ neo mặc định $\alpha_{\text{def}}$, ghi đè mỏ neo từ `translate`/`transform` $(\omega, \alpha_{\text{ovr}})$ và độ tịnh tiến pixel $\Delta_{\text{px}}$:

1. **Giải kích thước 3 bit và kẹp $[w_{\min}, w_{\max}]$:**
   $$\tilde{m}_k = (1 - a_k) m_k, \qquad w_{\text{stretch}} = \max(0,\; S - e_0 - e_1 - \tilde{m}_0 - \tilde{m}_1)$$
   $$w^{\star} = \max\Big(0,\; \text{clamp}\big(b_w w_{\text{exp}} + (1 - b_w)\big[b_0 b_1 w_{\text{stretch}} + (1 - b_0 b_1) w_{\text{intr}}\big],\; w_{\min},\; w_{\max}\big)\Big)$$
   $$b_{\text{exp}} = b_w \vee (b_0 \wedge b_1)$$

2. **Bảng ánh xạ vị trí và mỏ neo theo 4 trạng thái `edgeMask` $\in \{0, 1, 2, 3\}$ (0 lệnh `if`):**
   - `edgeMask = 0` (không đặt `left`/`right`): nếu có `margin: auto` trong `div`, giải bằng Tiên Đề A2 `autoCbPos`; ngược lại lấy `staticPos` (chế độ CSS cạnh) hoặc tâm hộp chứa $O + 0.5 S$ (chế độ Canvas).
   - `edgeMask = 1` (chỉ đặt cạnh đầu `left`/`top`): theo W3C §10.3.7, mọi `margin: auto` quy về $0$,
     $$p_1 = O + e_0 + \Delta m_1 - \alpha_{01} w^{\star} + \Delta_{\text{px}}, \qquad \alpha_1 = \alpha_{01}$$
   - `edgeMask = 2` (chỉ đặt cạnh cuối `right`/`bottom`): cạnh cuối luôn neo vào mép cuối ($\alpha_2 = 1 + \omega \alpha_{\text{ovr}}$),
     $$p_2 = O + S - e_1 - \tilde{m}_1 - \alpha_2 w^{\star} + \Delta_{\text{px}}$$
     Suy ra $p_2 + w^{\star} = O + S - e_1 - \tilde{m}_1$ khi $\omega = 0, \Delta_{\text{px}} = 0$ — bảo toàn tuyệt đối vị trí cạnh phải/đáy ngay cả sau khi HarfBuzz tái đo độ rộng chữ thật!
   - `edgeMask = 3` (đặt cả hai cạnh `left`+`right`, `top`+`bottom`, hoặc `inset`): giải `margin: auto` trên khe $[O + e_0,\; O + S - e_1]$ qua Tiên Đề A2 (`autoInsetPos`), đồng thời tự động co giãn khi $b_w = 0$.

3. **Tiên Đề A5b — Độ lệch tương đối W3C §9.4.3 (`position: relative`):**
   $$\delta_{\text{rel}} = \chi_{\text{rel}} \cdot \big(b_0 e_0 - (1 - b_0) b_1 e_1\big)$$
   (`left` ưu tiên hơn `right`, `top` ưu tiên hơn `bottom`, **0 `if` runtime**, **0 `for`**).

4. **Thuộc tính Logic & Kênh Animation:**
   - Hỗ trợ đồng nhất `inline-size`/`block-size`/`min-inline-size`/`max-inline-size`/`min-block-size`/`max-block-size` qua bảng băm compile-time `props.h` (chứng minh bởi `consteval verify_factored_keys()`).
   - Bảo toàn cặp mỏ neo độc lập theo từng trục $(\alpha_x, \alpha_y)$ trong từ 64-bit `CompiledSpan[7]` (0 byte phình thêm) và nạp trực tiếp sang `directGeomBuf[4..5]` để `update_slot_text_bounds` giữ chặt cạnh `right`/`bottom` đúng từng pixel.
   - Đồng bộ đầy đủ `PROP_RIGHT` và `PROP_BOTTOM` trong hệ biên dịch track keyframe (`compileItemTracks`).

---

## 2. Tự Đối Chiếu Điểm Nghẽn Cũ -> Tái Thiết Kế Triệt Tiêu

| Điểm nghẽn / Sai sót trong mã cũ | Vi phạm Tiên đề | Tái thiết kế Triệt tiêu |
| :--- | :--- | :--- |
| `compiler.cpp:6834-6860` gọi `resolveBagBoxGeometry` + `resolveOutOfFlowBox` tại `depth == 0`, khiến `margin` bị áp dụng cho phần tử nằm ngoài `div`. | Vi phạm A1 | Truyền `inDiv = (entry.depth > 0)` vào `box::apply_scoped_margin`; nhân đại số với $\chi_{\text{div}} \in \{0, 1\}$, triệt tiêu rò rỉ margin ở tầng gốc. |
| `compiler.cpp:7248-7264` (Default `div` không đặt `display`) bỏ qua `marginAuto[0..3]` và bỏ qua `margin[1]`/`margin[2]`; `block` (`7233-7236`) và `alignItemInSlot` (`3864-3870`) viết lặp chuỗi `if/else if/else`. | Vi phạm A2 | Hợp nhất về 1 hạt nhân duy nhất `box::solve_axis_margin_auto` (0 `if`, 0 `for`, LUT 4 phần tử $\kappa$) cho cả Block, Default Div, Flex Cross, Grid và Out-of-Flow. |
| `Text` không có trường lưu padding riêng; `emit_text_glyphs`, `emit_text_flow`, `estimateTextDimensions`, và `update_slot_text_bounds` vẽ nền sát khít glyph. | Vi phạm A3 | Bổ sung `box::BoxPad` (16B) vào `Scene::textPads` (Lazy Sparse — 0B khi không có padding), `GlyphRun`, và `FlowSlot`; tách rạch ròi Border Box (nền/SDF) và Content Box (glyph/wrap). |
| `resolveCssEdges` (`compiler.cpp:3636-3643`) tách token theo khoảng trắng mà không đếm ngoặc, làm vỡ `margin: calc(10px + 20px) auto`. | Vi phạm A4 | Thay bằng `box::split_css_shorthand_tokens` bảo toàn độ sâu ngoặc + ánh xạ bảng tĩnh $\Pi[k]$, đồng thời bổ sung đơn vị `ch`, `ex`, `cap`, `ic` trong `parse.h`. |
| `css::Planes::sync_from_bag` chỉ quét longhand `PROP_PADDING_TOP..LEFT`, bỏ sót shorthand `PROP_PADDING` và `PROP_MARGIN`. | Vi phạm A4 | Đồng bộ trực tiếp qua `box::resolve_edges_into` để SoA `Planes::padding` / `Planes::margin` phản ánh 100% cả shorthand lẫn longhand. |
| `compiler.cpp:8233` (con trong `div` mặc định) chỉ đọc `inset[3]` (`left`) và `inset[0]` (`top`), bỏ qua hoàn toàn `right`, `bottom`, `inset` và dual-edge stretch; `applyTimeline_T` hardcode mỏ neo `(0, 0)` làm mất chốt cạnh `right`/`bottom` khi HarfBuzz đo chữ thật. | Vi phạm A5 | Hợp nhất toàn bộ không gian 2D (tầng gốc, con trong `div`, `absolute`, `fixed`, `relative`) về duy nhất 1 hạt nhân không rẽ nhánh `box::solve_axis_box` + `box::solve_relative_axis` (`0 if, 0 for`), truyền cặp mỏ neo $(\alpha_x, \alpha_y)$ không cấp phát qua `CompiledSpan[7]`, và nối đầy đủ `PROP_RIGHT`/`PROP_BOTTOM` vào `sceneLayoutKey` + `compileItemTracks`. |

# TIÊN ĐỀ 04: THỰC THI THEO SỰ TỒN TẠI (EXISTENCE-DRIVEN) & KIỂM TOÁN `if` / `for`

Tài liệu này định nghĩa luật kỹ thuật bắt buộc về cấu trúc điều khiển (control flow) và kiểm toán định lượng độ phức tạp của toàn bộ hạt nhân tính toán trong **StockCut CoreEngine**.

---

## 1. Hệ Tiên Đề Toán Học

### Tiên Đề D1 — Hợp Đồng Miền Hỗ Trợ (Support-Domain Dispatch Invariant)
Cho không gian $N$ vật thể $S = \{0, \dots, N-1\}$ và tập các tính năng $F$ (ví dụ: `HasKeyframe`, `HasTextPad`, `HasTextPath`, `InDiv`, `Has3DMatrix`). Thay vì duyệt toàn bộ $S$ và hỏi tại runtime `if (has(s, f))`:
$$\text{Chi phí Naive} = \sum_{s \in S} \bigl(c_{\text{branch}} + \mathbb{I}[s \in S_f]\, c_{\text{work}}\bigr)$$
Ta định nghĩa **Tập Con Hỗ Trợ Bitboard** $B_f \subseteq \{0, 1\}^N$ được nướng một lần ở Cold Path. Luồng thực thi của tính năng $f$ **chỉ tồn tại và chỉ được kích hoạt trên miền $B_f$**:
$$\text{Chi phí Existence-Driven} = \sum_{s \in B_f} c_{\text{work}}(s) = O(|B_f|)$$
- Khi $|B_f| = 0$ (ví dụ: cảnh không có chữ cong, không có padding text, không có keyframe): **0 phép đọc bộ nhớ, 0 byte cấp phát lười (Lazy Arena), 0 chu kỳ CPU**.
- Khi một hạt nhân $K_f$ được gọi trên $s \in B_f$, sự tồn tại của tài nguyên $f(s)$ là **tiên đề đầu vào (precondition)** được kiểm chứng bằng `assert` ở debug — **không bao giờ rẽ nhánh phòng thủ đoán mò sự tồn tại của chính nó**.

### Tiên Đề D2 — Đếm Định Lượng Nhánh Runtime (`if`) Và Vòng Lặp (`for`/`while`)
Mọi hạt nhân cốt lõi mới xây dựng phải thỏa mãn cận trên định lượng sau và được kiểm chứng đồng thời bằng **2 kênh độc lập** trong benchmark:
1. **Kiểm toán Tĩnh (Static Source Audit):** Đếm chính xác số lượng từ khóa `if` (không tính `if constexpr` đã triệt tiêu ở compile-time) và `for`/`while` trong thân mỗi hạt nhân toán học.
2. **Kiểm toán Động (Dynamic Runtime Proof):** Kiểm tra tính đúng đắn 100% đầu ra so với công thức giải tích (sai số $< 10^{-4}$) và đo thời gian trung vị (median ns/op & ns/frame) với tốc độ tuyến tính chuẩn logic (không nhảy cóc phi tuyến do branch misprediction hay cache thrashing).

| Hạt nhân Toán học (Hot Kernel) | Giới hạn `if` Runtime / Phần tử | Giới hạn `for`/`while` Nội tại / Phần tử | Độ phức tạp Thời gian |
| :--- | :---: | :---: | :---: |
| `box::apply_scoped_margin` (Tiên đề A1) | **0** | **0** | $O(1)$ |
| `box::solve_axis_margin_auto` (Tiên đề A2) | **0** | **0** | $O(1)$ |
| `box::resolve_text_boxes` (Tiên đề A3) | **0** | **0** | $O(1)$ |
| `curve::ArcCurve::sample` (Tiên đề B2) | **0** | **0** | $O(1)$ |
| `curve::ArcCurve::place_glyph` (Tiên đề B3) | **0** | **0** | $O(1)$ |
| `Matrix4::compose` SIMD128 (Tiên đề C1) | **0** | **0** | $O(1)$ |
| `Matrix4::project_aabb_affine` (Tiên đề C2) | **0** | **0** | $O(1)$ |
| `mask_channel_eval` (Tiên đề C3) | **0** | **0** | $O(1)$ |

### Tiên Đề D3 — Bảo Toàn Hiệu Năng & Không Suy Giảm Độ Phân Giải
Mọi mở rộng tính năng (`padding` text, `margin` trong `div`, `margin: auto`, `textPath` cong, `Matrix4` 3D) **bắt buộc không làm suy giảm tốc độ** các kịch bản chuẩn không sử dụng tính năng đó (`empty`, `small`, `sparse64`, `dense64`, `seek64`, `dense256`, `visual64_unified_bypass`), và bảo toàn 100% độ sắc nét gốc của glyph/texture (`GEMINI.md` Quy tắc 8).

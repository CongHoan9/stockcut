# NHIỆM VỤ: NGHIÊN CỨU MÃ NGUỒN & THIẾT KẾ KIẾN TRÚC UNIFIED GEOMETRY PIPELINE CHO STOCKCUT

Hãy quét và phân tích toàn bộ mã nguồn hiện tại của **StockCut** (bao gồm lõi C++20 WASM, bộ quản lý bộ nhớ, hệ thống Bitboard/Spatial culling, VBO Batcher, và bộ WebGL2 Shaders).

Mục tiêu của bạn là thiết kế lại và đề xuất kiến trúc **Pipeline Hình học Thống nhất (Unified Pure-Math Geometry Pipeline)** có khả năng mở rộng từ đồ họa 2D/Compositing chuyên sâu (tương đương Photoshop/After Effects) lên không gian 3D thực thụ chạy theo kịch bản timeline (tương đương Blender) mà **không chia tách thành hai engine rời rạc**.

## NGUYÊN TẮC KIẾN TRÚC BẮT BUỘC (KHÔNG THỎA HIỆP)
1. **Toán học thuần túy, triệt tiêu rẽ nhánh (`Branchless & Pure Math`):**
   - Tuyệt đối không thiết kế logic theo kiểu `if-else` hay `switch-case` phân loại từng hiệu ứng/hình khối.
   - Quy mọi biến đổi không gian, hình học, mặt nạ (Masking) và hòa trộn màu sắc về các toán tử đại số liên tục: biến đổi Affine/Projective trên ma trận (`mat4`), trường khoảng cách có dấu (**SDF - Signed Distance Fields**), nội suy đa thức/hàm trơn (`smoothstep`, `mix`, `step`), và hợp thành đại số (**Monoid Algebraic Fusion**).
2. **Hợp nhất không gian 2D và 3D (`2D as a Degenerate Case of 3D`):**
   - Xem mọi phần tử 2D (`div`, `image`, `text`) là các mặt phẳng lưới (Mesh) nằm tại $Z = 0$ trong cùng một hệ tọa độ với vật thể 3D thực thụ.
   - Thống nhất cấu trúc đỉnh (**Unified Vertex Layout** căn lề Cache Line) và sử dụng chung một ma trận chiếu phối cảnh (`View-Projection Matrix`) để camera 3D, hiệu ứng thị sai (Parallax), ánh sáng (MatCap / Rim Light) và độ sâu vận hành liền mạch trên cả 2D lẫn 3D.
3. **Kênh dữ liệu nguyên thủy & Đồ thị thực thi (`Channel-First & Sub-graph FBO`):**
   - Hợp nhất mọi nguồn mặt nạ (Vector/SDF, Raster, Luminance của layer khác) thành một luồng kênh đơn thuần túy để nhân đại số với kênh Alpha.
   - Cho phép các cụm node lồng nhau (`div` + `inlines`) có khả năng kết xuất thành một thực thể kết cấu trung gian (Offscreen FBO Sub-graph / Pre-compose) để tái sử dụng làm đầu vào cho các phép biến đổi hình học hoặc shader tiếp theo.
4. **Tận dụng & "Xào nấu" hạ tầng phần cứng hiện có của StockCut:**
   - Phải khai thác và tái cấu trúc trực tiếp các kỹ thuật đã có sẵn trong repo: **Zero-Allocation Policy**, **64-byte L1 Cache Alignment**, **Radix-64 Spatial Bitboard** (cho cả culling 2D lẫn phân vùng không gian/che khuất), **ROI Scissor**, **Galois Field $GF(2^{64})$**, **VBO Batcher**, và **SIMD (`wasm_simd128`)**.

## YÊU CẦU ĐẦU RA (TẬP TRUNG VÀO TƯ DUY KIẾN TRÚC, KHÔNG VIẾT CODE CÚ PHÁP DÀI DÒNG)
1. **Bản đồ hiện trạng & Điểm nghẽn:** Chỉ ra chính xác trong mã nguồn hiện tại của StockCut những chỗ nào đang bị phân mảnh giữa 2D/3D, chỗ nào đang dùng rẽ nhánh logic thay vì toán học, và luồng dữ liệu từ JSON -> C++20 -> WebGL2 đang đi qua những bước nào.
2. **Đề xuất Kiến trúc Pipeline Mới (Data Flow & Math Model):** Trình bày rõ luồng biến đổi dữ liệu thuần toán từ lúc đọc tham số Timeline -> tính toán ma trận/SDF/Procedural Mesh trên CPU/SIMD -> tối ưu bằng Bitboard/ROI -> đẩy qua VBO Batcher -> xử lý trong Uber-Shader WebGL2.
3. **Chiến lược tái sử dụng ("Xào nấu") kỹ thuật lõi:** Phân tích cụ thể cách biến đổi từng vũ khí hiện có của StockCut (Radix-64 Bitboard, Monoid Fusion, GF($2^{64}$), VBO Batcher) để phục vụ cho hệ thống Mask đa tầng, Adjustment LUT, Sub-graph FBO và Mesh 3D động.
4. **Lộ trình phân kỳ thực thi:** Chia thành các mốc nâng cấp độc lập, đảm bảo mỗi mốc hoàn thành đều giữ nguyên khả năng chạy thực tế và hiệu năng tối đa.
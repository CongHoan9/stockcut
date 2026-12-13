# Báo Cáo Kiến Trúc: Chia Chunk Giải Tích & Máy Ảo Thanh Ghi Vô Danh Trên GPU

**Hệ thống mục tiêu:** `stockcut` CoreEngine (Tầng Bake/Track CPU $\rightarrow$ Tầng Thực Thi GPU WebGPU/WebGL2)  
**Cơ sở tham chiếu:** `mask.h` (`BitKernel`, `Mask<Spec, Blocks>`) và `block.h` (`Block<FloatCount, BitBlocks, RegBlocks>`, `Poly4`, `Track`)

---

## 1. Bối Cảnh & Bài Toán Cốt Lõi

Các trình dựng hình và biên tập video truyền thống (After Effects, Premiere, CapCut PC) sụp đổ hiệu năng trên phần cứng yếu (iGPU dùng chung băng thông RAM hệ thống DDR4/DDR5, dung lượng thanh ghi VGPR hạn chế) do hai nguyên nhân vật lý:

1. **Đánh giá háo hức toàn khung hình (Eager Full-Frame Evaluation):** Cấp phát nhiều Render Target trung gian (FBO ping-pong) ở độ phân giải gốc $100\%$, làm bão hòa băng thông bộ nhớ trước khi ALU của GPU kịp đạt tải tối đa.
2. **Bùng nổ áp lực thanh ghi (Register Pressure & Spilling):** Việc khai báo hàng loạt biến có tên rời rạc trong shader kéo dài vòng đời biến (live range), ép trình biên dịch GPU phải đẩy thanh ghi ra VRAM (Local Memory Spill) và làm sụp đổ tỷ lệ chiếm dụng luồng (Occupancy), thậm chí kích hoạt cơ chế treo driver của hệ điều hành (TDR - Timeout Detection and Recovery).

Báo cáo này mô tả kiến trúc kết hợp **Đồ thị hàm liên tục không phụ thuộc độ phân giải ($W \times H$)**, **Phân chia Chunk giải tích (Analytical Tile-Culling)** và **Máy ảo thanh ghi vô danh (`GpuBlock`)** mô phỏng trực tiếp cơ chế của CPU trên `block.h` và `mask.h`.

---

## 2. Tách Biệt Miền Giải Tích & Rào Chắn Rời Rạc Hóa

Toàn bộ pipeline được chia làm hai miền độc lập nhằm triệt tiêu chi phí $O(W \times H)$ ở tầng chuẩn bị dữ liệu:

### 2.1. Miền Giải Tích Liên Tục (CPU Bake — Độ phức tạp $O(1)$ theo độ phân giải)
* Toàn bộ tọa độ, biến dạng hình học, trường khoảng cách (SDF) và đường cong nội suy (`Poly4`) được biểu diễn trong **không gian chuẩn hóa liên tục** $(u, v) \in [0, 1]^2$ (hoặc NDC $[-1, 1]^2$), chỉ giữ lại tỷ lệ khung hình $A = W/H$.
* Các chuỗi biến đổi tuyến tính và bộ lọc đồng cấu được gộp đại số (Algebraic Fusion) và chuẩn hóa trước khi chạm vào GPU.

### 2.2. Rào Chắn Rời Rạc Hóa Duy Nhất (Single Sampling Boundary)
* Độ phân giải đầu ra ($1080\text{p}$, $2\text{K}$, $4\text{K}$) chỉ xuất hiện tại **bước lấy mẫu cuối cùng**:
  $$u = \frac{x + 0.5}{W_{\text{out}}}, \quad v = \frac{y + 0.5}{H_{\text{out}}}$$
* Để chống răng cưa (aliasing) khi đánh giá hàm liên tục tại tần số không gian cao, shader nhận thêm vi phân diện tích điểm ảnh $(\frac{\partial u}{\partial x}, \frac{\partial v}{\partial y})$ thông qua lệnh phần cứng `fwidth()` / Jacobian để tự động lọc thông thấp (anti-aliasing) đúng bằng kích thước $1$ pixel đích.

---

## 3. Kiến Trúc Chia Chunk Giải Tích (Analytical Tile-Culling)

Mặc dù toán học thuần túy giúp pha dựng đồ thị độc lập với $W \times H$, pha xuất ảnh vẫn phải tính giá trị cho toàn bộ lưới điểm ảnh. Chia khung hình thành các ô vuông kích thước cố định ($64 \times 64$ hoặc $128 \times 128$ pixel) đóng vai trò là lớp **mô phỏng phần cứng TBDR (Tile-Based Deferred Rendering) bằng phần mềm**:

### 3.1. Bốn Lợi Ích Vật Lý Của Chia Chunk
1. **Bảo vệ Register File & Giữ Dữ Liệu Trong SRAM:** Giới hạn tập làm việc (working set) của một workgroup nằm gọn trong `workgroupShared` memory và L1/L2 Cache của GPU.
2. **Triệt Tiêu Rủi Ro Treo Driver (TDR):** Chia nhỏ một tác vụ nặng (như xuất $4\text{K}/8\text{K}$ với raymarching hoặc blur bán kính lớn) thành các dispatch độc lập chỉ tốn vài mili-giây mỗi lượt.
3. **Phân Tầng Độ Phân Giải Bất Đối Xứng (Asymmetric Mip-Pyramid):** Dựa trên vận tốc chuyển động trích xuất từ `Track` / `Regime`, các chunk chứa hiệu ứng tần số thấp (glow, bloom, motion blur nhanh) được hạ độ phân giải lấy mẫu xuống $1/4$ hoặc $1/16$ diện tích và tái tạo bằng bộ lọc song phương (Bilateral Upsampling).
4. **Cắt Tỉa Miền Hỗ Trợ (Support Pruning):** Sử dụng số học khoảng (Interval Arithmetic) trên hàm liên tục để phân loại từng chunk trước khi dispatch:
   * **Empty / Constant Chunk:** Chunk nằm ngoài vùng ảnh hưởng hoặc có phương sai màu bằng $0$ $\rightarrow$ Ghi thẳng $1$ giá trị màu phẳng hoặc bỏ qua ($0$ ALU cycles).
   * **Fast-Path Chunk:** Chỉ chứa biến đổi tuyến tính/màu cơ bản $\rightarrow$ Chạy shader tối giản (ít VGPR, Occupancy $100\%$).
   * **Heavy Analytical Chunk:** Chứa biên phức tạp hoặc hiệu ứng phi tuyến $\rightarrow$ Nạp dữ liệu cục bộ vào `workgroupShared` và chạy Full Mega-Shader.

---

## 4. Máy Ảo Thanh Ghi Vô Danh Trên GPU (`GpuBlock`)

Để ngăn trình biên dịch GPU (WGSL/GLSL/SPIR-V) tự ý cấp phát biến tạm một cách bất quy tắc, shader được tổ chức theo đúng cấu trúc 3 tầng của `Block<FloatCount, BitBlocks, RegBlocks>` trong `block.h`:

### 4.1. Cấu Trúc Dữ Liệu `GpuBlock` (Native 32-bit GPU ISA)
Khác với CPU dùng `u64` cho `Mask`, GPU không có thanh ghi số nguyên 64-bit nguyên bản (dùng `u64` sẽ bị giả lập bằng 2 lệnh 32-bit). Do đó, `GpuBlock` sử dụng `u32` làm đơn vị bitmask chuẩn và nhóm thanh ghi float thành các vector `vec4<f32>` để khớp với kiến trúc SIMD/SIMT:

```wgsl
// Tương đương Block<16, 1, 1> (80B trên CPU -> 18 thanh ghi 32-bit cố định trên GPU)
struct GpuBlock16 {
    bits   : u32,                // Tier 1: Bool, bit-packed Enum, Mode flags
    active : u32,                // Tier 2: Presence mask của 16 thanh ghi float
    reg    : array<vec4<f32>, 4> // Tier 3: 16 thanh ghi float vô danh (v0..v15)
};
```

* **Khóa cứng VGPR (Zero Local Memory Spill):** Khi toàn bộ chỉ số truy cập `reg[addr >> 2u][addr & 3u]` là hằng số biên dịch (sinh ra từ pha Bake), backend LLVM của driver GPU ánh xạ trực tiếp mảng `reg` vào các thanh ghi phần cứng `v0..v15` mà không cấp phát bộ nhớ ngăn xếp.

### 4.2. Cơ Chế Nén, Sinh & Đọc Vô Danh Tại Chỗ

| Cơ chế trên CPU (`block.h` / `mask.h`) | Lệnh tương đương trên GPU ISA | Tác động phần cứng |
| :--- | :--- | :--- |
| Dịch bit thủ công `(bits >> shift) & mask` | `extractBits(blk.bits, offset, width)`<br>`insertBits(blk.bits, val, offset, width)` | Thực thi trong **1 chu kỳ ALU** (`UBFE`/`BFI`), không sinh biến trung gian giữ mặt nạ. |
| Đóng gói dữ liệu hẹp (`lerp_rgba8`) | `pack2x16float` / `unpack2x16float`<br>`pack4x8unorm` / `unpack4x8unorm` | Nén 2 số `f16` hoặc 4 kênh `u8` vào **1 thanh ghi `u32`**, giảm $50\% - 75\%$ số lượng VGPR sử dụng. |
| `wasm_v128_bitselect` (`overwrite_from_impl`) | `select(falseVec, trueVec, boolVec)` | Biên dịch thành `V_CNDMASK_B32` / `SEL`, ghi đè có chọn lọc theo `active` mask mà **không gây rẽ nhánh (Zero Warp Divergence)**. |
| `BitOps<u64>::pop_lsb` (`countTrailingZeros`) | `countTrailingZeros(mask)`<br>`mask &= (mask - 1u)` | Duyệt thưa (sparse iteration) qua đúng các bit bật trong `blk.active`, bỏ qua toàn bộ thanh ghi rỗng. |
| Đọc lân cận qua bộ nhớ đệm | `quadSwapX(val)` / `quadSwapY(val)`<br>`subgroupShuffleXor(val, laneMask)` | Đọc trực tiếp giá trị từ thanh ghi của luồng hàng xóm qua bus nội bộ ALU, **0 byte VRAM / Shared Memory**. |

### 4.3. Thực Thi Ghi Đè & Biến Đổi Không Rẽ Nhánh

```wgsl
// Ánh xạ trực tiếp Block::overwrite_from_impl lên GPU VGPR
fn gpu_overwrite_from(base: ptr<function, GpuBlock16>, parent: GpuBlock16, allowMask: u32) {
    let effMask = parent.active & allowMask;
    (*base).active |= effMask;

    const vBit = vec4<u32>(1u, 2u, 4u, 8u);
    (*base).reg[0] = select((*base).reg[0], parent.reg[0], (vec4<u32>(effMask) & vBit) != vec4<u32>(0u));
    (*base).reg[1] = select((*base).reg[1], parent.reg[1], (vec4<u32>(effMask >> 4u) & vBit) != vec4<u32>(0u));
    (*base).reg[2] = select((*base).reg[2], parent.reg[2], (vec4<u32>(effMask >> 8u) & vBit) != vec4<u32>(0u));
    (*base).reg[3] = select((*base).reg[3], parent.reg[3], (vec4<u32>(effMask >> 12u) & vBit) != vec4<u32>(0u));
}
```

### 4.4. Truyền Tải `KfArena` & `Poly4` Qua Scalar Broadcast
* Thay vì giải mã các track animation trên CPU rồi cập nhật hàng trăm uniform buffer mỗi frame, toàn bộ vùng nhớ phẳng của `KfArena` và các khối đa thức `Poly4` (64 byte) được tải thẳng lên GPU dưới dạng `StorageBuffer` chỉ đọc (`array<vec4<u32>>`).
* Trong phạm vi một chunk, toàn bộ $32$ hoặc $64$ luồng pixel trong một Warp/Wavefront cùng truy cập một địa chỉ đa thức `Poly4` tại thời điểm `tau`. Phần cứng GPU tự động hợp nhất yêu cầu thành một lệnh **Scalar Load (`S_LOAD_DWORDX4`)** duy nhất và phát quảng bá (broadcast) vào thanh ghi `SGPR`, triệt tiêu hoàn toàn áp lực lên bộ nhớ cục bộ của từng pixel.

---

## 5. Tổng Kết Luồng Dữ Liệu End-to-End

1. **Pha Bake (CPU - $O(1)$):** Rút gọn đại số đồ thị hiệu ứng trong miền liên tục $[0, 1]^2$; đóng gói các đoạn nội suy thành `Poly4` và xuất mặt nạ kích hoạt `active`.
2. **Pha Phân Loại Chunk (CPU - $O(\text{Tiles})$):** Chiếu lưới chunk $N \times M$ lên miền hỗ trợ của đồ thị; loại bỏ các chunk rỗng/tĩnh và phân tuyến các chunk còn lại vào Fast-Path hoặc Analytical-Path.
3. **Pha Thực Thi (GPU - VGPR Locked):** Mỗi workgroup nạp tham số từ `KfArena` qua Scalar Broadcast vào thanh ghi `GpuBlock`, thực thi chuỗi biến đổi vô danh bằng `fma`, `select`, `extractBits` và `pack2x16float`, sau đó lấy mẫu tại biên $W_{\text{out}} \times H_{\text{out}}$ đúng một lần duy nhất.
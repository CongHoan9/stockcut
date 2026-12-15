# TIÊN ĐỀ 07: HỘI TỤ VŨ TRỤ SỐ TRẦN TRỤI, NẠP TUẦN TỰ KHÔNG ĐỨNG HÌNH & THẾ VIDEO CHUẨN DUY NHẤT

Tài liệu này xác lập kiến trúc hội tụ toàn hệ thống cho **StockCut CoreEngine** theo 4 nguyên lý tối thượng:
1. **Dòng chảy vô danh tuyệt đối (Naked-Number Lane Contracts):** Mọi tầng đọc/ghi trực tiếp trên các làn số trần trụi (`u64[]`, `u32[]`, `float[]`, `Vec4f[]`, `Block<N,B>`, `Tensor<V4,U32,U8>`) theo kịch bản vị trí làn khắt khe (chú thích bằng comment + khóa cứng bằng `static_assert`), triệt tiêu giải mã/mã hóa lại qua các struct trường tường minh trung gian.
2. **Chuyển `if` hợp đồng thành `static_assert` (Compile-Time Contract Law — Q10):** Mọi bất biến về kích thước làn, căn lề cacheline, ánh xạ thanh ghi giữa `SceneEntry -> SceneLayout -> OutputItemSpan -> CompiledSpan -> Block -> Pose -> QuadStream`, và biên enum đóng kín phải được chứng minh tại compile-time thay vì rẽ nhánh runtime.
3. **Nạp dự án tuần tự theo ngân sách thời gian (Chunked Progressive Ingestion):** Cả luồng nạp đồng bộ lẫn luồng nạp tuần tự từng nhóm/từng vật thể dùng **duy nhất 1 máy trạng thái C++** (`begin_ingest -> step_ingest(budget)`) với cơ chế hủy tức thì qua số thế hệ `loadGen`, loại bỏ hoàn toàn hiện tượng đứng hình khi dán dự án hàng nghìn vật thể.
4. **Một Thế Video Đủ Phức Tạp & Hợp Nhất Audit (Single Master Stress Scene):** Thay thế thói quen sinh thêm bài audit rời rạc mỗi khi sửa lỗi bằng **1 Thế Video Tổng Hợp** (`native/benchmarks/master_scene.h`, tỷ lệ `1x / 4x / 16x`) kích hoạt đồng thời mọi năng lực của engine và hợp nhất kiểm chứng vào ma trận tiên đề duy nhất.

---

## 1. HỢP ĐỒNG LÀN SỐ TRẦN TRỤI (NAKED-NUMBER LANE MAP)

### 1.1 Đường ống biên dịch 0-giải-mã (`SceneEntry -> SceneLayout -> OutputItemSpan -> CompiledSpan`)
Thay vì chuyển đổi qua lại giữa 4 struct tường minh có tên trường khác nhau, toàn bộ đường ống không gian giữ nguyên **cùng 4 làn tọa độ `[0..3]` và cùng làn mỏ neo `[anchor]`**:

| Kiểu vô danh | Kích thước | Bản đồ làn (comment-documented + `static_assert`) |
| :--- | :---: | :--- |
| `CompileOptions = MultiArray<double, 2>` | `16B` | `[0]=stageWidth`, `[1]=stageHeight` |
| `CompNode = MultiArray<u32, 5>` | `20B` | `[0]=sourceStart`, `[1]=sourceEnd`, `[2]=topLevelIndex`, `[3]=sequence`, `[4]=depth` |
| `FieldSpan = MultiArray<u32, 5>` | `20B` | `[0]=keyStart`, `[1]=keyEnd`, `[2]=valStart`, `[3]=valEnd`, `[4]=kind` |
| `SceneGroupContext = MultiArray<u32, 20>` | `80B` | `[0..4]=srcStart..depth`, `[5..6]=localZ,stageRootZ`, `[7..16]=localBox,padBox,opacity,borderRadius`, `[17]=isoFlags`, `[18]=blend\|clip\|extra\|positioned`, `[19]=childComposite` |
| `SceneLayout = MultiArray<u64, 7>` | `56B` | `[0..3]=bit_cast<u64>(x,y,w,h)`, `[4]=(memberGC<<32)\|groupCtx`, `[5]=flags(hasGeom\|forceBg\|surface\|topLeft\|autoW\|autoH) \| (comp<<8) \| (edgeBits<<16)`, `[6]=(bit_cast<u32>(ancY)<<32)\|bit_cast<u32>(ancX)` |
| `SceneEntry = MultiArray<u64, 9>` | `72B` | `[0..3]=bit_cast<u64>(x,y,w,h)`, `[4]=(end<<32)\|start`, `[5]=(groupCtx<<32)\|topLevelIdx`, `[6]=orderKey`, `[7]=depth\|(flags<<32)\|(posMode<<40)\|(comp<<48)\|(edgeBits<<56)`, `[8]=(bit_cast<u32>(ancY)<<32)\|bit_cast<u32>(ancX)` |
| `OutputItemSpan = MultiArray<u64, 10>` | `80B` | `[0..3]` sao chép thẳng từ `SceneLayout[0..3]`; `[9]` sao chép thẳng từ `SceneLayout[6]` |
| `CompiledSpan = MultiArray<u64, 8>` | `64B` | `[0..3]` sao chép thẳng từ `OutputItemSpan[0..3]`; `[7]` sao chép thẳng từ `OutputItemSpan[9]` |

### 1.2 Luồng nóng Runtime, Renderer & NNUE (`0` struct giá trị rời rạc mới)
- `UniformJob = MultiArray<u32, 4>` (`16B`, 4 job / 64B cacheline): `[0]=(itemIdx<<16)\|passIdx`, `[1]=(flags<<24)\|(sameRunLen<<16)\|slot`, `[2]=bit_cast<u32>(preParam0)`, `[3]=bit_cast<u32>(preParam1)`.
- `DynFxJob = MultiArray<u64, 2>` (`16B`, 4 job / 64B cacheline): `[0]=hashSeed`, `[1]=itemIdx\|(slot<<16)\|(kind<<32)\|(flags<<40)\|(sameRunLen<<48)`.
- `BlurKernel = MultiArray<u32, 34>` (`136B`, byte-for-byte ABI-identical): `[0]=tapCount\|(levelCount<<8)\|(kernelFlags<<16)`, `[1..33]=bit_cast<u32>(weights[0..32])`.
- `ArtScore = MultiArray<float, 5>` (`20B`): `[0]=overall`, `[1]=rhythm`, `[2]=composition`, `[3]=pacing`, `[4]=typography`.
- `ArtCounts = MultiArray<u16, 7>` (`14B`): `[0]=total`, `[1]=videoImage`, `[2]=text`, `[3]=audio`, `[4]=effect`, `[5]=keyframed`, `[6]=bassReactive`.
- `SlotMut = MultiArray<u64, 2>` (`16B`): `[0]=key`, `[1]=subCheck\|(featureIdx<<32)\|(type<<44)\|(slot<<48)` (hỗ trợ đủ `65,535` slot không cắt bit).
- `EditMove = MultiArray<u64, 2>` (`16B`): `[0]=slot\|(type<<16)\|(propMask<<32)`, `[1]=valueHash`.
- `SlotMutation = MultiArray<u64, 3>` (`24B`): `[0]=slot\|(oldType<<16)\|(newType<<20)\|(action<<24)\|(changedPropsMask<<32)`, `[1]=oldSlotHash`, `[2]=newSlotHash`.

---

## 2. MÁY TRẠNG THÁI NẠP TUẦN TỰ 1 LUỒNG DUY NHẤT (CHUNKED PROGRESSIVE INGESTION)

Trạng thái nạp được biểu diễn bằng 1 tensor vô danh `IngestProgress = MultiArray<u32, 4>` (`16B`, đọc zero-copy từ JS):
- `[0]` `state`: `0=Idle`, `1=ExpandingGroups`, `2=EmittingItems`, `3=ApplyingSlots`, `4=Finalizing`, `5=Done`, `6=Error`
- `[1]` `processed`: số nhóm / vật thể / slot đã hoàn tất trong pha hiện tại
- `[2]` `total`: tổng số mục của pha hiện tại (hoặc `0` khi đang bung nhóm)
- `[3]` `generation`: số thế hệ tăng đơn điệu — nếu người dùng dán dự án mới giữa chừng, `begin_ingest` tăng `generation` và hủy tức thì phiên cũ trong $O(1)$.

**Bất biến Đồng Nhất (Single Codepath Invariant):**
$$\text{load\_sync}(J) \equiv \Big(\text{begin\_ingest}(J);\; \text{while}(\text{step\_ingest}(\infty) \in \{1..4\})\;\{\}\Big)$$
Và với mọi ngân sách $B \in \{1, 8, 16, 64, \infty\}$:
$$\text{Digest}\big(\text{ingest}(J, B)\big) \equiv \text{Digest}\big(\text{load\_sync}(J)\big) \quad \text{(bit-exact 100\%)}$$

Trong `js/render-worker.js`:
- Dự án nhỏ ($\le 64\text{ KiB}$): hoàn tất trong 1 bước (`budget = 0xFFFFFFFF`), 0 độ trễ phụ.
- Dự án lớn ($> 64\text{ KiB}$): chạy `step_load_project(64)` từng lát qua `setTimeout(0)`, phát `PROJECT_LOAD_PROGRESS`, giữ nguyên phản hồi UI/Worker mượt mà kể cả với dự án 4,096 vật thể.

---

## 3. THẾ VIDEO PHỨC TẠP CHUẨN DUY NHẤT & QUY TẮC HỢP NHẤT AUDIT

Thay vì benchmark các khung ảnh giả đơn giản và đẻ thêm bài audit lẻ mỗi khi gặp lỗi:
- [`native/benchmarks/master_scene.h`](file:///c:/Users/84352/Desktop/Video/native/benchmarks/master_scene.h) định nghĩa **1 Thế Video Tổng Hợp** `build_master_video_json(scale)` hội tụ đủ 100% tính năng thực chiến trong cùng một cảnh 1920×1080:
  1. `div` 3D `preserve-3d` (`700x700`, `rotateY: -30deg`) + đĩa xoay `mask-image: radial-gradient` + chữ `"@hoan.naoh"` (`right: 23%, top: 2%`, `padding`, HarfBuzz right-edge lock) + `bottom`/`inline-size`/`block-size` + dual-edge stretch + `tracks.right` trong `div` + text `transform: rotate(10deg)`.
  2. Bộ ba `flex` (`order`, `margin: auto`, `-66px`, `calc()`) + `grid` (`repeat`, `grid-template-areas`, W3C §5.2 `min-inline-size`) + `block` (`position: relative`, `margin: 0 auto`, `aspect-ratio`) + vật thể tầng gốc kiểm chứng Axiom A1 (`margin` bị triệt tiêu ngoài `div`).
  3. Chữ uốn cong `textPath` SVG + chữ lyric đa span (`spans`, `onAdd`, `padding`, `content-box`).
  4. Nhóm cô lập Porter-Duff Boolean (`sweep`, `sweep-add`, `intersect`, `subtract`, `exclude`).
  5. `type: "sequence"` + `transition` (dissolve) + `transitionOut` (blur).
  6. `video` + `path` SVG + `audio` + keyframe đa đường cong (`cubic-bezier`, `spring`, `step`) + chuỗi hiệu ứng GPU (`bloom`, `shake`, `blur`, `zoom`, `flicker`, `filter` + `drop-shadow`).
- **Quy tắc Hợp Nhất Audit:** Mọi hồi quy lỗi phát sinh trong tương lai bắt buộc được sáp nhập trực tiếp vào `master_scene.h` (hoặc bảng chân trị tiên đề tương ứng), KHÔNG tạo thêm các `Round21`, `Round22`, ... rời rạc.

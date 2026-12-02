# Native engine: ownership và hợp đồng thực thi

Tài liệu này mô tả source hiện hành và các invariant cần giữ khi thay đổi engine.
Đây là chuẩn kiến trúc được lưu trong repository; các đề xuất trong ghi chú cũ
không phải bằng chứng rằng tính năng đã được triển khai.

## 1. Nguồn chân lý và ranh giới module

| Dữ liệu / hành vi | Chủ sở hữu | Trách nhiệm của phía còn lại |
| --- | --- | --- |
| JSON đang soạn, lựa chọn UI, đường dẫn tài nguyên | JS editor/project | Gửi snapshot hoặc yêu cầu sửa sang native; không sửa trực tiếp trạng thái đã evaluate |
| Parse, kế thừa template, chuẩn hóa thuộc tính, duration, slot/keyframe | `timeline/project` và `app/manager` | JS nhận compiled snapshot phục vụ UI và việc nạp tài nguyên |
| Vị trí timeline, lịch sử, nội suy, dirty masks, lệnh render | `timeline/position`, `timeline/runtime`, `render` | Adapter gửi thời gian/lệnh; không nội suy lần thứ hai |
| Đồng hồ engine, trạng thái đã clamp, telemetry | `app/shared`, `app/telemetry` | JS đọc kết quả hoặc gọi export điều khiển; không ghi đè bằng giá trị đầu vào chưa chuẩn hóa |
| Volume envelope, quyết định đồng bộ audio/video, DSP | `audio` và compiler native | JS thực hiện play/pause/seek/volume trên API trình duyệt và dựng Web Audio graph từ lịch do native trả về |
| WebGL resources và render pass | `render`, trong WASM của Render Worker | Worker cung cấp canvas, upload các loại tài nguyên cần API browser, chuyển frame hoàn tất về UI |
| Fetch, media decode, DOM, Web Audio, `ImageBitmap`, encoding/mux | Browser adapter | Native dùng bytes/handle hoặc dữ liệu đã decode; không coi browser API là nghiệp vụ timeline |

`js/timeline-engine.js` vẫn có compiled snapshot và media pool để nối editor,
playback, export với browser. Snapshot là dữ liệu dẫn xuất, không phải một compiler
thứ hai. Luồng chính và Render Worker có các WASM instance riêng; chúng không chia
sẻ singleton C++ hoặc WebGL handle. Khi gửi cùng project sang Worker, phải giữ
generation và thứ tự cập nhật nhất quán.

Luồng thực thi:

```text
Editor JSON -> native compile -> native apply/patch timeline
            -> compiled asset descriptions -> browser load/decode -> native resource binding
Time / edit -> native evaluate -> native render passes -> browser present / export
Audio time  -> native sync/envelope -> browser media / Web Audio execution
```

Render Worker hiện là cơ chế song song của browser. Không có hợp đồng về một C++
`RenderThreadPool` hay Lazy SMP. Một lời gọi GLES từ WASM vẫn đi qua binding WebGL
của Emscripten; không mô tả nó là loại bỏ hoàn toàn JavaScript khỏi nền tảng browser.

## 2. Hợp đồng WASM ABI

Layout của các struct chia sẻ thuộc C++. Descriptor ABI cung cấp version, kích
thước, kiểu và offset trường từ `sizeof`/`offsetof`. Main adapter và Worker xác
minh descriptor một lần khi khởi tạo, trước khi tạo các view truy cập struct.
Thiếu field, sai kiểu hoặc version không tương thích phải làm khởi tạo thất bại
rõ ràng, thay vì tiếp tục đọc bộ nhớ theo offset cũ.

Hot path sử dụng chỉ số đã bind. Không parse descriptor, dò export hoặc kiểm tra
version ở từng frame. Khi linear memory tăng, adapter phải tạo lại typed view từ
buffer hiện hành. Con trỏ/texture ID thuộc instance đã tạo ra nó; không chuyển một
con trỏ từ WASM main sang WASM Worker.

Quy tắc cho API mới:

- Dữ liệu đọc chung phải có layout trong descriptor hoặc accessor có hợp đồng rõ.
- Hằng số ngữ nghĩa do native sở hữu phải được export, không chép thêm bảng bitmask
  độc lập vào JS.
- Export nhận JSON/bytes/index từ bên ngoài phải kiểm tra giới hạn và trả lỗi ở
  boundary trước khi ghi vào arena hoặc cấp phát theo kích thước đầu vào.
- Thay layout/ngữ nghĩa không tương thích phải cập nhật version và kiểm thử cả
  trường hợp bridge cũ gặp WASM mới lẫn WASM cũ gặp bridge mới.

Descriptor hiện tập trung vào các layout đã được adapter chuyển sang dùng nó.
Các ABI khác còn dùng accessor hoặc offset cũ cần được di chuyển từng phần; đây
không phải tuyên bố toàn bộ export đã có binding sinh tự động.

## 3. Cold path, hot path và invariant

Cold path gồm parse/compile, nạp hoặc sửa project, nạp asset/font/effect, resize
và khởi tạo context. Tại đây xác nhận dung lượng, số hữu hạn, index/range, loại
media và các tham chiếu; dựng danh sách công việc và metadata dùng lại.

Hot path gồm advance/evaluate, cập nhật các slot thay đổi, pack dữ liệu và phát
lệnh GPU. Nó nhận dữ liệu đã thỏa invariant của compiler. Chỉ loại bỏ một kiểm
tra khi đã xác định nơi thiết lập invariant và có test chứng minh đường đi đó.
Các nhánh quyết định frame có đổi, tài nguyên có sẵn, effect có hoạt động hoặc
cache có trúng vẫn có ý nghĩa nghiệp vụ. Loại bỏ `if`/`for` tự nó không phải mục
tiêu hiệu năng; loop tuyến tính, STL, hàm tự do, OOP và template đều được dùng khi
phù hợp với chi phí và ownership thực tế. `assert` trong debug giúp kiểm invariant.

Các điều kiện cần kiểm thử:

- Compile lỗi phải báo status và không cho frame dùng record chưa hợp lệ.
- Native là nơi duy nhất evaluate timeline và volume; seek/loop/edit cho cùng
  kết quả với evaluate đầy đủ tại cùng thời điểm.
- Dirty update và cache reuse cho kết quả tương đương full rebuild; cache key
  phải bao gồm mọi dữ liệu có thể thay đổi kết quả, kể cả resource generation.
- Nền cơ bản đen luôn tồn tại bên dưới các layer của project; xóa layer authoring
  không được xóa nền cơ bản. Preview/export không tự thêm nền theo phép đoán ở JS.
- Không đọc và ghi cùng render target trong pass yêu cầu ping-pong; resize,
  project replacement và resource update phải vô hiệu cache liên quan.
- Giữ nguyên độ phân giải, timing, thứ tự compositing và nội dung effect khi đo
  tối ưu. CPU submit time, GPU time và present FPS là ba đại lượng khác nhau.

Ưu tiên giảm công việc lặp, allocation và copy đã đo được. Không giả định mọi
struct vừa L1, mọi truy vấn là O(1), mọi alignment loại false sharing, hay một
biểu thức SIMD tương ứng một chu kỳ CPU. Các tuyên bố đó cần dữ liệu đo và điều
kiện áp dụng cụ thể. `qwave.h`/`wave.h` là cấu trúc/toán học trên máy cổ điển;
tên gọi “quantum” không phải hợp đồng correctness hoặc hiệu năng.

## 4. Vòng đời và giới hạn instance

Hiện tại một WASM instance sở hữu một `EngineManager`, `Position`, `VM`,
`FlowArena`, các registry và trạng thái `Render` tĩnh. Một instance không hỗ trợ
hai project/context đang hoạt động đồng thời. Để cách ly hoàn toàn hai engine,
tạo hai WASM instance/Worker; không gọi cùng singleton từ nhiều thread C++.

`EngineManager::beginTimeline()` làm reset project trước khi apply timeline mới.
`Render::reset_project_state()` xóa binding theo slot, text flow, unit/spec arena,
history/cache của frame và audio script; giữ các resource texture đã preload.
`FlowArena::clear()` tăng epoch để vô hiệu dữ liệu theo generation. Đây là reset
project, không phải destructor cho toàn bộ WebGL context.

`Render::release_transient_fbos()` giải phóng render target tạm. Font, texture và
registry/cache cấp session có vòng đời dài hơn project. `VM::clear()` không được
gọi tùy tiện khi các control/effect còn giữ tape ID. VM và registry có capacity;
việc giữ chúng qua nhiều lần edit cần được tính trong test dài hạn và chính sách
thu hồi sau này. Chưa có API teardown toàn bộ native context; tái tạo Worker/WASM
là ranh giới cách ly đầy đủ hiện tại.

Tác vụ asset bất đồng bộ phải gắn với request/project generation. Kết quả từ
project đã thay thế không được bind vào slot của project mới; bitmap bị bỏ phải
được đóng và callback cũ không được xóa request mới cùng URL. Kiểm tra này nằm ở
asset completion, không nằm trong vòng render.

Nếu cần nhiều context trong cùng WASM, bước tiếp theo là chuyển tài nguyên về
`EngineContext`/`RenderContext` với owner và destructor rõ, kèm test hai instance
và teardown. Không tuyên bố đã hỗ trợ chỉ vì bọc singleton bằng một struct mới.

## 5. Kiểm chứng và benchmark

Xem [harness benchmark](benchmarks/README.md). Build benchmark/test được phép tạo
artifact riêng; không được tự publish đè runtime đang phục vụ ứng dụng. Logic
correctness và benchmark phải chạy trước bước publish sản phẩm.

Mỗi báo cáo cần source fingerprint, trạng thái git, toolchain/flags, máy,
fixture, warmup, số mẫu, đơn vị, mẫu thô và phương pháp tổng hợp. So sánh A/B phải
dùng cùng workload và cấu hình. Không gắn kết quả cũ với source mới hoặc diễn
giải số vòng evaluate/giây thành FPS đồ họa.

Để kết luận về Hotel Room, đo thêm preview/export tại cùng resolution, thời
điểm và asset/effect sẵn sàng. Ghi rõ browser/GPU, VSync, headless/software GPU,
cold/warm cache và thời gian frame p50/p95. Một microbenchmark nhanh hơn không
chứng minh FPS tốt hơn; báo cáo cả trường hợp hồi quy hoặc chưa đo được.

## 6. Bản đồ source

- `app/`: exports, engine manager, project/undo, config/style, shared state, telemetry.
- [core/](core/README.md): containers, math, VM, controls và giới hạn dùng chung.
- [timeline/](timeline/README.md): project compiler, position, runtime và transfer.
- [render/](render/README.md): GPU state, batching, frame planner, renderer.
- [effect/](effect/README.md): registry, graph, fusion và effect math.
- [text/](text/README.md): font, shaping/layout, flow và step arenas.
- [audio/](audio/README.md): DSP, media sync và music script.
- [cache/](cache/README.md): key, computation cache và GPU surface table.
- `geom/`, `io/`, `property/`: hình học/dirty regions, tài nguyên và property blocks.

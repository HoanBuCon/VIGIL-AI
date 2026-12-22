# Kế hoạch refactor: VIGIL Classroom + VIGIL One

- Nhánh làm việc: `refactor/codebase`, tách từ DEV `6feca46`.
- Bản an toàn: nhánh `backup-pre-refactor` (= `6feca46`) và nhánh `backup` (= `74fa844`, bản trước khi có AI). Không di chuyển hay xóa hai nhánh này.
- Ngày lập: 2026-12-07.

## Mục tiêu

Làm codebase gọn và dễ bảo trì hơn **mà hệ thống vẫn chạy y như cũ.**
- Không đổi ngưỡng.
- Không đổi kết quả trên 3 video demo.
- Không đổi API mà dashboard và VIGIL One đang gọi.

Mọi thay đổi chức năng (xóa endpoint, xóa tính năng cũ) đều chờ người dùng quyết ở mục **Câu hỏi mở**.

## Hiện trạng (khảo sát ngày 2026-12-07)

| Khu vực | Quy mô | Vấn đề chính |
|---|---|---|
| `classroom_monitor/` (VIGIL Classroom) | 62 file, ~17 nghìn dòng | **Pipeline cũ vẫn gọi được:** `video_processor` → `event_engine` → `behavior_tracker` → `score_accumulator`, `live_event`, `room_context`, `ClassroomDetector`. Chúng được dùng qua `/api/v1/inference` và `python -m classroom_monitor`. `__init__.py` re-export các module cũ này. |
| | | **`demo/runtime.py`** (1.509 dòng) có vòng xử lý khung trùng với `demo/runner.py` (586 dòng). |
| | | **`config.py`** trộn `ClassroomConfig` cũ với `resolve_runtime_config` đang dùng. |
| | | **Module thử nghiệm** `worker_node`, `rtsp_reader`, `behavior_signals` chỉ có script benchmark và test dùng. |
| `exam_monitor/` (VIGIL One) | 18 file, ~5,9 nghìn dòng | **`app.py`** (2.273 dòng, desktop cũ, chỉ chạy khi có `--legacy`) và **`candidate_app.py`** (851 dòng) mỗi bên tự định nghĩa widget Tk riêng. |
| | | **`engine.py`** (890 dòng): `GazeAnalyzer` khoảng 700 dòng gộp chung các phần mặt/mắt/đầu/nói chuyện. |
| `storage/` (dùng chung) | ~20 file | **`repositories.py`** (1.380 dòng) chứa 15 lớp repository. |
| | | **`one_analysis.py`** (878), **`one_service.py`**, `one_live.py`, `one_video.py` là phần phân tích VIGIL One phía Hub, ranh giới giữa các file chưa rõ. |
| `api/` | 24 file | **`routes/inference.py`** tự ghi chú là [LEGACY / DEPRECATED] và dashboard không gọi tới. |
| | | **`routes/data_workbench.py`** (887 dòng) có route chứa nhiều logic. |
| Gốc repo | | Có 5 file `.py` ở gốc: `vigil.py` là lối vào chính, `main.py` và `server.py` được nó gọi, `eyes.py` là chương trình ASCII donut không liên quan, `vigil_build.py`. |
| | | `docs/` có hơn 40 báo cáo, nhiều báo cáo đã cũ so với commit hiện tại. |

**Phụ thuộc chéo:**
- `classroom_monitor` và `exam_monitor` **không import lẫn nhau**. Điều này tốt, cần giữ nguyên.
- `classroom_monitor/demo/*` import `storage`: lớp lõi không phụ thuộc DB, chỉ lớp demo/adapter.
- `exam_monitor` không import `storage` hay `api`.

**Test:** 631 test (pytest), chạy khoảng 2 phút 15 giây. Không có CI. Chạy tay bằng lệnh:
`venv/Scripts/python.exe -m pytest -q -p no:cacheprovider`

## Nguyên tắc an toàn (áp dụng cho mọi task)

1. **Lưới an toàn trước, sửa sau.** Phase 0 phải xong trước mọi thay đổi code.
2. **Không đổi hành vi.** Mỗi task phải giữ:
   - (a) toàn bộ pytest xanh;
   - (b) kết quả golden của 3 phòng giống hệt bản gốc (cùng sự cố, cùng ghế, cùng mốc thời gian, cùng điểm TP/FP/FN);
   - (c) danh sách route OpenAPI không đổi, trừ task xóa endpoint đã được duyệt.
3. **Một task bằng một commit nhỏ** trên `refactor/codebase`. Không gộp nhiều task vào một commit.
4. **Di chuyển code thì để lại shim.** Đường dẫn import cũ re-export từ vị trí mới cho tới Phase 5. Trước khi di chuyển một symbol, chạy phân tích ảnh hưởng (`gitnexus impact`/`context` hoặc `git grep`).
5. **Xóa code chỉ khi đã chứng minh không còn ai gọi:** không có import, không có route mà dashboard gọi, không có lệnh trong `.bat`/`.ps1`/`.spec`. Riêng các phần **người dùng còn có thể nhìn thấy** phải chờ duyệt: endpoint, lối vào CLI, `--legacy`.
6. **Không đụng dữ liệu:**
   - Không ghi vào `data/*.db` thật. Chạy golden bằng DB tạm.
   - Không commit DB, video, checkpoint, `assets/*.mp3` hay `data/candidate/`.
   - Không dùng `git add .`.
7. **Checkpoint sau mỗi phase:** pytest, golden, khởi động Hub bằng `start_vigil.bat` ở cổng 8001, `/demo` chạy Live phòng 01, VIGIL One chạy `python vigil.py --sim`. Sau đó dừng lại để người dùng xem.
8. **Chỉ merge vào DEV sau checkpoint cuối, khi người dùng đồng ý.** Nếu một phase hỏng thì `git revert` commit của phase đó. Nhánh backup là đường lui cuối cùng.

## Quyết định kiến trúc

- **Giữ ranh giới 3 khối:** `classroom_monitor` (Classroom), `exam_monitor` (One client) và khối nền dùng chung `storage` + `api`. Chưa đổi tên package, vì đổi tên gây rủi ro lớn mà lợi ích nhỏ.
- **Tách file lớn bằng cách tạo package con, giữ API công khai cũ.** Ví dụ `storage/repositories.py` thành `storage/repositories/` có `__init__.py` re-export, để mọi `from storage.repositories import X` vẫn chạy.
- **Code cũ nhưng người dùng còn nhìn thấy:**
  - `/inference` và `python -m classroom_monitor`: chỉ xóa khi được duyệt (câu hỏi Q1).
  - `exam_monitor/app.py` (`--legacy`): giữ lại, chỉ tách nhỏ và dùng chung widget (câu hỏi Q2).
- **Golden test lấy chính các script hiện có làm chuẩn:**
  - Classroom: `run_demo_scratch.py` và `eval_demo_gt.py`.
  - VIGIL One: chạy `GazeAnalyzer` trên một chuỗi khung hình cố định, hoặc trên nguồn mô phỏng `--sim`.

## Danh sách task

Chi tiết tiêu chí nghiệm thu từng task nằm trong `tasks/todo.md`.

### Phase 0: Lưới an toàn
- [x] T1. Golden Classroom: script chụp và so kết quả 3 phòng + ROI v2 (full-frame, imgsz 1280).
- [x] T2. Golden VIGIL One: chụp đầu ra `GazeAnalyzer`/`EventDetector` trên một chuỗi khung cố định.
- [x] T3. Snapshot bề mặt: danh sách route OpenAPI, danh sách symbol public của `classroom_monitor` và `storage`.
- **Checkpoint 0:** golden chạy được 2 lần liên tiếp với kết quả giống hệt nhau (tất định).

### Phase 1: Dọn code cũ của Classroom (an toàn, không ai gọi)
- [x] T4. Tách `config.py`: phần runtime đang dùng sang `runtime_config.py`, `ClassroomConfig` cũ ở lại và được re-export.
- [x] T5. Gọn `classroom_monitor/__init__.py`: chỉ export API đang dùng. Lối vào cũ phải import thẳng module.
- [x] T6. Gom các module thử nghiệm (`worker_node`, `rtsp_reader`, `behavior_signals`) vào `classroom_monitor/experimental/`, có shim.
- [x] T7. *(chờ Q1)* Xóa pipeline cũ: `inference` router, `video_processor`, `event_engine`, `behavior_tracker`, `score_accumulator`, `live_event`, `room_context`, `ClassroomDetector`, `__main__`, cùng test của chúng.
- **Checkpoint 1:** đạt (2026-12-08). Hub khởi động, `/inference` trả 404, Live phòng 01: 0 cảnh báo, không lỗi.

### Phase 2: Lõi Classroom
- [x] T8. Rút vòng xử lý một khung (pipeline → evidence → sự cố → sự kiện) thành một hàm dùng chung cho `runner` và `runtime`.
- [x] T9. Tách `demo/runtime.py`: worker Live, worker Replay, trạng thái/sự kiện thành các module riêng. `DemoRuntime` giữ nguyên làm lớp mặt tiền.
- [x] T10. Tách `head_pose_provider.py` (724 dòng): phần provider tách khỏi phần cắt ảnh đầu.
- **Checkpoint 2:** đạt (2026-12-08). Live thật trên `/demo`: phòng 01 và 02 (chạy cùng lúc) 0 cảnh báo; phòng 03: 10 đúng / 0 sai / sót 1 (2 ca vào đoạn UNSURE); ROI v2: 12 đúng / 0 sai / 0 sót.

### Phase 3: VIGIL One
- [x] T11. Tạo `exam_monitor/ui/widgets.py` cho widget Tk dùng chung giữa `app.py` và `candidate_app.py`.
- [x] T12. Tách `exam_monitor/app.py` theo từng trang hoặc panel. `ExamMonitorApp` giữ nguyên.
- [x] T13. Tách `GazeAnalyzer` thành các bộ phân tích con (mặt/mắt, đầu, miệng/nói, vật thể) với API giữ nguyên. Golden T2 phải khớp.
- [x] T14. Làm rõ ranh giới `storage/one_*`: phân tích, live, video, service. Chỉ di chuyển code, không đổi luồng xử lý.
- **Checkpoint 3:** chạy `vigil.py --sim` từ đầu tới cuối: thí sinh vào thi, Hub phân tích, giám thị xem.
  - Đạt (2026-12-08), trên bản copy `vigil_demo.db` và thư mục bằng chứng tạm: thí sinh giả lập (`scripts/one_fake_client.py --join DTC --video .qa/left_turn_case.avi`) vào thi, gửi 120 khung; Hub phân tích SERVER, phiên COMPLETED, 2 sự kiện ONE_HEAD_TURN kèm clip + ảnh, video phiên được ghép. App thí sinh (`vigil.py --one-only --sim`) khởi động 15 s không lỗi. Chưa bấm tay qua giao diện giám thị.

### Phase 4: Khối dùng chung (storage / api)
- [x] T15. Chuyển `storage/repositories.py` thành package, mỗi nhóm repository một file, có re-export.
- [~] T16. Làm mỏng `api/routes/data_workbench.py`: logic chuyển xuống `storage/data_workbench_service.py`.
  - **Thu hẹp (2026-12-08):** không làm. Phần lớn code trong route là đổi object DB thành JSON (thuộc tầng API); dời xuống service lợi ít, dễ làm lệch phản hồi, và data workbench không nằm trong luồng demo.
- [x] T17. *(chờ Q3)* Dọn lối vào ở gốc repo (`eyes.py`), dọn `requirements.txt`, chuyển báo cáo cũ vào `docs/archive/`.
- **Checkpoint 4:** đạt (2026-12-08): 627 test, golden Classroom + One khớp.

### Phase 5: Hoàn tất
- [x] T18. Bỏ các shim không còn ai dùng. Cập nhật import trong code và test sang đường dẫn mới.
- [x] T19. Cập nhật tài liệu kiến trúc (`docs/ARCHITECTURE.md` mới, ngắn) và README.
- **Checkpoint cuối:** đạt (2026-12-08): 627 test, golden khớp, Hub chạy, Live ROI v2: 14 đúng / 0 sai / sót 1, app thí sinh `--sim` chạy 15 s không lỗi. Chờ người dùng duyệt rồi mới merge vào DEV.

## Rủi ro và cách giảm

| Rủi ro | Mức | Cách giảm |
|---|---|---|
| Kết quả demo bị đổi âm thầm (thứ tự xử lý, phép làm tròn, seed) | Cao | Golden T1 so từng sự cố. Chạy golden 2 lần ở Checkpoint 0 để chứng minh tính tất định. |
| Import vòng tròn khi tách file | Trung bình | Tách theo hướng phụ thuộc một chiều. Chạy `python -c "import api.main"` và pytest sau mỗi task. |
| Đường dẫn import trong `.spec`, `.bat`, script hoặc test bị hỏng | Trung bình | Dùng shim. Chạy `git grep` trên cả `*.bat`, `*.ps1`, `*.spec` trước khi di chuyển. |
| VIGIL One khó test tự động (Tkinter, webcam) | Trung bình | Golden T2 ở tầng engine. Smoke test bằng `--sim` thủ công ở checkpoint. |
| Xóa nhầm thứ người dùng còn cần | Cao | Mọi thao tác xóa đều có câu hỏi mở. Có nhánh backup và một commit cho mỗi task để `git revert`. |
| Lỗi CUDA "misaligned address" khi chạy Live 2 phòng song song: gặp 1 lần lúc phòng thứ hai bấm Start trong khi phòng đầu còn khởi động; thử lại cả bản trước refactor lẫn bản refactor đều không tái hiện | Trung bình | Không do refactor gây ra (lúc có lúc không, nghi do các luồng dùng chung model YOLO trên GPU). Xử lý riêng ngoài đợt refactor: khóa suy luận hoặc mỗi phòng một model. |
| Không có CI | Thấp | Chạy pytest và golden bằng tay ở mỗi task. Không thêm lại CI (yêu cầu của người dùng). |

## Câu hỏi mở — đã quyết (2026-12-07)

- **Q1.** Xóa hẳn pipeline cũ của Classroom (`/api/v1/inference/*` và `python -m classroom_monitor`)? Dashboard hiện không gọi tới chúng. Đề xuất: **xóa**. → **Quyết: xóa hẳn.**
- **Q2.** Giữ desktop VIGIL One cũ (`vigil.py --legacy`, `exam_monitor/app.py`)? Đề xuất: **giữ** và chỉ tách nhỏ, vì nó dùng để so sánh. → **Quyết: giữ và tách nhỏ.**
- **Q3.** Xóa `eyes.py` (chương trình ASCII donut), chuyển `classroom_training/` (huấn luyện 5 lớp gian lận ngữ nghĩa cũ) và các báo cáo cũ trong `docs/` vào thư mục archive? Đề xuất: **chuyển vào archive**, không xóa. → **Quyết: chuyển vào archive.**
- **Q4.** Phạm vi có gồm cả JavaScript của dashboard không (`data_workbench.js` 2.178 dòng, `demo.js`, `calibration.js`)? Đề xuất: **chưa làm** trong đợt này. → **Quyết: để đợt sau.**

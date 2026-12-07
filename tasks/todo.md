# Refactor: danh sách task

Kế hoạch chi tiết: `tasks/plan.md`. Nhánh làm việc: `refactor/codebase`.

**Điều kiện mặc định cho mọi task:**
- `venv/Scripts/python.exe -m pytest -q -p no:cacheprovider` xanh.
- `golden check` khớp: script sẽ có ở T1/T2.
- Snapshot route không đổi: script sẽ có ở T3.
- Mỗi task đúng 1 commit.

---

## Phase 0: Lưới an toàn

### T1. Golden Classroom
**Mô tả:** tạo `scripts/refactor_golden.py` với hai lệnh `capture` và `check`.
- Chạy `run_demo_scratch` full-frame cho classroom-01/02/03 và CLASSROOM-03-V2, dùng DB tạm.
- Chuẩn hóa sự cố thành danh sách sắp xếp theo `(room, seat, type, start_ms, end_ms, peak_risk)`, rồi chấm bằng `eval_demo_gt`.
- Lưu snapshot vào `tests/golden/classroom.json`. Đây là file nhỏ, được commit.

**Tiêu chí nghiệm thu:**
- [ ] `capture` tạo snapshot. Chạy `check` ngay sau đó báo khớp 100%.
- [ ] Sửa thử một ngưỡng thì `check` báo khác và chỉ ra đúng sự cố bị đổi. Sau khi thử phải hoàn tác thay đổi ngưỡng.
- [ ] Không ghi vào `data/*.db` hay `data/demo_runs`.

**Trạng thái (2026-12-07):** xong; chưa thử phép sửa ngưỡng để xem `check` báo khác.

**Phạm vi:** S. File: `scripts/refactor_golden.py`, `tests/golden/classroom.json`.

### T2. Golden VIGIL One
**Mô tả:** chụp đầu ra của `GazeAnalyzer` và `EventDetector` trên một chuỗi khung cố định.
- Nguồn khung: một video ngắn có sẵn, hoặc nguồn mô phỏng `--sim` với seed cố định.
- Đầu ra được chụp: hướng, điểm số, sự kiện. Lưu vào `tests/golden/one.json`.

**Tiêu chí nghiệm thu:**
- [ ] Hai lần chạy liên tiếp cho kết quả giống hệt (sai số float ≤ 1e-6).
- [ ] Có lệnh `check` tương tự T1.

**Phạm vi:** S. Phụ thuộc: không.

### T3. Snapshot bề mặt API
**Mô tả:**
- Xuất danh sách `(method, path)` từ `api.main.app.openapi()`.
- Xuất danh sách symbol public (`__all__` hoặc tên không bắt đầu bằng `_`) của `classroom_monitor`, `storage`, `exam_monitor`.
- Lưu vào `tests/golden/surface.json`. Thêm test pytest so sánh với snapshot này.

**Tiêu chí nghiệm thu:**
- [ ] Test chạy xanh trên code hiện tại.
- [ ] Xóa thử một route thì test đỏ.

**Phạm vi:** S.

### Checkpoint 0
- [x] T1–T3 đã commit (2026-12-07). Golden chạy 2 lần cho kết quả giống hệt nhau.
- [ ] Người dùng xem qua trước khi sang Phase 1.

---

## Phase 1: Dọn code cũ của Classroom

### T4. Tách `config.py`
**Mô tả:**
- Chuyển `resolve_runtime_config` cùng các hằng runtime sang `classroom_monitor/runtime_config.py`.
- `config.py` re-export các symbol đó, nên đường dẫn import cũ vẫn chạy.

**Tiêu chí nghiệm thu:**
- [ ] `git grep resolve_runtime_config` vẫn import được từ cả hai đường dẫn.
- [ ] Golden khớp.

**Phụ thuộc:** Checkpoint 0. **Phạm vi:** S.

### T5. Gọn `classroom_monitor/__init__.py`
**Mô tả:**
- Bỏ re-export các module cũ: `VideoProcessor`, `EventEngine`, `ClassroomDetector`.
- Chỗ nào đang dùng các symbol này thì đổi sang import trực tiếp từ module.

**Tiêu chí nghiệm thu:**
- [ ] `import classroom_monitor` không còn kéo theo các module cũ (kiểm bằng `sys.modules`).
- [ ] Snapshot bề mặt được cập nhật có chủ đích, kèm ghi chú trong commit message.

**Phạm vi:** S.

### T6. Gom module thử nghiệm
**Mô tả:**
- Chuyển `worker_node`, `rtsp_reader`, `behavior_signals` vào `classroom_monitor/experimental/`.
- Để lại shim ở vị trí cũ.

**Tiêu chí nghiệm thu:**
- [ ] `scripts/benchmark_10_20_rooms.py` và test liên quan chạy được.
- [ ] Golden khớp.

**Phạm vi:** S–M.

### T7. Xóa pipeline cũ *(chỉ làm khi Q1 = xóa)*
**Mô tả:**
- Xóa router `api/routes/inference.py` và dòng `include_router` tương ứng.
- Xóa `classroom_monitor/__main__.py`, `video_processor.py`, `event_engine.py`, `behavior_tracker.py`, `score_accumulator.py`, `live_event.py`, `room_context.py`.
- Xóa lớp `ClassroomDetector` cùng nhánh `semantic` trong `detector.py`.
- Xóa test dành riêng cho các phần trên.

**Tiêu chí nghiệm thu:**
- [ ] `git grep` không còn tham chiếu nào, kể cả trong `.bat`, `.ps1`, `.spec`, `docs/DEMO_RUNBOOK*`.
- [ ] Snapshot route chỉ mất nhóm `/inference`.
- [ ] Golden khớp.

**Phạm vi:** M. Có thể chia làm 2 commit: xóa API, rồi xóa module.

### Checkpoint 1
- [ ] pytest và golden đạt.
- [ ] Hub `start_vigil.bat --hub-only --port 8001` khởi động được, `/demo` chạy Live phòng 01.

---

## Phase 2: Lõi Classroom

### T8. Hàm xử lý một khung dùng chung
**Mô tả:**
- Viết `classroom_monitor/demo/frame_step.py` gồm các bước: `process_frame` → buffer evidence → kích hoạt clip/snapshot → tạo bản ghi sự kiện.
- `runner.py` và `runtime.py` cùng gọi hàm này thay cho hai bản code trùng nhau.

**Tiêu chí nghiệm thu:**
- [ ] Golden full-frame khớp, vì đường chạy full-frame dùng `runner`.
- [ ] Bản mô phỏng Live (`run_demo_live_sim`, phòng 03) cho kết quả như trước, có lưu số liệu trước và sau.
- [ ] Số dòng trùng giữa `runner.py` và `runtime.py` giảm rõ.

**Phạm vi:** M. File: `frame_step.py`, `runner.py`, `runtime.py`, test.

### T9. Tách `demo/runtime.py`
**Mô tả:** tách thành các module riêng:
- `runtime_live.py`: worker Live, bao gồm `RealtimePacer`.
- `runtime_replay.py`: worker Replay.
- `runtime_state.py`: `DemoStatus`, `DemoState`, phát sự kiện.

`DemoRuntime` vẫn nằm ở `runtime.py` làm lớp mặt tiền.

**Tiêu chí nghiệm thu:**
- [ ] `api/routes/demo.py` không phải sửa.
- [ ] `runtime.py` còn dưới 500 dòng.
- [ ] Test `test_demo_system_integration` xanh.

**Phạm vi:** M.

### T10. Tách `head_pose_provider.py`
**Mô tả:** tách `HeadCropExtractor` và phần chọn provider ra khỏi phần cài đặt SixDRepNet. API giữ nguyên.

**Tiêu chí nghiệm thu:**
- [ ] Golden khớp.
- [ ] Test head pose xanh.

**Phạm vi:** S–M.

### Checkpoint 2
- [ ] pytest và golden đạt.
- [ ] Live thật trên `/demo` cho phòng 01, 02, 03 và ROI v2. Số sự cố khớp với lần chạy trước refactor (trong biên dao động do bỏ khung).

---

## Phase 3: VIGIL One

### T11. Widget Tk dùng chung
**Mô tả:**
- Tạo `exam_monitor/ui/widgets.py` gồm `Card`, `PillButton`, `OptionToggle`, `Button`.
- `app.py` và `candidate_app.py` import từ file này.

**Tiêu chí nghiệm thu:**
- [ ] Giao diện hai app hiển thị như cũ. Kiểm tra bằng ảnh chụp màn hình `--sim` trước và sau.
- [ ] Test One xanh.

**Phạm vi:** S.

### T12. Tách `exam_monitor/app.py`
**Mô tả:** tách theo từng trang hoặc panel thành các module trong `exam_monitor/ui/`. `ExamMonitorApp` vẫn là lớp chính, `main.py` không phải sửa.

**Tiêu chí nghiệm thu:**
- [ ] `vigil.py --legacy --sim` chạy được, đủ các trang.
- [ ] Không file nào dài quá 800 dòng.

**Phạm vi:** M–L. Có thể chia thành nhiều commit, mỗi commit một trang.

### T13. Tách `GazeAnalyzer`
**Mô tả:**
- Tách các bộ phân tích con thành module riêng trong `exam_monitor/analysis/`.
- `GazeAnalyzer` giữ nguyên chữ ký hàm và kết hợp các bộ phân tích con.
- `OverlayRenderer` chuyển sang `exam_monitor/overlay.py`, có shim.

**Tiêu chí nghiệm thu:**
- [ ] Golden T2 khớp.
- [ ] `storage/one_analysis.py` không phải sửa.

**Phạm vi:** M.

### T14. Ranh giới `storage/one_*`
**Mô tả:**
- Ghi docstring trách nhiệm cho từng module.
- Chuyển các hàm đặt nhầm chỗ sang đúng module (ví dụ `cut_clip` sang `one_video`), có re-export.

**Tiêu chí nghiệm thu:**
- [ ] Test One xanh.
- [ ] Snapshot route không đổi.

**Phạm vi:** S–M.

### Checkpoint 3
- [ ] `vigil.py --sim` chạy trọn luồng: thí sinh vào thi, Hub phân tích, giám thị xem sự kiện và video.
- [ ] Golden T1 và T2 khớp.

---

## Phase 4: Khối dùng chung

### T15. `storage/repositories/` thành package
**Mô tả:**
- Tách thành 5–6 file: `core` (site/room/camera/seat), `session_event`, `review_audit`, `media`, `dataset`, `stats`.
- `__init__.py` re-export toàn bộ 15 lớp repository.

**Tiêu chí nghiệm thu:**
- [ ] Mọi `from storage.repositories import X` vẫn chạy.
- [ ] Snapshot bề mặt khớp.

**Phạm vi:** M.

### T16. Làm mỏng route data workbench
**Mô tả:** chuyển logic nghiệp vụ trong `api/routes/data_workbench.py` xuống service. Route chỉ còn nhiệm vụ đọc request và gọi service.

**Tiêu chí nghiệm thu:**
- [ ] Response của các endpoint giữ nguyên: kiểm bằng test API hiện có, thêm test nếu còn thiếu.

**Phạm vi:** M.

### T17. Dọn gốc repo *(chờ Q3)*
**Mô tả:**
- `eyes.py`: xóa hoặc chuyển vào archive.
- `classroom_training/` và các báo cáo cũ trong `docs/`: chuyển vào `archive/` hoặc `docs/archive/`.
- `requirements.txt`: chỉ bỏ những gói đã chứng minh không còn import, trực tiếp hay qua thư viện khác.

**Tiêu chí nghiệm thu:**
- [ ] `pip install -r requirements.txt` trên venv sạch không bắt buộc, nhưng `pip check` phải không báo lỗi.
- [ ] Hub và One vẫn khởi động được.

**Phạm vi:** S.

### Checkpoint 4
- [ ] pytest, golden và smoke test Hub/One đạt.

---

## Phase 5: Hoàn tất

### T18. Bỏ shim
**Mô tả:** cập nhật import trong code, test và script sang đường dẫn mới, rồi xóa shim.

**Tiêu chí nghiệm thu:**
- [ ] `git grep` không còn import qua đường dẫn cũ.
- [ ] pytest và golden đạt.

### T19. Tài liệu
**Mô tả:**
- Viết `docs/ARCHITECTURE.md` ngắn: sơ đồ module, luồng xử lý khung hình, ranh giới các khối.
- Cập nhật README: lối vào, cách chạy golden.

### Checkpoint cuối
- [ ] Đạt toàn bộ: pytest, golden T1/T2, snapshot bề mặt, Live `/demo` 3 phòng, `vigil.py --sim`.
- [ ] Người dùng duyệt rồi mới merge `refactor/codebase` vào DEV và push.

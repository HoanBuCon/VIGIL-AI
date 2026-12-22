# VIGIL AI: kiến trúc mã nguồn

Cập nhật 2026-12-08, sau đợt refactor (`tasks/plan.md`). Tài liệu này mô tả **nơi code nằm** và **luồng chạy**. Cách vận hành xem README và `docs/DEMO_RUNBOOK_VIGIL_HUB.md`.

## Ba khối

```
vigil.py / start_vigil.bat      lối vào duy nhất: Hub (website) + app VIGIL One
│
├── classroom_monitor/          VIGIL Classroom: camera lớp học → sự cố theo ghế
├── exam_monitor/               VIGIL One: app trên máy thí sinh (+ bộ phân tích dùng chung với Hub)
└── api/ + storage/ + dashboard/  VIGIL Hub: FastAPI, SQLite, giao diện web
```

`classroom_monitor` và `exam_monitor` **không import lẫn nhau**. `storage` không import `api`. Lõi của `classroom_monitor` không phụ thuộc DB; chỉ lớp `classroom_monitor/demo/` gọi `storage`.

## VIGIL Classroom (`classroom_monitor/`)

Luồng một khung hình (`pipeline/srs_v2_pipeline.py`, `SRSv2Pipeline.process_frame`):

```
detector.PoseClassroomDetector (YOLO11n-Pose, imgsz 1280)
  → seat_manager.SeatManager           người → ghế (điểm giữa hai vai, loại hàng trên/dưới, nhân viên đi ngang)
  → head_pose/                         SixDRepNet hoặc heuristic, theo lịch ~5 Hz/ghế, có gate + baseline
  → observation_extractor              yaw/pitch, nghiêng thân, vị trí tay, số người
  → temporal_episode_engine            CANDIDATE → ACTIVE → ENDED (hysteresis, grace)
  → behavior_pattern_engine            liếc bài, chụm đầu, nhìn sang bạn, rời ghế...
  → behavior_model/pair_monitor        mô hình GRU cặp bàn (tín hiệu phụ cho chụm đầu)
  → seat_risk_tracker                  điểm rủi ro 0–100 → sự cố
```

| Thư mục / file | Vai trò |
|---|---|
| `runtime_config.py` | `resolve_runtime_config`: nguồn duy nhất của ngưỡng runtime (CLI và web cùng dùng) |
| `config.py` | `ClassroomConfig` (cấu hình detector/đường dẫn model) |
| `head_pose/` | `base` (kiểu dữ liệu), `crop`, `heuristic`, `sixdrepnet_provider`, `gates` (gate mẫu, baseline yaw/offset), `factory` |
| `behavior_model/` | Dữ liệu khung xương (NTU → góc camera lớp), ST-GCN/GRU từng ghế (chưa gắn vào Live), mô hình cặp bàn (đang dùng) |
| `demo/` | Adapter chạy pipeline: `runner.py` (CLI, xử lý đủ khung), `runtime.py` (`DemoRuntime`, web) |
| `demo/frame_step.py` | Bước dùng chung CLI + web: chạy pipeline, ghi sự cố + clip + ảnh |
| `demo/runtime_live.py`, `runtime_replay.py`, `runtime_state.py`, `runtime_persistence.py` | Worker Live/Replay, trạng thái, ghi DB của `DemoRuntime` |
| `experimental/` | Worker nhiều camera, RTSP, tín hiệu MVP: chỉ benchmark dùng |

## VIGIL One (`exam_monitor/`)

| File / thư mục | Vai trò |
|---|---|
| `candidate_app.py` | App thí sinh (mặc định): vào thi bằng mã + PIN, gửi video lên Hub |
| `app.py` + `ui/` | App desktop cũ (`vigil.py --legacy`): `ExamMonitorApp` ghép các mixin `ui/shell`, `pages`, `session`, `review`, `hub` |
| `ui/widgets.py` | Widget Tk dùng chung |
| `engine.py` | `GazeAnalyzer`: MediaPipe mặt/mống mắt, gọi các hàm trong `analysis/` |
| `analysis/` | `eye_gaze`, `head_pose` (solvePnP), `mouth` (nói chuyện), `objects`, `face`, `fallback`, `status` |
| `overlay.py` | Vẽ kết quả lên khung hình |
| `events.py` | `EventDetector`: tín hiệu → sự kiện (thời gian duy trì, cooldown) |

Phía Hub, `storage/one_analysis.py` chạy **cùng** `GazeAnalyzer` + `EventDetector` trên video thí sinh gửi lên. `one_video.py` lưu đoạn video, ghép và cắt clip; `one_live.py` giữ khung xem trực tiếp; `one_service.py` lo phiên thi, ghép thiết bị và tín hiệu.

## Hub (`api/`, `storage/`, `dashboard/`)

- `api/main.py` đăng ký router (`api/routes/*`), phục vụ trang web trong `dashboard/`.
- `storage/repositories/` (package): `core` (site/phòng/camera/ghế), `sessions` (phiên, sự kiện, episode), `review`, `workers`, `statistics`, `media`, `datasets`.
- `storage/*_service.py`: nghiệp vụ (kỳ thi online, giám thị, review, báo cáo).

## Lưới an toàn khi sửa code

| Lệnh | Kiểm tra gì |
|---|---|
| `venv\Scripts\python.exe -m pytest -q -p no:cacheprovider` | Toàn bộ test (627 lúc viết) |
| `venv\Scripts\python.exe scripts\refactor_golden.py check all` | Sự cố của 3 phòng demo + ROI v2 và đầu ra VIGIL One phải khớp snapshot `tests/golden/` (~4 phút) |
| `tests/test_refactor_surface.py` (trong pytest) | Danh sách route API và tên public không đổi ngoài ý muốn; cố ý đổi thì chạy lại với `--capture` |

Đổi ngưỡng hay logic phát hiện là **đổi hành vi**: chạy `refactor_golden.py capture` có chủ đích và ghi lý do trong commit.

## Đã bỏ trong đợt refactor

Pipeline phân loại ngữ nghĩa cũ (`/api/v1/inference`, `python -m classroom_monitor`, `VideoProcessor`, `EventEngine`, `ClassroomDetector`...) đã xóa. `eyes.py`, `classroom_training/`, `reports/` và báo cáo cũ được chuyển vào `archive/` và `docs/archive/`. Bản trước refactor: nhánh `backup-pre-refactor`.

# VIGIL AI: đánh giá phần AI và kế hoạch hoàn thiện nguyên mẫu

Ngày 01/12/2026. Khảo sát bằng GitNexus (8.398 node, 507 luồng thực thi) và dữ liệu thật trong `data/`.

## 1. Hiện trạng: VIGIL "nhìn" và "kết luận" thế nào

### VIGIL Classroom (camera phòng thi)

Luồng chính là `SRSv2Pipeline.process_frame` (`classroom_monitor/pipeline/srs_v2_pipeline.py`):

1. **Nhận diện người:** YOLO11-Pose dò người và 17 khớp xương (`PoseClassroomDetector`).
2. **Gán ghế:** `SeatManager.map_detections_to_seats` gán mỗi người vào ROI ghế (EMPTY / OCCUPIED / MULTIPLE_PERSON).
3. **Hướng đầu:** SixDRepNet ước lượng yaw/pitch theo lịch, rồi lọc qua `HeadPoseSampleGate`, `AdaptiveYawBaseline` và `HeadOffsetBaseline`.
4. **Quan sát từng ghế:** `ObservationExtractor` tạo quan sát thô (quay đầu, cúi, nghiêng người, tay thấp…).
5. **Giai đoạn theo thời gian:** `TemporalEpisodeEngine` gom quan sát thành *episode*. `HeadsTogetherMonitor` phát hiện hai người chụm đầu.
6. **Chấm rủi ro:** `SeatRiskTracker.update_seat` (~300 dòng) cộng điểm, vượt ngưỡng thì mở *sự cố* để giám thị xem lại.

Bước 4–6 **toàn là luật viết tay với ngưỡng cố định**. Không có mô hình học máy nào quyết định "đây có phải gian lận không".

### VIGIL One (thi trên máy)

MediaPipe FaceMesh/iris → hướng nhìn → luật và ngưỡng (`exam_monitor/engine.py`, `GazeAnalyzer.analyze`), cộng phát hiện vật cấm và âm thanh. Hệ thống cũng không có mô hình học.

### Tài sản dữ liệu đã có (nhiều hơn mình tưởng)

| Tài sản | Quy mô | Nhận xét |
|---|---|---|
| Quyết định của giám thị (`event_reviews`) | 90: **33 đúng, 49 sai**, 8 chưa rõ | Độ chính xác hiện tại ≈ **40%**. Đây là thước đo thật duy nhất, và cũng là nhãn để học. |
| `VIGIL_707_ACTOR_CROPS` | 19.353 ảnh cắt người, 5 lớp | Ảnh tĩnh: không dùng cho bài toán hành vi (cần chuỗi thời gian). |
| `models/classroom_best.pt` + `archive/classroom_training/` | YOLO 5 lớp học từ ảnh tĩnh | Pipeline SRS v2 không dùng; hướng ảnh tĩnh bị loại. |
| Ground truth `india_classroom_gt.json`, 13 episode chú thích | Rất nhỏ | Đủ làm bộ kiểm thử khói, không đủ đo đạc. |
| `staged_recording_sessions`, `staged_scenario_checklists` | Bảng có sẵn, **0 bản ghi** | Hạ tầng quay dàn dựng đã có nhưng chưa dùng. |

## 2. Chẩn đoán của một AI Engineer

**Vấn đề không phải "thiếu dataset để train RNN".** Ngay cả khi có dataset, một mô hình end-to-end "video → gian lận" vẫn sẽ thất bại, vì:

- **Gian lận hiếm và mơ hồ.** Quay đầu có thể là gian lận, cũng có thể là mỏi cổ. Dataset công khai đều là dàn dựng, nên lệch miền so với phòng thi Việt Nam.
- **Sản phẩm thật không cần AI tự kết luận.** Nó cần AI *xếp hạng đúng* để giám thị xem ít mà bắt được nhiều. VIGIL đã đi đúng hướng này với human-in-the-loop, nhưng đang có ~60% cảnh báo sai.
- **Lỗi lớn nhất nằm ở tầng nhận thức, không phải tầng thời gian.** Theo khảo sát B3: học sinh bàn sau chồng lên ROI bàn trước, một người bị dò thành hai box (nửa người và toàn thân), giáo viên đi qua. Mạng RNN đặt sau dữ liệu đầu vào sai vẫn ra kết quả sai.

Vì vậy, chiến lược là **giữ khung luật làm xương sống và có thể giải thích được, rồi gắn các mô-đun học máy nhỏ vào đúng chỗ đang hỏng**. Mỗi bước đều phải được đo.

## 3. Dữ liệu: bắt buộc là video và có pose

Hành vi gian lận là **chuỗi chuyển động** (liếc, quay lại, rút vật, chuyền giấy), nên dataset ảnh tĩnh bị loại. Yêu cầu tối thiểu: **video, có (hoặc trích được) khớp xương theo thời gian**, và tốt nhất là cùng định dạng 17 khớp COCO mà YOLO11-Pose của VIGIL xuất ra. Như vậy mô hình học trên dataset có thể chạy thẳng trên đầu ra của pipeline.

| Nguồn | Dạng | Lớp hữu ích cho phòng thi | Truy cập | Vai trò |
|---|---|---|---|---|
| **NTU RGB+D 120: bản skeleton 2D** ([mmaction2](https://mmaction2.readthedocs.io/en/stable/dataset_zoo/skeleton.html), file `ntu120_2d.pkl`) | 114.480 clip, **17 khớp COCO từ HRNet**, có điểm tin cậy, có cảnh **2 người** | A11 đọc, A12 viết (bình thường); A28 gọi điện, A29 dùng điện thoại, A30 gõ phím, A33 xem đồng hồ, A35 cúi đầu, A25 cho tay vào túi, A31 chỉ tay; hai người: A56 đưa đồ, A57 chạm túi người khác, **A117 thì thầm**, **A118 trao đổi đồ vật** | Tải trực tiếp file pkl đã trích (vài GB); video gốc thì phải đăng ký với ROSE Lab ([repo](https://github.com/shahroudy/NTURGB-D)) | **Tiền huấn luyện** mô hình skeleton. Khớp đúng định dạng pose của VIGIL. |
| **SAV: Student Action Video** ([paper](https://arxiv.org/abs/2409.00926), [repo](https://github.com/Ritatanz/SAV)) | 4.324 clip từ **758 lớp học thật**, 15 hành vi học sinh, nhãn kiểu AVA (box + nhãn theo thời gian) | Hành vi học sinh trong lớp (danh sách lớp nằm trong file nhãn trên Drive) | Link Google Drive + script cắt ffmpeg; **không có pose**, không ghi giấy phép (chỉ dùng nghiên cứu) | **Thu hẹp lệch miền:** chạy YOLO11-Pose của VIGIL lên clip để trích skeleton → dataset skeleton *trong lớp học thật*, góc camera giống phòng thi. |
| EduNet ([paper](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8434086/)) | ~7.851 clip YouTube, 20 lớp (giáo viên + học sinh) | Phân biệt giáo viên/học sinh theo chuyển động | Chưa rõ cách tải | Dự phòng cho bài toán vai trò người. |
| **Quay dàn dựng của VIGIL** (bảng `staged_recording_sessions` đã có) | Video phòng thi thật + pose + yaw/pitch do chính pipeline trích | Đúng các hành vi gian lận mà NTU/SAV không có: **liếc bài bên cạnh, quay ra sau, nhìn tài liệu dưới bàn, chuyền giấy** | Tự quay | **Fine-tune và đo cuối cùng.** Không thể thiếu. |

Không tìm thấy dataset gian lận phòng thi có pose nào được công bố. Các bài báo về chủ đề này ([ví dụ](https://www.researchgate.net/publication/376124953_Exploring_the_potential_of_skeleton_and_machine_learning_in_classroom_cheating_detection)) đều tự thu thập và không phát hành dữ liệu. Vì vậy phải ghép: **NTU (học chuyển động tay/người) → SAV (học miền lớp học) → dữ liệu dàn dựng của VIGIL (học hành vi gian lận cụ thể)**.

Lưu ý lệch miền với NTU: camera đặt ngang người và thấy toàn thân, còn phòng thi quay từ trên cao và bàn che chân. Khi tiền huấn luyện phải **chỉ dùng 13 khớp thân trên**, tăng cường dữ liệu bằng biến đổi phối cảnh (giả lập góc nhìn từ trên xuống), làm rơi khớp ngẫu nhiên, và thêm nhiễu giống YOLO11-Pose ở độ phân giải thấp.

## 4. Kế hoạch (theo thứ tự lợi ích / công sức)

### Giai đoạn 0: Đo trước khi sửa (1–2 ngày)

- Bộ đánh giá chuẩn `scripts/eval_classroom.py`: chạy pipeline trên các video có nhãn và xuất **precision theo sự cố, recall theo episode, số cảnh báo/giờ/phòng**. Dùng lại `evaluation/temporal_matcher.py`.
- Tập "sự cố đã duyệt" (90 quyết định) làm tập kiểm tra cố định. Chỉ số mục tiêu đầu tiên: **precision 40% → ≥ 65%** mà không giảm số sự cố CONFIRMED bắt được.

### Giai đoạn 1: Sửa tầng nhận thức (3–5 ngày)

- **Gộp box trùng:** NMS theo khớp xương (OKS) giữa box nửa người và toàn thân trước khi gán ghế.
- **Chồng ROI bàn sau/bàn trước:** gán ghế theo vị trí *hông/vai* và độ sâu (kích thước đầu) thay vì tâm box.
- **Giáo viên/giám thị:** luật chuyển động (đứng + di chuyển + ở ngoài mọi ROI quá N giây), sau này thay bằng lớp `teacher` của mô hình skeleton.

### Giai đoạn 2: Bộ lọc cảnh báo sai học từ giám thị (2–3 ngày)

- Mỗi sự cố → vector đặc trưng (thời lượng, biên độ yaw/pitch, số tín hiệu, MULTI_PERSON, độ tin cậy pose…). Huấn luyện gradient boosting nhỏ trên 82 quyết định CONFIRMED/REJECTED để **xếp hạng lại** hàng đợi; mỗi lượt duyệt thêm là một nhãn mới.

### Giai đoạn 3: Mô hình hành vi trên chuỗi khớp xương: **trái tim của phần AI** (2–3 tuần)

1. **Chuẩn hóa định dạng chung:** cửa sổ 3 giây (~30 khung ở 10 fps) × 13 khớp thân trên × (x, y, score), chuẩn hóa theo vai, kèm yaw/pitch từ SixDRepNet. Hai người cạnh nhau (đã có đồ thị bàn cạnh từ `HeadsTogetherMonitor`) ghép thành mẫu 2 người, giống các hành động tương tác trong NTU.
2. **Tiền huấn luyện:** ST-GCN++ (nhẹ, chạy tốt trên RTX 4060) bằng mmaction2/PYSKL, trên tập con NTU-120 2D gồm khoảng 15 lớp ở trên + các lớp "bình thường", với tăng cường dữ liệu góc nhìn từ trên cao.
3. **Thích nghi miền lớp học:** trích skeleton từ SAV bằng YOLO11-Pose của VIGIL, fine-tune tiếp.
4. **Quay dàn dựng:** 10–20 tình nguyện viên, 2–3 góc camera, kịch bản 6–8 hành vi gian lận xen hành vi bình thường. Khoảng 2–3 giờ video. Pipeline tự trích pose và episode, người chỉnh nhãn trong Data Workbench (đã có). Fine-tune lần cuối, chia train/test **theo người** để không rò rỉ.
5. **Tích hợp:** mô hình chỉ chạy trên ghế đang có episode nên chi phí GPU rất nhỏ. Đầu ra (xác suất từng hành vi) là **một tín hiệu thêm** cho `SeatRiskTracker`, không thay luật. Nhờ vậy mỗi sự cố vẫn giải thích được.
6. **Đo:** precision/recall trên tập test dàn dựng và trên 90 sự cố đã duyệt, so trước và sau.

### Giai đoạn 4: VLM làm "ý kiến thứ hai" (tùy chọn, 2–3 ngày)

- Chạy ngoại tuyến trên clip sự cố: Qwen2.5-VL-3B lượng tử 4-bit (vừa RTX 4060 8 GB) mô tả ngắn bằng tiếng Việt và cho điểm đồng ý/không. Chỉ dùng để giải thích và xếp hạng, không quyết định.

### VIGIL One (song song)

- Hiệu chỉnh ngưỡng gaze bằng dataset Mendeley (cùng MediaPipe), đánh giá trên OEP nếu xin được.
- Áp dụng cơ chế học từ giám thị giống Giai đoạn 2 cho các phân đoạn của One.

## 5. Điều nên nói khi thuyết trình

> "VIGIL không để AI kết tội thí sinh. AI phát hiện và **xếp hạng** khoảnh khắc đáng ngờ, giám thị quyết định. Mỗi quyết định của giám thị lại trở thành dữ liệu để hệ thống bớt báo sai. Chúng tôi đo hệ thống bằng tỉ lệ cảnh báo đúng, và tỉ lệ đó tăng từ X% lên Y%."

Một nguyên mẫu có **số đo trước/sau** thuyết phục hơn nhiều so với một mô hình "deep learning" không có số đo.

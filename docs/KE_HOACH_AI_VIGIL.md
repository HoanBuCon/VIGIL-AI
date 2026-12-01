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
| `VIGIL_707_ACTOR_CROPS` | 19.353 ảnh cắt người, 5 lớp | Lệch lớp nặng: HEAD_TURN_BACK chỉ 238 ảnh, PHONE 629. Chưa được dùng để huấn luyện gì. |
| `models/classroom_best.pt` + `classroom_training/` | YOLO 5 lớp (back/front/side peeking, phone, no cheating) | Đã huấn luyện nhưng **pipeline SRS v2 không dùng**: nó chỉ chạy pose. |
| Ground truth `india_classroom_gt.json`, 13 episode chú thích | Rất nhỏ | Đủ làm bộ kiểm thử khói, không đủ đo đạc. |
| `staged_recording_sessions`, `staged_scenario_checklists` | Bảng có sẵn, **0 bản ghi** | Hạ tầng quay dàn dựng đã có nhưng chưa dùng. |

## 2. Chẩn đoán của một AI Engineer

**Vấn đề không phải "thiếu dataset để train RNN".** Ngay cả khi có dataset, một mô hình end-to-end "video → gian lận" vẫn sẽ thất bại, vì:

- **Gian lận hiếm và mơ hồ.** Quay đầu có thể là gian lận, cũng có thể là mỏi cổ. Dataset công khai đều là dàn dựng, nên lệch miền so với phòng thi Việt Nam.
- **Sản phẩm thật không cần AI tự kết luận.** Nó cần AI *xếp hạng đúng* để giám thị xem ít mà bắt được nhiều. VIGIL đã đi đúng hướng này với human-in-the-loop, nhưng đang có ~60% cảnh báo sai.
- **Lỗi lớn nhất nằm ở tầng nhận thức, không phải tầng thời gian.** Theo khảo sát B3: học sinh bàn sau chồng lên ROI bàn trước, một người bị dò thành hai box (nửa người và toàn thân), giáo viên đi qua. Mạng RNN đặt sau dữ liệu đầu vào sai vẫn ra kết quả sai.

Vì vậy, chiến lược là **giữ khung luật làm xương sống và có thể giải thích được, rồi gắn các mô-đun học máy nhỏ vào đúng chỗ đang hỏng**. Mỗi bước đều phải được đo.

## 3. Dataset công khai tìm được và cách tận dụng

| Dataset | Nội dung | Dùng cho VIGIL | Lưu ý |
|---|---|---|---|
| [SCB-Dataset](https://github.com/Whiffe/SCB-dataset) ([paper](https://arxiv.org/abs/2304.02488)) | 13.330 ảnh, ~123 nghìn nhãn, khoảng 19–20 lớp hành vi lớp học, **có lớp giáo viên** (guide, board writing…), đọc/viết/cúi đầu/giơ tay/đứng | (a) Phân biệt **giáo viên và học sinh**, sửa thẳng lỗi B3. (b) Tiền huấn luyện bộ phân loại hành vi theo người. | Không ghi giấy phép rõ ràng: chỉ dùng cho nghiên cứu/nguyên mẫu và ghi nguồn. |
| [Cheatomaly](https://www.frontiersin.org/journals/big-data/articles/10.3389/fdata.2026.1817120/full) (Frontiers 2026) | 94 video thi thật/công khai, nhãn mức video, phương pháp MIL + ViT | Bộ **đánh giá ngoài** cho Classroom, ý tưởng xếp hạng bất thường | Chưa thấy link tải công khai: cần liên hệ tác giả. |
| OEP ([MIL paper](https://arxiv.org/abs/2402.06107)) | Video webcam của 24 thí sinh thi online | Đánh giá **VIGIL One** | Cần xin quyền truy cập. |
| [Mendeley: suspicious behaviors](https://data.mendeley.com/datasets/39xs8th543) | 5.500 bản ghi head pose + gaze + điện thoại (MediaPipe) | Hiệu chỉnh ngưỡng One, huấn luyện bộ phân loại nhỏ trên đặc trưng | Dữ liệu mô phỏng, cùng công cụ MediaPipe như One. |
| NTU RGB+D qua [PYSKL](https://arxiv.org/abs/2205.09443) | Mô hình skeleton (ST-GCN++, PoseC3D) đã huấn luyện sẵn | Backbone cho bộ phân loại chuỗi khớp xương **few-shot** | Lớp hành động khác lớp học; chỉ tận dụng biểu diễn. |

Nhận định: **không có dataset công khai nào khớp đủ** với "phòng thi Việt Nam, camera trên cao, theo ghế". Cách khả thi là ghép ba nguồn: dataset công khai để tiền huấn luyện, **nhãn của giám thị trong chính VIGIL**, và **quay dàn dựng có kịch bản**.

## 4. Kế hoạch (theo thứ tự lợi ích / công sức)

### Giai đoạn 0: Đo trước khi sửa (1–2 ngày)

- Bộ đánh giá chuẩn `scripts/eval_classroom.py`: chạy pipeline trên các video có nhãn và xuất **precision theo sự cố, recall theo episode, số cảnh báo/giờ/phòng**. Dùng lại `evaluation/temporal_matcher.py`.
- Tập "sự cố đã duyệt" (90 quyết định) làm tập kiểm tra cố định. Chỉ số mục tiêu đầu tiên: **precision 40% → ≥ 65%** mà không giảm số sự cố CONFIRMED bắt được.

### Giai đoạn 1: Sửa tầng nhận thức bằng dữ liệu công khai (3–5 ngày)

- **Vai trò người (giáo viên/học sinh):** fine-tune YOLO11 trên SCB (gộp các lớp giáo viên thành `teacher`, lớp học sinh thành `student`). Người là `teacher` thì không được gán ghế. Phương án rẻ hơn nếu không tải được: luật "đứng + di chuyển + ở ngoài mọi ROI quá N giây = giám thị/giáo viên".
- **Gộp box trùng:** NMS theo khớp xương (OKS) giữa box nửa người và toàn thân trước khi gán ghế.
- **Chồng ROI bàn sau/bàn trước:** gán ghế theo vị trí *hông/vai* và độ sâu (kích thước đầu) thay vì tâm box. Bàn sau có đầu nhỏ hơn và cao hơn trong ảnh.

### Giai đoạn 2: Bộ lọc cảnh báo sai học từ giám thị (2–3 ngày): **lợi ích lớn nhất**

- Mỗi sự cố → vector đặc trưng (thời lượng, biên độ yaw/pitch, số tín hiệu, MULTI_PERSON, độ tin cậy pose, vị trí ghế, độ ổn định baseline…).
- Huấn luyện **gradient boosting nhỏ** (LightGBM/sklearn) trên 82 quyết định CONFIRMED/REJECTED → điểm "đáng xem". Mô hình chỉ **xếp hạng lại và ẩn bớt**, không xóa sự cố nào.
- **Học chủ động:** hàng đợi duyệt ưu tiên sự cố mô hình không chắc chắn. Mỗi lượt duyệt là một nhãn mới; mô hình huấn luyện lại hằng đêm. Đây là "dataset hành vi" tự lớn lên theo thời gian dùng.

### Giai đoạn 3: Dataset dàn dựng + mô hình chuỗi khớp xương (1–2 tuần)

- Dùng bảng `staged_recording_sessions` đã có: 10–20 tình nguyện viên, 3 góc camera, kịch bản mỗi người 6–8 hành vi (liếc ngang, quay sau, cúi xem tài liệu dưới bàn, dùng điện thoại, chuyền giấy, chụm đầu) xen với hành vi bình thường. Khoảng 2–3 giờ video là đủ cho nguyên mẫu.
- **Tự gán nhãn:** pipeline sinh episode, người chỉnh lại trong Data Workbench (đã có). Thời gian theo kịch bản cho nhãn gần đúng miễn phí.
- **Mô hình:** chuỗi 2–4 giây của 17 khớp xương + yaw/pitch → **ST-GCN++ tiền huấn luyện NTU (PYSKL), fine-tune** hoặc TCN/GRU nhỏ. Chạy chỉ trên ghế đã có episode, nên tốn rất ít GPU. Đầu ra là *thêm một tín hiệu* vào `SeatRiskTracker`, không thay luật.
- Dùng lại `VIGIL_707_ACTOR_CROPS` (19 nghìn ảnh) cho bộ phân loại ảnh cắt tư thế, cân bằng lớp bằng augmentation và lấy mẫu có trọng số.

### Giai đoạn 4: VLM làm "ý kiến thứ hai" (tùy chọn, 2–3 ngày)

- Chạy ngoại tuyến trên clip sự cố (không real-time): Qwen2.5-VL-3B lượng tử 4-bit vừa với RTX 4060 8 GB. Mô hình trả về mô tả ngắn ("thí sinh quay sang trái nhìn bài bạn khoảng 3 giây") và điểm đồng ý/không đồng ý.
- Giá trị trình diễn cao: giám thị đọc được *lý do* bằng tiếng Việt. Các nghiên cứu 2025 cho thấy VLM thiên về kết luận "bình thường", nên chỉ dùng để giải thích và xếp hạng, không dùng để quyết định.

### VIGIL One (song song)

- Hiệu chỉnh ngưỡng gaze bằng dataset Mendeley (cùng MediaPipe), đánh giá trên OEP nếu xin được.
- Áp dụng cơ chế học từ giám thị giống Giai đoạn 2 cho các phân đoạn của One.

## 5. Điều nên nói khi thuyết trình

> "VIGIL không để AI kết tội thí sinh. AI phát hiện và **xếp hạng** khoảnh khắc đáng ngờ, giám thị quyết định. Mỗi quyết định của giám thị lại trở thành dữ liệu để hệ thống bớt báo sai. Chúng tôi đo hệ thống bằng tỉ lệ cảnh báo đúng, và tỉ lệ đó tăng từ X% lên Y%."

Một nguyên mẫu có **số đo trước/sau** thuyết phục hơn nhiều so với một mô hình "deep learning" không có số đo.

# Khảo sát dữ liệu cho mô hình hành vi VIGIL Classroom

Ngày 01/12/2026. Mục tiêu: xác định dữ liệu **video có khớp xương** nào đang có hoặc lấy được để huấn luyện và đo mô hình hành vi, trong điều kiện dự án chỉ có một người.

## 1. Dữ liệu nội bộ

### 1.1 Ba video demo (`demo_video/classroom-0x.mp4`)

| Video | Thời lượng | Độ phân giải | Ghế cấu hình | Người dò được / khung |
|---|---|---|---|---|
| classroom-01 | 60,0 s | 1920×1080, 30 fps | 33 | 34,3 |
| classroom-02 | 63,9 s | 1920×1080, 30 fps | 34 | 41,5 |
| classroom-03 | 44,6 s | 1920×1080, 30 fps | 33 | 35,1 |
| **Tổng** | **2 phút 49 giây** | | 100 | ≈ **98 phút·người** |

98 phút·người tương đương khoảng 2.000 cửa sổ 3 giây không chồng nhau, nhưng là cùng một nhóm người trong cùng 3 phút. Lượng này **đủ để hiệu chỉnh và thử pipeline, không đủ để huấn luyện** một mô hình hành vi tổng quát.

### 1.2 Chất lượng khớp xương thực tế (YOLO11n-Pose, 1280, 5 khung/giây, 31.466 lượt người)

Tỉ lệ khớp có độ tin cậy > 0,5:

| Khớp | classroom-01 | classroom-02 | classroom-03 |
|---|---|---|---|
| Mũi | 97% | 92% | 96% |
| Vai trái / phải | 98 / 99% | 95 / 95% | 97 / 100% |
| Khuỷu trái / phải | 67 / 93% | 88 / 95% | 80 / 98% |
| **Cổ tay trái / phải** | 57 / 84% | 82 / 89% | 73 / 92% |
| Hông trái / phải | 59 / 69% | 87 / 90% | 84 / 89% |
| Đầu gối, mắt cá | 12–27% | 12–19% | 14–27% |
| Tai trái / phải | 12 / 95% | 35 / 66% | 16 / 96% |

Theo khoảng cách tới camera (chiều cao box):

| Vị trí | Thấy ≥ 1 cổ tay | Thấy cả 2 cổ tay | Thấy mặt (mũi + 2 mắt) |
|---|---|---|---|
| Xa (< 120 px) | 69–92% | **14–55%** | 69–90% |
| Giữa (120–220 px) | 87–99% | 46–92% | 72–96% |
| Gần (> 220 px) | 83–100% | 79–95% | 48–74% |

**Kết luận về đầu vào mô hình:**
- Chân gần như không thấy vì bàn che. Mô hình chỉ dùng **13 khớp thân trên** (mũi, mắt, tai, vai, khuỷu, cổ tay, hông), đúng như giả định.
- Cổ tay thấy được ở phần lớn người, nên tín hiệu "tay" dùng được. Riêng **hàng xa chỉ thấy đủ 2 cổ tay ở 14–55%**: mô hình phải chịu được khớp bị thiếu (huấn luyện bằng masking), và độ tin cậy kết quả phải giảm theo khoảng cách.
- Tai lệch hẳn một bên vì camera đặt chéo: ước lượng hướng đầu từ khớp tai không ổn định. Giữ SixDRepNet cho yaw/pitch là đúng.
- Người ở gần camera mất mặt (48–74%) vì cúi đầu viết.

### 1.3 Nhãn đã có

| Nguồn | Số lượng | Ghi chú |
|---|---|---|
| Quyết định giám thị trên 3 video | 84: **31 đúng, 47 sai, 6 chưa rõ** | classroom-02 có 27/27 bị bác. Có trùng lặp do cùng video chạy nhiều lần. |
| `india_classroom_gt.json` | 13 episode / 72 s | Video khác góc, khác lớp |
| `temporal_episode_annotations` | 13 | HEAD_TURN_LEFT/RIGHT, TORSO_LEAN |
| Ảnh cắt `VIGIL_707_ACTOR_CROPS` | 19.353 | Ảnh tĩnh: **loại** |

Những nhãn này đủ cho một **tập đo nhỏ**, không đủ để huấn luyện.

## 2. Dữ liệu bên ngoài (đã kiểm tra link ngày 01/12/2026)

| Nguồn | Nội dung | Dung lượng / truy cập | Dùng được | Đánh giá |
|---|---|---|---|---|
| **NTU RGB+D 120, skeleton 3D** (`ntu120_3d.pkl`, mmaction2/PYSKL) | 114.480 mẫu, 106 người, 25 khớp Kinect 3D | **2,08 GB**, tải trực tiếp (HTTP 200), không cần đăng ký | Khoảng 30 lớp (xem mục 3) | **Ưu tiên 1.** Có 3D nên chiếu lại được về góc camera phòng thi. |
| NTU RGB+D 120, skeleton 2D HRNet (`ntu120_2d.pkl`) | 17 khớp COCO, góc camera ngang | **1,24 GB**, tải trực tiếp | Như trên | Cùng định dạng với YOLO-Pose nhưng sai góc nhìn. Chỉ dùng nếu bản 3D không ổn. |
| **SAV**, Student Action Video ([repo](https://github.com/Ritatanz/SAV)) | 4.324 clip từ 758 lớp học thật, 15 hành vi, nhãn kiểu AVA | Google Drive, kèm script cắt ffmpeg; **không có pose**; không ghi giấy phép | Video học sinh *bình thường* | **Ưu tiên 2.** Chạy YOLO-Pose của VIGIL để trích skeleton; dùng làm dữ liệu "bình thường" đúng bối cảnh lớp học. |
| HumanML3D + T2M-GPT / MoMask | Sinh chuỗi khớp 3D từ câu mô tả | Trọng số khoảng vài trăm MB đến 2 GB | Hành vi NTU không có (liếc bài bên cạnh, quay sau) | **Ưu tiên 3**, bổ sung, phải kiểm tra chất lượng bằng mắt. |
| EduNet | 7.851 clip YouTube, 20 lớp | Chưa rõ cách tải | — | Dự phòng. |
| Cheatomaly, OEP, dataset ảnh SCB | — | Không có link tải / ảnh tĩnh | — | Loại. |

## 3. Lớp NTU dùng được cho phòng thi

| Nhóm | Lớp NTU |
|---|---|
| Thiết bị | A28 phone call, A29 play with phone/tablet, A30 type on a keyboard, A32 taking a selfie, A33 check time (from watch) |
| Lấy đồ giấu | A5 drop, A6 pick up, A25 reach into pocket, A89 put object into bag, A90 take object out of bag |
| Giấy | A13 tear up paper, A82 fold paper, A83 ball up paper |
| Ra hiệu | A23, A31, A67, A69–A72, A77 (gộp một lớp vì COCO-17 không có ngón tay) |
| Tai/mặt | A18, A19, A61, A62 |
| Hai người | A56 giving something, A57 touch other person's pocket, A117 whisper, A118 exchange things |
| Bình thường (mẫu âm khó) | A1, A11, A12, A34, A35, A36, A37, A39, A40, A68, A79, A96 |

## 4. Kết luận

1. **Không có dataset gian lận phòng thi nào có pose.** Phải ghép: NTU 3D chiếu góc trên cao (hành vi có nhãn) + SAV trích pose (hành vi bình thường trong lớp) + 3 video demo (thích nghi phòng thi) + nhãn giám thị (đo).
2. **Chất lượng pose trên video phòng thi đủ dùng cho thân trên.** Cổ tay ở hàng xa là điểm yếu, cần masking khi huấn luyện.
3. Bước cần làm tiếp:
   - Tải `ntu120_3d.pkl` (2,08 GB) và xây bộ chiếu 3D sang 2D theo góc camera đo từ chính 3 video.
   - Tải một phần SAV.
   - Viết công cụ cắt chuỗi khớp xương theo ghế từ pipeline VIGIL.

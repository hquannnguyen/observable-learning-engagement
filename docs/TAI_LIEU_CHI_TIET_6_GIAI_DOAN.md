# Tài liệu kỹ thuật chi tiết theo 6 giai đoạn — Hệ thống Phân tích Mức độ Tham gia Học tập Quan sát được (CVF25PRJ10)

> **Phạm vi hệ thống:** Dự án ước lượng **mức độ tham gia học tập quan sát được** (*observable learning participation*) từ tín hiệu tư thế và chuyển động khung xương theo thời gian. Hệ thống **không** suy diễn cảm xúc, độ tập trung nội tại, động cơ, ý định, mức độ hiểu bài hay nhận diện danh tính sinh viên.

---

## Tổng quan luồng xử lý toàn hệ thống

```text
[GĐ 1] Video lớp học + Metadata (phiên, camera, pha lớp)
   ↓
[GĐ 2] YOLO11m-Pose (17 điểm khớp COCO, Colab T4 imgsz=640) + ByteTrack (track_id)
   ↓
[GĐ 3] Tiền xử lý (lọc track <2s, nội suy <=3 frame, làm mượt, chuẩn hóa thân trên)
       → Cắt cửa sổ 4s (40 mẫu @ 10 FPS, trượt 2s) × 94 đặc trưng (posefeat-v2)
   ↓
[GĐ 4A] Gán nhãn bằng Tool (trạng thái chất lượng, hành vi nguyên tử, nguồn nhãn)
   ↓
[GĐ 4B] Chia Train/Val/Test (theo phiên / thời gian + embargo ±30s)
        → Huấn luyện & chọn mô hình (LSTM, TCN, Logistic Regression, Ensemble V2)
   ↓
[GĐ 5] Đánh giá (Macro-F1, Balanced Acc, Kappa, ECE, Coverage)
       + Cổng bất định (Uncertainty Gate) & Hiệu chỉnh (Calibration)
   ↓
[GĐ 6] Suy luận end-to-end → Demo Desktop (Tkinter) & Dashboard Web (Streamlit) + Xuất báo cáo ẩn danh
```

---

## Giai đoạn 1: Thu thập video và lấy Metadata (Phiên, Camera, Pha lớp)

### 1.1. Metadata gồm những trường gì?

Theo quy chuẩn tại [`docs/data_collection_protocol.md`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/docs/data_collection_protocol.md), [`data/sample/metadata.example.json`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/data/sample/metadata.example.json), [`data/raw/session_001/metadata.json`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/data/raw/session_001/metadata.json) và danh sách 11 trường bắt buộc `REQUIRED_METADATA_FIELDS` trong [`scripts/validate_metadata.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/scripts/validate_metadata.py), mỗi phiên ghi (`session_id`) có một tệp `metadata.json` gồm:

| Trường | Kiểu / Giá trị hợp lệ | Ý nghĩa & Vai trò trong pipeline |
|---|---|---|
| `session_id` | Chuỗi (VD: `session_001`) | Mã định danh duy nhất của phiên học; khóa chính khi nối dữ liệu và chia tập |
| `date` | `YYYY-MM-DD` | Ngày ghi hình để theo dõi độc lập theo buổi |
| `camera_id` | Chuỗi (VD: `cam_A`) | Định danh góc máy quay |
| `fps` | Số (thường `25`–`30` FPS) | Tốc độ khung hình gốc của video trước khi giảm xuống 10 FPS |
| `resolution` | Chuỗi (VD: `1920x1080`) | Độ phân giải gốc để ánh xạ tọa độ pixel và chia vùng lớp học 3×3 |
| `camera_view` | `front`, `front_oblique`, `side`, `rear`, `overhead` | Góc đặt tripod (mặc định chuẩn là `front_oblique`, đặt cao, cố định) |
| `participants` | Số nguyên (VD: `24`) | Số người ước lượng trong khung hình (chỉ đếm tổng quan, không gắn danh tính) |
| `class_phase` | Danh sách đối tượng `{name, start_ms, end_ms, ...}` | Khoảng thời gian theo từng pha lớp học: `lecture`, `individual_work`, `discussion`, `break`, `presentation` |
| `lighting_condition` | Chuỗi (VD: `normal`) | Điều kiện ánh sáng để phân tích sai số ngoại cảnh |
| `consent_confirmed` | Boolean (`true`/`false`) | Xác nhận đồng thuận ghi hình nghiên cứu trước khi xử lý |
| `notes` | Chuỗi | Ghi chú bố cục góc khuất, che khuất bảng, vật cản |

> [!NOTE]
> Trong các `session_001` đã xác nhận, mỗi phần tử của `class_phase` còn mang thêm trường `verified` và `phase_source` để phân biệt pha đã được con người kiểm chứng hay chưa. Ngoài ra, quy trình thu thập **không cần thu âm thanh** và **không đưa video gốc lên kho công khai** để bảo đảm quyền riêng tư.

### 1.2. Metadata được trích xuất và kiểm tra như thế nào?

1. **Trích xuất thông số kỹ thuật tự động từ video:** Tập lệnh [`scripts/split_video.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/scripts/split_video.py) dùng hàm `get_video_info` của OpenCV (`cv2.VideoCapture`) để đọc trực tiếp `fps`, tổng số khung hình `frames`, chiều rộng `width`, chiều cao `height` và tính `duration = frames / fps`, sau đó cắt các bản ghi dài (như video lớp học dài `IMG_3354.MOV`) thành từng phiên hợp lý và sinh khung `metadata.json` mẫu.
2. **Xác nhận thông tin ngữ cảnh thủ công:** Các trường ngữ cảnh như `class_phase` (`start_ms`–`end_ms`), `camera_view`, `participants`, `consent_confirmed` do người phụ trách dữ liệu điền/duyệt thực tế trên video (tài liệu thiết kế lưu ý không được suy diễn `class_phase` tự động luân phiên máy móc từ script cũ, xem ghi chú trong [`src/preprocessing/context.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/src/preprocessing/context.py)).
3. **Kiểm tra hợp lệ tự động:** Chạy [`scripts/validate_metadata.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/scripts/validate_metadata.py) để ép buộc đủ 11 trường bắt buộc, đúng tập `VALID_VIEWS` và `VALID_PHASES`.

---

## Giai đoạn 2: Trích xuất Pose xương (YOLO11m-Pose) và Tracking (ByteTrack)

### 2.1. Tại sao dùng YOLO11m-Pose và khác gì so với YOLOv8n-Pose?

> [!IMPORTANT]
> Cần phân biệt hai mức cấu hình trong repository:
> - [`configs/baseline.yaml`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/configs/baseline.yaml) giữ `yolov8n-pose.pt` (~6.8 MB, `confidence_threshold: 0.30`) làm mốc khởi đầu tối giản.
> - Pipeline trích xuất dữ liệu chính trên Google Colab T4 ([`notebooks/01_pose_extraction_colab.ipynb`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/notebooks/01_pose_extraction_colab.ipynb)), tệp cấu hình 94 đặc trưng ([`configs/experiments/yolo11_feat94_weak_v02_rules.yaml`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/configs/experiments/yolo11_feat94_weak_v02_rules.yaml)) và bộ suy luận chính thức ([`src/models/reviewed_ensemble.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/src/models/reviewed_ensemble.py)) đều dùng **`yolo11m-pose.pt`** (~42.5 MB, `confidence_threshold: 0.35`).

| Tiêu chí so sánh | `yolov8n-pose.pt` (Baseline tối giản) | `yolo11m-pose.pt` (Pipeline chính trên Colab T4) |
|---|---|---|
| Kích thước tệp trọng số trong repo | ~6.8 MB (nhánh **Nano**) | ~42.5 MB (nhánh **Medium**) |
| Kiến trúc xương sống (Ultralytics) | YOLOv8 dùng khối `C2f` + `SPPF` | YOLO11 nâng cấp khối `C3k2` + cơ chế chú ý không gian **`C2PSA`** (*Cross Stage Partial with Spatial Attention*) |
| Kích thước ảnh suy luận (`imgsz`) | Mặc định cấu hình `640` | Trên Colab T4 chạy `--imgsz 640` để tối ưu tốc độ; cấu hình HD [`configs/experiments/pose_yolo11m_hd.yaml`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/configs/experiments/pose_yolo11m_hd.yaml) hỗ trợ `imgsz=1280` |
| Độ phù hợp lớp học đông | Dễ rớt hoặc rung khớp cổ tay/vai ở các hàng ghế xa (`BACK`), nơi người chỉ chiếm diện tích nhỏ | Khả năng bắt người nhỏ/che khuất một phần và định vị 17 điểm khớp ổn định hơn đáng kể, nhất là phần thân trên |
| Đầu ra khớp chuẩn | 17 điểm khớp COCO (`0..16`) + `bbox` | Cùng chuẩn 17 điểm khớp COCO (`0..16`) + `bbox` |

**Lý do chọn `--imgsz 640` trên Google Colab T4:** Ở mức `640px`, một phiên dài 15 phút (lấy mẫu ở `10 FPS`, tức ~9.000 khung hình) xử lý mất khoảng **8–10 phút** trên GPU T4 như ghi nhận trong [`notebooks/01_pose_extraction_colab.ipynb`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/notebooks/01_pose_extraction_colab.ipynb), cân bằng tốt giữa độ ổn định điểm khớp và giới hạn thời gian phiên chạy Colab miễn phí.

### 2.2. Tại sao phải trích xuất khung xương thay vì dùng ảnh RGB trực tiếp?

1. **Bảo vệ quyền riêng tư ngay từ tầng biểu diễn:** Khung xương chỉ lưu tọa độ `(x, y, conf)` của 17 khớp và `bbox`, bỏ hoàn toàn khuôn mặt, kiểu tóc, màu áo và bối cảnh cá nhân — tuân thủ quy tắc không nhận diện khuôn mặt của dự án.
2. **Bất biến trước ngoại cảnh và nén chiều dữ liệu cực mạnh:** Mỗi người trong 1 khung hình thay vì một vùng cắt ảnh hàng chục nghìn pixel RGB chỉ còn là vectơ khớp gọn nhẹ, không bị nhiễu bởi ánh sáng phòng học hay họa tiết quần áo.
3. **Tạo đặc trưng hình học-động học giải thích được:** Từ 17 khớp COCO có thể đo trực tiếp góc nghiêng vai, vị trí cổ tay tương đối so với vai (giơ tay), vị trí mũi tương đối so với trung điểm vai (cúi đầu), và vận tốc chuyển động.
4. **Kết hợp với ByteTrack theo `track_id`:** Trong [`src/pose/extractor.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/src/pose/extractor.py) và [`src/pose/tracker.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/src/pose/tracker.py), ByteTrack nối các phát hiện của cùng một sinh viên qua liên tiếp các khung hình thành cùng một `track_id`. Nếu thiếu tracking, cửa sổ chuỗi thời gian có thể lấy vai sinh viên A ở giây thứ 1 rồi ghép với vai sinh viên B ở giây thứ 1.2, tạo ra chuyển động nhảy vọt giả.

### 2.3. Sau khi chạy Google Colab T4 thì đầu ra là gì?

Notebook [`notebooks/01_pose_extraction_colab.ipynb`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/notebooks/01_pose_extraction_colab.ipynb) gọi [`scripts/batch_extract_sessions.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/scripts/batch_extract_sessions.py) với `--imgsz 640 --device cuda --resume` và lưu kết quả về Google Drive gồm:
- Tệp chính dạng nén cột `{session_id}_cam_A_poses.parquet` (và bản văn bản `{session_id}_cam_A_poses.csv` dùng cho tool gán nhãn/debug).
- Mỗi dòng tương ứng **1 sinh viên (`track_id`) tại 1 khung hình lấy mẫu (`frame_idx`, `timestamp_ms`)** với đầy đủ các cột trong `POSE_COLUMNS` ([`src/pose/extractor.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/src/pose/extractor.py)):
  - Định danh & khung bao: `session_id, camera_id, frame_idx, timestamp_ms, track_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2, bbox_conf`
  - 17 điểm khớp COCO (`00..16`: mũi, mắt, tai, vai, khuỷu tay, cổ tay, hông, gối, cổ chân): `kpt_00_x, kpt_00_y, kpt_00_conf ... kpt_16_x, kpt_16_y, kpt_16_conf`
  - Chỉ số chất lượng & không gian: `visible_ratio`, `mean_keypoint_conf`, `zone_id` (lưới 3×3: `F/M/B-L/C/R` tính từ tâm `bbox`).

---

## Giai đoạn 3: Tiền xử lý Pose → Cửa sổ 4 giây (40 mẫu × 94 đặc trưng)

### 3.1. Các bước tiền xử lý cụ thể diễn ra như thế nào?

Hàm `clean_and_normalize_poses` trong [`src/preprocessing/cleaner.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/src/preprocessing/cleaner.py) xử lý dữ liệu pose thô theo từng bước cố định:

1. **Ghép track đứt đoạn (tùy chọn `merge_fragmented_tracks`):** Hỗ trợ nối lại track nếu bị mất dấu ngắn rồi xuất hiện gần nhau về vị trí/thời gian.
2. **Lọc track quá ngắn (`filter_short_tracks`):** Loại các track ngắn hơn `min_track_seconds = 2.0` giây (nhiễu thoáng qua hoặc phát hiện giả).
3. **Đánh giá độ che khuất thân trên (`upper_body_visibility`):** Vì sinh viên ngồi bàn học thường bị bàn che hông–chân, hệ thống tính riêng tỷ lệ thấy khớp thân trên để phục vụ cổng chất lượng (`allow_upper_body_visibility: true`).
4. **Nội suy khoảng trống ngắn (`interpolate_missing_keypoints`, `max_gap_frames = 3`):** Chỉ nội suy tuyến tính các khe hở mất điểm khớp tối đa **3 khung hình liên tiếp** ($\le 0.3\text{ s}$ ở 10 FPS). Các đoạn thiếu dài hơn 3 khung hình **giữ nguyên `NaN`**, tuyệt đối không mã hóa điểm thiếu thành tọa độ `(0, 0)` như dữ liệu quan sát thật; đồng thời ghi log `max_interpolated_gap_frames`.
5. **Làm mượt chuỗi (`smooth_keypoints`, `window_size = 3`, `method = "moving_average"`):** Áp dụng trung bình trượt có tâm kích thước 3 khung hình **chỉ trên các điểm vốn quan sát được** nhằm giảm rung giật nhỏ từ bộ ước lượng pose.
6. **Chuẩn hóa theo thân trên (`normalize_keypoints`, `method = "torso"`):** Chuyển tọa độ ảnh pixel tuyệt đối sang hệ quy chiếu gắn với chính cơ thể từng người:
   - Gốc tọa độ đặt tại **trung điểm hai vai**:
     $$\mathbf{c}_{\text{shoulder}} = \frac{\mathbf{p}_{\text{left\_shoulder}} + \mathbf{p}_{\text{right\_shoulder}}}{2}$$
     (nếu thiếu vai thì lùi về tâm `bbox`).
   - Hệ số tỷ lệ `scale` là độ dài thân trên từ trung điểm hai vai tới trung điểm hai hông `(LH + RH) / 2`, kẹp cận dưới ở `20 px`:
     $$s = \max\left(\|\mathbf{c}_{\text{shoulder}} - \mathbf{c}_{\text{hip}}\|_2,\; 20\right)$$
     (nếu thiếu hông do bàn che, lùi về $\max(1.5 \cdot d_{\text{shoulder}}, 0.5 \cdot h_{\text{bbox}}, 20)$).
   - Tọa độ chuẩn hóa làm tròn 4 chữ số thập phân (`norm_kpt_00_x .. norm_kpt_16_y`):
     $$\tilde{\mathbf{p}}_i = \frac{\mathbf{p}_i - \mathbf{c}_{\text{shoulder}}}{s}$$
   Ý nghĩa của phép chuẩn hóa này là giúp người ngồi bàn đầu (thân lớn trên ảnh) và người ngồi bàn cuối (thân nhỏ) có cùng thang kích thước và không phụ thuộc vị trí ngồi ở rìa trái hay giữa lớp.

### 3.2. Lý do chọn tần số lấy mẫu 10 FPS?

- Các hành vi học tập quan sát được ở mức tư thế (giơ tay phát biểu, cúi xuống ghi chép, quay sang trao đổi, gục đầu nghỉ) thay đổi theo thang **giây**, không đòi hỏi phân tích chuyển động siêu nhanh kiểu thể thao.
- Giảm từ `30 FPS` xuống `10 FPS` ($\Delta t = 0.1\text{ s}$) giúp **giảm 3 lần** chi phí suy luận YOLO11m-Pose và kích thước chuỗi đầu vào mô hình thời gian mà vẫn giữ mượt chuyển động tay/đầu (10 mẫu mỗi giây).

### 3.3. Tại sao cắt thành cửa sổ 4 giây và trượt 2 giây?

Trong [`src/preprocessing/windows.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/src/preprocessing/windows.py) (`build_track_windows`):
- Với `sample_fps = 10.0`, `window_seconds = 4.0` cho chiều dài chuỗi cố định **`W = 40` bước thời gian**; `stride_seconds = 2.0` cho bước nhảy **`S = 20` bước** (**gối đầu / overlap 50%**).
- **Vì sao 4 giây (`W = 40`)?** Quá ngắn (1–2s) dễ nhầm cử động vô thức như đưa tay gãi đầu hoặc ngẩng lên chớp mắt thành giơ tay/nghe giảng; quá dài (8–10s) lại trộn lẫn nhiều trạng thái chuyển tiếp làm mờ đặc trưng và mất nhiều sinh viên nếu track bị ngắt giữa chừng. Thực tế các thử nghiệm ablation (2/4/6s) đều neo mốc chuẩn tại 4 giây.
- **Vì sao bước trượt 2 giây (`S = 20`)?** Tăng gấp đôi mật độ mẫu dữ liệu phục vụ huấn luyện và đảm bảo hành vi kéo dài 3–4 giây nằm trọn trong ít nhất một cửa sổ thay vì bị chẻ đôi ở biên.
- **Kiểm tra toàn vẹn thời gian:** Hàm `build_track_windows` loại bỏ bất kỳ cửa sổ nào bị nhảy khung (`frame_idx.diff() != 1`) hoặc có khoảng hở thời gian `> 150 ms`, sau đó kiểm tra chất lượng trung bình cửa sổ (`visible_ratio >= 0.60` hoặc `upper_body_visible_ratio >= 0.72` nếu bật chế độ thân trên, và `mean_keypoint_conf >= 0.30`) để gắn `quality_state` (`VALID`, `INVALID` với lý do `LOW_VISIBILITY`/`LOW_KEYPOINT_CONF`, hoặc `TRANSITION`).

### 3.4. 94 đặc trưng (`posefeat-v2`) gồm những gì và vì sao cần?

Hàm `compute_track_features` trong [`src/preprocessing/features.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/src/preprocessing/features.py) tạo ra bản nâng cấp `posefeat-v2` gồm **94 chiều mỗi bước thời gian** (thay cho bản `posefeat-v1` 77 chiều thiếu mask):

| Nhóm đặc trưng | Số chiều | Thành phần cụ thể | Vì sao cần nhóm đặc trưng này? |
|---|---:|---|---|
| 1. Tọa độ khớp chuẩn hóa | `34` | `norm_kpt_00_x .. norm_kpt_16_y` (sau bước mặt nạ, `NaN` được gán `0.0`) | Mô tả hình dáng tư thế tĩnh tại từng thời điểm, bất biến với vị trí ngồi và tỷ lệ xa-gần |
| 2. Vận tốc khớp chuẩn hóa | `34` | $\mathbf{v}_i(t) = \frac{\tilde{\mathbf{p}}_i(t) - \tilde{\mathbf{p}}_i(t-1)}{\Delta t}$ với $\Delta t = \frac{1}{\text{sample\_fps}}$, $\mathbf{v}(0)=\mathbf{v}(1)$ | Phân biệt người đang giơ tay / đang viết / cựa quậy với người ngồi bất động |
| 3. Hình học hành vi giải thích được | `6` | `shoulder_slope` ($\operatorname{atan2}(\Delta y_{\text{shoulder}}, \Delta x_{\text{shoulder}})$), `head_proxy_x`, `head_proxy_y`, `left_hand_raised` ($\max(0, y_{LS} - y_{LW})$), `right_hand_raised` ($\max(0, y_{RS} - y_{RW})$), `head_down` ($\max(0, y_{\text{nose}} - y_{\text{mid\_shoulder}})$) | Mã hóa trực tiếp các tín hiệu nghiệp vụ cốt lõi: nghiêng vai quay sang bạn, đầu hướng lệch hay cúi xuống bàn, tay giơ cao hơn vai |
| 4. Năng lượng chuyển động | `1` | `motion_energy` $= \sqrt{\frac{1}{34}\sum v^2}$ (RMS vận tốc) | Tóm tắt mức độ hoạt động tổng thể của toàn thân trên trong khung hình |
| 5. Tín hiệu chất lượng đầu vào | `2` | `visible_ratio`, `mean_keypoint_conf` | Cho mô hình biết mức độ đáng tin của pose ở từng khung hình |
| 6. Mặt nạ khớp hiện diện (`v2`) | `17` | `kpt_mask_00 .. kpt_16`: `1.0` nếu khớp hữu hạn trước khi điền `0.0`, ngược lại `0.0` | **Then chốt của `posefeat-v2`**: giúp mạng phân biệt tọa độ `(0, 0)` thật (ngay trung điểm vai) với khớp bị thiếu/bị bàn che phải gán `0.0` |
| **Tổng cộng** | **`94`** | `34 + 34 + 6 + 1 + 2 + 17` | Biểu diễn đầy đủ Hình học + Động học + Độ tin cậy điểm khớp |

### 3.5. Đầu ra của giai đoạn này là gì cho giai đoạn tiếp theo?

Đầu ra của bước cắt cửa sổ gồm 2 thành phần đồng bộ qua khóa `window_id` (`{session_id}_{camera_id}_trk{track_id:03d}_w{window_idx:04d}`):
1. **Kho tensor đặc trưng (`.npz`):** Mảng 3 chiều `X` có kích thước `[N, 40, 94]` (VD: `data/benchmarks/macro_f1_0491/pose_windows.npz` chứa `23,394 × 40 × 94` cửa sổ) dùng trực tiếp để huấn luyện hoặc suy luận mô hình.
2. **Bảng manifest cửa sổ (`.csv`):** Chứa `window_id, session_id, camera_id, track_id, t_start_ms, t_end_ms, quality_state, mean_visible_ratio, mean_pose_confidence, zone_id, ...`. Từ bảng `window_id` này, hệ thống xuất phiếu lấy mẫu để đưa vào tool gán nhãn. *(Lưu ý: người gán nhãn trong Studio nhìn **video `.mp4` + khung bbox/skeleton từ `poses.csv`** và gợi ý tham khảo theo `window_id`, không đọc mảng số `[40, 94]`.)*

---

## Giai đoạn 4A: Gán nhãn bằng Tool (Trạng thái, Hành vi, Nguồn)

### 4A.1. Đầu vào của phần gán nhãn gồm những gì?

Theo [`app/annotation_app.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/app/annotation_app.py), [`app/studio_view.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/app/studio_view.py) và [`docs/HUONG_DAN_GAN_NHAN_STUDIO_V2.md`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/docs/HUONG_DAN_GAN_NHAN_STUDIO_V2.md), công cụ gán nhãn đọc đồng bộ:
- **Danh sách cửa sổ cần gán (`.csv`):** Mỗi dòng là một `window_id` cần người duyệt/gán nhãn.
- **Tệp pose (`poses/*.csv`):** Dùng để vẽ chính xác hộp `bbox`, `track_id` và 17 khớp xương lên đúng sinh viên mục tiêu trong cửa sổ 4 giây (tránh gán nhầm sang bạn bên cạnh).
- **Video gốc nội bộ (`.mp4`):** Hiển thị đoạn clip 4 giây thực tế (kèm tùy chọn xem toàn khung hình hoặc zoom vào sinh viên).
- **Gợi ý AI tham khảo (`ai_suggestions.json` hoặc bảng `ai_assist`):** Tùy chọn hiển thị gợi ý dự đoán ban đầu để tăng tốc rà soát, kèm quy tắc không để gợi ý làm lệch nhận định quan sát.

### 4A.2. Quy tắc gán nhãn chi tiết là gì?

Hợp đồng nhãn được khóa cứng tại [`src/contracts/labels.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/src/contracts/labels.py), [`src/contracts/annotation_rubric.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/src/contracts/annotation_rubric.py), [`docs/annotation_guide.md`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/docs/annotation_guide.md) và [`docs/dataset_schema.md`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/docs/dataset_schema.md):

1. **Trạng thái quan sát (`annotation_state`):**
   - `VALID`: Nhìn thấy rõ thân trên và hành vi ổn định trong đa số cửa sổ ($\ge 3/4$ thời lượng cửa sổ, tức $\ge 3\text{ s}$ trong `4s`).
   - `OCCLUDED`: Bị bàn, người khác, góc khuất che phần lớn thân trên/cánh tay khiến không đủ căn cứ kết luận.
   - `TRANSITION`: Đang chuyển pha rõ rệt hoặc đổi tư thế lưng chừng ngay giữa cửa sổ 4s.
   - `INVALID`: Hỏng tracking (nhảy ID sang người khác), khung hình lỗi hoặc gần như không thấy người.
   *(Chỉ những mẫu `VALID` mới đưa vào huấn luyện/đánh giá phân loại 3 lớp.)*

2. **Pha lớp học (`class_phase`):** `lecture`, `individual_work`, `discussion`, `break`, `presentation` — vì cùng một tư thế có thể mang mức tham gia khác nhau tùy pha (ví dụ nhìn xuống bàn khi giảng vs khi tự làm bài).

3. **Hành vi nguyên tử quan sát được (`atomic_behavior`):** Bao gồm 6 mã hành vi quan sát trực tiếp (như `HAND_RAISED`, `WRITING_OR_LAPTOP` / ghi chép–thao tác học tập, `ATTENDING_FRONT_OR_BOARD` / hướng về bảng–giảng viên, `HEAD_DOWN_ON_DESK` / gục đầu xuống bàn, `PEER_INTERACTION` / quay sang trao đổi, và `OTHER_OBSERVABLE` — hành vi quan sát khác).

4. **Quy tắc ánh xạ sang 3 nhãn mục tiêu chuẩn (`participation_label`):**
   - `HIGH_OBSERVED_PARTICIPATION`: Biểu hiện tham gia học tập quan sát rõ nhất (VD: giơ tay phát biểu, tích cực ghi chép/thao tác học liệu, chăm chú hướng lên bảng hoặc thảo luận đúng pha).
   - `MODERATE_OBSERVED_PARTICIPATION`: Ngồi ổn định, tư thế học tập trung tính/thụ động hơn, không rõ hành vi cao hay thấp nổi bật.
   - `LOW_OBSERVED_PARTICIPATION`: Gục đầu xuống bàn, quay lưng/hướng lệch khỏi hoạt động lớp kéo dài, không tham gia vào tác vụ học tập đang diễn ra.
   - `UNCERTAIN`: **Tuyệt đối không phải lớp huấn luyện thứ 4** — đây chỉ là trạng thái đầu ra của cổng bất định khi suy luận.

5. **Nguồn gốc nhãn (`label_source`) — Bắt buộc truy vết:**
   - `HUMAN`: Do người gán nhãn trực tiếp trên tool.
   - `ADJUDICATED`: Đã qua phân xử/chốt nhãn khi 2 người gán nhãn bất đồng.
   - `WEAK_RULE` / `AI_POSE_CONSENSUS`: Nhãn sinh bằng luật yếu hoặc đồng thuận AI; `WEAK_RULE` bắt buộc kèm `label_rule_version` và **không bao giờ được trộn âm thầm làm ground truth kiểm thử độc lập**.

### 4A.3. Đầu ra của giai đoạn này gồm những gì?

- Bảng CSV chuẩn hóa theo `window_id` chứa tối thiểu: `window_id`, `session_id`, `track_id`, `t_start_ms`, `t_end_ms`, `annotation_state`, `class_phase`, `atomic_behavior`, `participation_label`, `label_source`, `annotator_id` / `notes`.
- Ví dụ thực tế trong repository:
  - Bộ chuẩn 600 mẫu được người rà soát/duyệt: [`data/benchmarks/dataset_600_tai_test_v2/`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/data/benchmarks/dataset_600_tai_test_v2/dataset_manifest.json) (`200` train / `100` val / `300` test, sau khi lọc `OCCLUDED` còn `168 / 90 / 275` mẫu `VALID` để benchmark).
  - Bộ đầy đủ có nguồn gốc nhãn tách bạch: [`data/benchmarks/macro_f1_0491/`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/data/benchmarks/macro_f1_0491/dataset_manifest.json) (gồm `annotations/train_full.csv`, `val_annotator_a.csv`, `test_form_for_scoring.csv` với tổng cộng `23,394` cửa sổ được đóng băng chỉ số chia tập).

---

## Giai đoạn 4B: Chia tập Train / Val / Test + Huấn luyện & Chọn mô hình

### 4B.1. Chia tập Train, Val, Test theo phiên và thời gian như thế nào?

Nguyên tắc bất di bất dịch trong `AGENTS.md`: **cấm chia ngẫu nhiên (random split) từng khung hình hoặc từng cửa sổ**, vì cửa sổ trượt 2 giây gối 50% dữ liệu với cửa sổ liền kề — nếu chia ngẫu nhiên, mô hình học thuộc lòng người và bối cảnh giây thứ 10 để đoán giây thứ 12 (*data leakage*). Dự án áp dụng 2 tầng chia tùy nguồn ghi hình:

1. **Chia theo phiên độc lập (`split-v0.1` trong [`data/splits/`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/data/splits/train_sessions.txt) & [`scripts/build_dataset.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/scripts/build_dataset.py)):**
   - `train_sessions.txt`: `class_1`, `class_2`, `class_3`, `class_4`, `class_5`, `session_001`, `session_002`
   - `val_sessions.txt`: `session_003`, `session_004`
   - `test_sessions.txt`: `session_005`, `session_006`
   - Hàm `validate_splits` từ chối build nếu có bất kỳ phiên nào trùng nhau giữa Train/Val/Test.

2. **Chia theo trình tự thời gian kèm vùng đệm `±30s` (`split-v0.1-chronological-embargo30s`):**
   - Áp dụng khi các đoạn được cắt từ cùng một buổi quay dài liên tục (ví dụ nguồn `IMG_3354` trong [`data/benchmarks/dual_label_600/selection_before_test.json`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/data/benchmarks/dual_label_600/selection_before_test.json) và [`data/benchmarks/dataset_600_tai_test_v2/dataset_manifest.json`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/data/benchmarks/dataset_600_tai_test_v2/dataset_manifest.json)).
   - Các lát cắt được xếp theo **thứ tự thời gian tăng dần** (`Train` → `Val` → `Test`), không trộn lẫn quá khứ–tương lai.
   - Tại mỗi biên giữa Train–Val và Val–Test, hệ thống loại bỏ toàn bộ cửa sổ nằm trong **vùng đệm embargo $\pm 30\text{ giây}$ (`embargo_ms_each_side = 30000`)** ở hai phía biên, triệt tiêu hoàn toàn hiện tượng gối cửa sổ trượt 2s và quán tính tư thế kéo dài qua ranh giới chia tập.

### 4B.2. Huấn luyện như thế nào và dùng công cụ gì?

- **Thư viện chính:** `PyTorch` (cho LSTM, TCN, TwoSourceNet, Temperature Scaling), `scikit-learn` & `joblib` (cho Logistic Regression, ExtraTrees, chuẩn hóa Z-score), `NumPy`/`Pandas`, quản lý cấu hình bằng `YAML`.
- **Luồng CLI chuẩn ([`scripts/train.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/scripts/train.py)):**
  - Cố định seed (`set_seed(42)`), đọc tensor `.npz`, cân bằng mất cân đối lớp bằng **Cross-Entropy có trọng số lớp** (*class-weighted loss*) và trọng số theo track `1/sqrt(n_track)` (tránh 1 sinh viên xuất hiện lâu chi phối toàn bộ gradient).
  - Tối ưu bằng Adam/AdamW, dừng sớm (*early stopping*) dựa trên `Macro-F1` của tập Val (không bao giờ chọn epoch/siêu tham số theo tập Test).
  - Lưu đầy đủ chữ ký tái lập: `experiment_id`, `config_sha256`, `checkpoint_sha256`, `git_commit`, `dataset_version`, `split_version`.

### 4B.3. Các mô hình LSTM, TCN, Logistic là gì và vì sao lựa chọn?

| Mô hình | Bản chất kiến trúc trong code | Vì sao được lựa chọn cho bài toán? |
|---|---|---|
| **Logistic Regression** (`linear_aggregate.joblib`) | Mô hình tuyến tính đa lớp nhận vector tóm tắt thống kê chuỗi (như trung bình 4 phần tư 1s `pose_quarter_summary`, độ lệch chuẩn kẹp `±12`, phân vị/tốc độ trong `pose_stats`) | Ổn định trên dữ liệu vừa/nhỏ, ít overfit, trọng số dễ diễn giải và phản ứng tốt khi cần kết hợp dữ liệu quy mô lớn với trọng số mẫu |
| **LSTM** (`ParticipationLSTM` trong [`src/models/lstm.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/src/models/lstm.py)) | `nn.LSTM` (mặc định `hidden_size=128`, `num_layers=2`, `dropout=0.30`), lấy trung bình kết hợp `0.5 * (avg_pool + last_step)` qua đầu phân loại `Linear → ReLU → Dropout → Linear(3)` | Nắm bắt trực tiếp diễn biến tuần tự 40 bước và bộ nhớ ngữ cảnh ngắn hạn (VD: tay đưa lên rồi giữ yên trong 3 giây) |
| **TCN** (`ParticipationTCN` trong [`src/models/tcn.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/src/models/tcn.py)) | 4 tầng `CausalConvBlock` dùng tích chập 1D nhân quả giãn nở (`dilation = 2^level`, `kernel_size=3`), cắt phần đệm tương lai `out[..., :-padding]` để bảo toàn tính nhân quả, kèm `BatchNorm1d`, `ReLU`, kết nối tắt `residual`, sau đó nối `concat(avg_pool, last_step)` vào MLP 2 lớp | Song song hóa nhanh hơn LSTM, thu nhận đa thang thời gian từ rung chuyển vi mô `0.3s` ở tầng đầu đến cả cửa sổ 4s ở tầng sâu mà không bị suy giảm gradient dài hạn |

> [!TIP]
> **Tính trường tiếp nhận (Receptive Field) của TCN trong [`src/models/tcn.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/src/models/tcn.py):** Với `kernel_size = 3`, `num_levels = 4` ($d \in \{1, 2, 4, 8\}$), mỗi bước thời gian ở tầng cuối quan sát được:
> $$RF = 1 + \sum_{l=0}^{L-1} (K - 1) \cdot 2^l = 1 + 2 \cdot (1 + 2 + 4 + 8) = 31\text{ khung hình } (\approx 3.1\text{ giây})$$
> Kết hợp thêm `avg_pool` trên cả 40 bước, đầu phân loại bao quát trọn vẹn cửa sổ 4 giây.

### 4B.4. Làm rõ cơ chế kết hợp TCN + Logistic (và mở rộng Ensemble V2)

Trong [`reports/benchmarks/improve_macro_f1_20261127/improve.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/reports/benchmarks/improve_macro_f1_20261127/improve.py) và [`src/models/reviewed_ensemble.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/src/models/reviewed_ensemble.py), **TCN và Logistic Regression đóng vai trò bổ trợ cấu trúc cho nhau**:

1. **Tầng 1 — Tổ hợp gốc `blend_full50` (Test Macro-F1 = `0.4914`, Acc = `53.64%` trên 3,369 cửa sổ):**
   - **Nhánh Logistic Regression (`linear_aggregate.joblib`):** Học từ **`6,849` cửa sổ** tập Train mở rộng (`HUMAN_REVIEW_OR_IMPORT` + `HUMAN_TRACK_PROPAGATED`), trích thống kê phân đoạn thời gian, dùng trọng số cân bằng track $\frac{1}{\sqrt{n_{\text{track}}}}$ nhân cân bằng lớp $\sqrt{\text{mass}/\text{class\_mass}}$, cộng thêm độ lệch prior logit `[+0.35, 0, -0.35]` (giảm thiên lệch dự đoán dồn vào lớp `LOW`). Nhánh này bắt tốt phân bố nền và thống kê tư thế tổng thể.
   - **Nhánh TCN (`tcn_expanded_astra.pt`):** Học từ **`2,326` cửa sổ** có độ tinh sạch hình học cao hơn (`168` `REFERENCE_600` + `2,155` `AI_POSE_CONSENSUS` + `3` `ASTRA_VISUAL_REVIEW`), chuẩn hóa Z-score theo tập train và kẹp trong `[-8, +8]`. Nhánh này nắm bắt động học chuỗi theo từng khung 0.1s mà vectơ thống kê bị mất.
   - **Trộn xác suất 50/50:**
     $$P_{\text{blend\_full50}}(c \mid x) = 0.5 \cdot P_{\text{LogReg}}(c \mid x) + 0.5 \cdot P_{\text{TCN}}(c \mid x)$$

2. **Tầng 2 — Tinh chỉnh cặp `blend_full50_reviewed_high_low` (Test Macro-F1 = `0.5177`, Acc = `56.25%`):**
   - Khi nhiều mẫu `HIGH` và `LOW` vẫn bị kéo về lớp đa số `MODERATE`, mô hình bổ sung `pair_trees.joblib` (*ExtraTrees* nhị phân phân biệt `HIGH` vs `LOW`) để điều chỉnh xác suất cặp biên theo công thức trộn `0.85 * base + 0.15 * mass * pair` trên 2 lớp đối cực.

3. **Tầng 3 — Tổ hợp theo từng lớp `reviewed_pose_classwise_v2` (Test Macro-F1 = `0.5430`, Acc = `60.58%` trên 3,369 cửa sổ; Macro-F1 = `0.4538`, Acc = `55.74%` trên 244 mẫu tham chiếu):**
   - Bổ sung nhánh `pose_stats` đưa qua **TwoSourceNet** (`source_model.pt`, MLP 2 đầu học cả nhãn người duyệt và đồng thuận AI) kết hợp **ExtraTrees** (`pose_visual_trees.joblib`), rồi pha với nền `blend_full50` bằng **trọng số riêng từng lớp `w = [0.80, 0.25, 0.25]`** cho `[HIGH, MODERATE, LOW]`:
     $$P_{\text{v2}}(c \mid x) = \frac{w_c \cdot P_{\text{base}}(c \mid x) + (1 - w_c) \cdot P_{\text{aux}}(c \mid x)}{\sum_{k=0}^{2} \left[w_k \cdot P_{\text{base}}(k \mid x) + (1 - w_k) \cdot P_{\text{aux}}(k \mid x)\right]}$$
   *(Trọng số được chốt hoàn toàn trên tập Val trước khi mở khóa tập Test.)*

### 4B.5. Đầu vào và đầu ra của giai đoạn huấn luyện là gì?

- **Đầu vào:** Tensor `X_train`, `X_val`, `X_test` dạng `[N, 40, 94]` (float32), vector nhãn `y` dạng số nguyên `{0, 1, 2}` (các mẫu `-1`/không hợp lệ bị lọc bỏ trước khi tính loss), cùng `window_id` tương ứng.
- **Đầu ra:**
  - Trọng số tốt nhất tại `models/checkpoints/<experiment>.pt` (hoặc thư mục đóng băng `models/ensembles/reviewed_v2/`).
  - Bảng lịch sử huấn luyện theo epoch `training_history.csv`.
  - Tệp tổng kết `metrics.json` và `metadata.json` chứa cấu hình, seed, chỉ số Val/Test và tham số calibration.

---

## Giai đoạn 5: Đánh giá và Suy luận

### 5.1. Dùng gì để đánh giá? Đánh giá cái gì và như thế nào?

Hệ thống dùng [`scripts/evaluate.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/scripts/evaluate.py), [`src/training/trainer.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/src/training/trainer.py) và [`src/uncertainty/gate.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/src/uncertainty/gate.py). Nguyên tắc nối dữ liệu cực kỳ nghiêm ngặt: **bắt buộc ghép kết quả với bảng metadata theo khóa `window_id`**, không ghép theo thứ tự hàng, và kiểm tra nhãn giữa tensor `.npz` và file `.csv` khớp 100% trước khi tính điểm.

Hệ thống đánh giá 3 khía cạnh:
1. **Chất lượng phân loại thô (*Raw metrics*) & sau cổng bất định (*Accepted metrics*):** Đánh giá cả khi giữ mọi cửa sổ và khi chỉ chấm những cửa sổ vượt qua `Uncertainty Gate`.
2. **Độ hiệu chỉnh xác suất & đường cong Accuracy–Coverage:** Kiểm tra xem xác suất dự đoán $p_{\max}$ có thực sự tương ứng với tỷ lệ đoán đúng hay bị tự tin thái quá, thông qua chỉ số `ECE` (*Expected Calibration Error*) và đường cong khi quét ngưỡng `min_probability`.
3. **Phân tách theo phiên, vùng lớp (3×3) và nguồn nhãn (`metric_scope`):** Luôn in kèm cỡ mẫu $N$ và gắn nhãn rõ đây là `human_labels`, `weak_rule_labels` hay `mixed_labels` để tránh ngộ nhận nhãn yếu là hành vi người thật.

### 5.2. Chi tiết các công thức đánh giá

Gọi ma trận nhầm lẫn cho 3 lớp $C = \{0, 1, 2\}$ là $M \in \mathbb{Z}_{\ge 0}^{3 \times 3}$ với $M_{c, k}$ là số cửa sổ có nhãn thật $c$ và dự đoán $k$:

1. **Precision, Recall và F1 từng lớp $c$** (trong `compute_multiclass_metrics`):
   - $\text{TP}_c = M_{c,c}$, $\;\text{FP}_c = \sum_{i \ne c} M_{i,c}$, $\;\text{FN}_c = \sum_{j \ne c} M_{c,j}$
   $$\text{Precision}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FP}_c}, \qquad \text{Recall}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FN}_c}, \qquad \text{F1}_c = \frac{2 \cdot \text{Precision}_c \cdot \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}$$
   - *Ý nghĩa:* $\text{Precision}_c$ đo độ sạch khi mô hình báo lớp $c$; $\text{Recall}_c$ đo tỷ lệ bắt được lớp $c$ trong thực tế; $\text{F1}_c$ là trung bình điều hòa phạt nặng nếu một trong hai quá thấp.

2. **Macro-F1 (chỉ số chính chọn mô hình):**
   $$\text{Macro-F1} = \frac{1}{3} \sum_{c=0}^{2} \text{F1}_c$$
   - *Ý nghĩa:* Vì lớp `MODERATE` thường chiếm đa số áp đảo trong lớp học, Accuracy dễ bị "ảo tưởng" khi mô hình chỉ cần đoán toàn `MODERATE`. Macro-F1 chia đều trọng số $\frac{1}{3}$ cho cả 3 lớp `HIGH`, `MODERATE`, `LOW` nên ép mô hình phải nhận diện tốt cả hai lớp thiểu số.

3. **Balanced Accuracy và Overall Accuracy:**
   $$\text{Balanced Acc} = \frac{1}{3} \sum_{c=0}^{2} \text{Recall}_c, \qquad \text{Accuracy} = \frac{\sum_{c=0}^{2} M_{c,c}}{\sum_{i,j} M_{i,j}}$$

4. **Độ đồng thuận Cohen's Kappa ($\kappa$)** (dùng đánh giá đồng thuận giữa 2 người gán nhãn hoặc giữa người và mô hình):
   $$\kappa = \frac{p_o - p_e}{1 - p_e}, \quad \text{với } p_o = \frac{\sum_c M_{c,c}}{N},\;\; p_e = \frac{\sum_c \left(\sum_j M_{c,j}\right)\left(\sum_i M_{i,c}\right)}{N^2}$$
   - *Ý nghĩa:* Trừ đi tỷ lệ trùng khớp ngẫu nhiên $p_e$ do phân bố lệch lớp. $\kappa = 0$ tương đương đoán may rủi, $\kappa \to 1$ là đồng thuận hoàn hảo.

5. **Tỷ lệ phủ (*Coverage*) và Tỷ lệ bất định (*Uncertain Rate*):**
   $$\text{Coverage} = \frac{N_{\text{accepted}}}{N}, \qquad \text{Uncertain Rate} = 1 - \text{Coverage}$$
   Một cửa sổ bị đưa về `UNCERTAIN` theo thứ tự kiểm tra trong `explain_uncertainty_gate`:
   - `visible_ratio < 0.60` (hoặc nếu bật chế độ thân trên: `upper_body_visible_ratio < 0.72`) $\rightarrow$ `LOW_VISIBILITY`
   - `mean_pose_confidence < 0.30` $\rightarrow$ `LOW_KEYPOINT_CONF`
   - $\max_c \hat{p}_c < \tau_{\text{prob}}$ (mặc định baseline `0.60`) $\rightarrow$ `LOW_MODEL_CONF`
   - Đạt cả 3 điều kiện $\rightarrow$ `ACCEPTED`

6. **Temperature Scaling & Expected Calibration Error (ECE, 10 bins):**
   - **Temperature Scaling** (tìm $T > 0$ bằng L-BFGS tối thiểu hóa Cross-Entropy trên tập Val):
     $$\hat{p}_c = \frac{\exp(z_c / T)}{\sum_{k=0}^{2} \exp(z_k / T)}$$
   - **ECE** chia khoảng tự tin $(0, 1]$ thành $B = 10$ khoảng $I_m = \left(\frac{m-1}{10}, \frac{m}{10}\right]$:
     $$\text{ECE} = \sum_{m=1}^{10} \frac{|I_m|}{N} \left|\operatorname{acc}(I_m) - \operatorname{conf}(I_m)\right|$$
   - *Ý nghĩa:* ECE càng nhỏ gần `0`, xác suất mô hình đưa ra càng đáng tin để cắt ngưỡng cổng bất định.

### 5.3. Nếu độ chính xác thấp, có thể hiệu chỉnh như thế nào?

Dựa trên các cơ chế đã kiểm chứng thực tế trong repository, có 5 hướng hiệu chỉnh theo đúng nguyên tắc **chỉ tinh chỉnh trên Val/Train, không dò tìm trên Test**:

1. **Hiệu chỉnh làm sạch & trọng số đầu vào:** Áp dụng chuẩn hóa Z-score đặc trưng (`±8` hoặc `±12`), gắn trọng số nghịch đảo mật độ track $\frac{1}{\sqrt{n_{\text{track}}}}$ và trọng số lớp $\sqrt{\text{mass}/\text{class\_mass}}$ để track xuất hiện lâu hoặc lớp đa số không áp đảo hàm mất mát.
2. **Hiệu chỉnh xác suất sau huấn luyện (*Post-hoc Calibration*):** Bật `--calibrate` trong `scripts/train.py` để tối ưu nhiệt độ $T$ (*Temperature Scaling*) làm mềm độ tự tin thái quá, hoặc áp dụng hiệu chỉnh log-prior (như `[+0.35, 0, -0.35]` trong `improve.py`).
3. **Tối ưu ngưỡng cổng bất định trên đường cong Accuracy–Coverage:** Chọn ngưỡng $\tau_{\text{prob}}$ trên tập Val (VD: ràng buộc `--min-validation-coverage 0.90`) để lọc bỏ các ca mơ hồ thay vì ép đoán sai.
4. **Tổ hợp mô hình bổ trợ & tinh chỉnh từng lớp (*Classwise Ensemble*):** Trên bộ kiểm thử mở rộng `3,369` cửa sổ, chuỗi nâng cấp thực tế đã đưa Test Macro-F1 từ **`0.4914`** (`blend_full50`, Acc `53.64%`) lên **`0.5177`** (`blend_full50_reviewed_high_low`, Acc `56.25%`) và đạt **`0.5430`** (`reviewed_pose_classwise_v2`, Acc `60.58%`).
5. **Nâng chất lượng nhãn đầu vào:** Giảm nhiễu nhãn yếu và bổ sung nhãn đã qua người duyệt chéo; thực tế khi huấn luyện `LSTM (128, 2 lớp)` có Z-score trên tập mở rộng từ bộ tham chiếu 600 mẫu (`dual_label_600`), Macro-F1 đạt **`0.5559`** (Acc `60.45%` trên 268 mẫu `adj_v03`) và **`0.5572`** (Acc `60.36%` trên 275 mẫu `tai_v2`).

### 5.4. Suy luận cái gì và dùng gì để suy luận?

- **Suy luận cái gì?** Cho mỗi cửa sổ 4 giây của từng `track_id`, suy luận xác suất 3 lớp `(p_high, p_moderate, p_low)`, nhãn thô `pred_label`, nhãn qua cổng `gated_label` (`HIGH / MODERATE / LOW / UNCERTAIN`) cùng lý do cổng (`gate_reason`), rồi tổng hợp theo phút và theo vùng lớp 3×3 (`F/M/B-L/C/R`).
- **Dùng gì để suy luận?**
  - Dòng lệnh chuẩn: [`scripts/predict_video.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/scripts/predict_video.py) (nhận `--video` hoặc file pose `.csv`, `--checkpoint` `.pt` hoặc `--ensemble-mode` từ `reviewed_v2`).
  - Lõi API tái sử dụng: `ReviewedEnsemblePredictor` và `analyze_video_with_ensemble` trong [`src/models/reviewed_ensemble.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/src/models/reviewed_ensemble.py).

---

## Giai đoạn 6: Demo và Báo cáo

### 6.1. Demo được xây dựng như thế nào?

Hệ thống cung cấp **hai giao diện Demo** tách bạch hoàn toàn khỏi code huấn luyện (chỉ gọi module suy luận và báo cáo):

1. **Ứng dụng Desktop trực quan ([`app/video_demo_desktop.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/app/video_demo_desktop.py)):**
   - Xây dựng bằng Python `tkinter` / `ttk`, `OpenCV` (`cv2`) và `Pillow` (`ImageTk`), tách luồng xử lý AI bằng `threading` + `Queue` để giao diện không bị đơ khi trích pose/suy luận.
   - Cho phép mở video lớp học hoặc video mẫu (`data/sample/lop_hoc_mau_pexels_8198511.mp4`), chọn 1 trong 3 biến thể tổ hợp mô hình đã đóng băng, phát/tua video gắn khung chữ nhật + khung xương 17 khớp tô màu theo nhãn thời gian thực (`HIGH` xanh, `MODERATE` vàng cam, `LOW` đỏ, `UNCERTAIN` xám), lọc theo `Track ID` và bấm trực tiếp vào từng cửa sổ 4s trong bảng `Treeview` để nhảy tới đúng thời điểm đó.

2. **Web Dashboard phân tích & báo cáo ([`app/streamlit_app.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/app/streamlit_app.py)):**
   - Xây dựng bằng `Streamlit` + `Plotly`, gồm 6 tab chức năng:
     1. **🎬 Demo Video Tập Test:** Xem nhanh hoặc chạy suy luận trên `session_005` / `session_006`, tra cứu theo `Track ID`, lọc nhãn, đối chiếu GT nếu có và tải CSV/JSON.
     2. **Chạy suy luận:** Cho phép tải lên video mới (`.mp4/.mov/.avi/.mkv`) hoặc tệp pose `.csv`, chọn mô hình (`reviewed_pose_classwise_v2`, `blend_full50_reviewed_high_low`, `blend_full50`, hoặc checkpoint `.pt` trong `reports/experiments/`), chỉnh ngưỡng `min_probability`, chọn cấu hình pose và bấm chạy pipeline cục bộ qua `scripts/predict_video.py`.
     3. **Diễn biến theo thời gian:** Gọi `aggregate_timeline` vẽ biểu đồ phân bố số cửa sổ `HIGH / MODERATE / LOW / UNCERTAIN` theo từng phút và lọc theo pha lớp học.
     4. **Bản đồ vùng lớp & Xuất báo cáo:** Gọi `aggregate_zones` vẽ heatmap lưới `3×3` (`FRONT/MIDDLE/BACK × LEFT/CENTER/RIGHT`) kèm cảnh báo nếu cỡ mẫu $N$ nhỏ (`N < 20`), đồng thời gọi `export_bundle` xuất bộ báo cáo ẩn danh.
     5. **Tổng quan experiment:** Hiển thị `metadata.json`, `evaluation_report.json` và `metric_scope`.
     6. **Preview ẩn danh:** Phát video đã làm mờ vùng đầu (*head-blurred overlay*) hoặc khung xương để bảo vệ danh tính sinh viên.

### 6.2. Demo kết nối với mô hình AI đã huấn luyện như thế nào?

- **Ứng dụng Desktop (`app/video_demo_desktop.py`)** import trực tiếp hàm `analyze_video_with_ensemble` từ [`src/models/reviewed_ensemble.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/src/models/reviewed_ensemble.py). Hàm này nạp sẵn 5 tệp trọng số đã đóng băng kèm kiểm tra chữ ký `SHA-256` trong `models/ensembles/reviewed_v2/` (`linear_aggregate.joblib`, `tcn_expanded_astra.pt`, `pair_trees.joblib`, `pose_visual_trees.joblib`, `source_model.pt`).
- **Web Dashboard (`app/streamlit_app.py`)** kết nối qua 2 kênh:
  - Khi chạy suy luận mới ở Tab 2, app kích hoạt [`scripts/predict_video.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/scripts/predict_video.py) qua `subprocess`, truyền vào `ensemble::reviewed_pose_classwise_v2` (hoặc đường dẫn tệp checkpoint `.pt`), lưu kết quả xuống `reports/inference/<run_id>/` (`predictions.csv`, `inference_meta.json`, `head_blurred_preview.mp4`, gói xuất `results.csv`, `timeline.csv`, `zone_summary.csv`, `summary.json`).
  - Các tab biểu đồ và báo cáo đọc lại chính thư mục `reports/inference/` hoặc `reports/experiments/` đó qua `src.reporting`.

### 6.3. Bước trích xuất và `track_id` trong Demo có vẫn dùng YOLO11m-Pose không?

**Có.** Khi người dùng đưa vào một video thô (`.mp4`, `.mov`, ...) ở cả hai giao diện:
- Trong hàm `analyze_video_with_ensemble` ([`src/models/reviewed_ensemble.py`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/src/models/reviewed_ensemble.py)), hệ thống mặc định tìm và nạp **`yolo11m-pose.pt`** kèm cấu hình [`configs/experiments/yolo11_feat94_weak_v02_rules.yaml`](file:///d:/ThiGiacMayTinh/observable-learning-engagement/configs/experiments/yolo11_feat94_weak_v02_rules.yaml), chạy `extract_poses_from_video(..., track=True)` với **ByteTrack** ở `10 FPS` (chỉ tự lùi về `yolov8n-pose.pt` nếu máy không có file `yolo11m-pose.pt`).
- Trên giao diện Web Streamlit (Tab **Chạy suy luận**), người dùng có thể chủ động chọn giữa **`YOLO11m Pose HD (1280px)`** (`configs/experiments/pose_yolo11m_hd.yaml`) hoặc **`YOLOv8n Pose`** (`configs/baseline.yaml`) trước khi nhấn chạy suy luận. *(Nếu người dùng tải lên trực tiếp file `poses.csv` đã trích sẵn thì hệ thống bỏ qua bước YOLO11m/ByteTrack và đi thẳng vào bước tiền xử lý Giai đoạn 3.)*

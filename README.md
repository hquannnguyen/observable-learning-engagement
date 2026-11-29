# CVF25PRJ10 — Phân tích mức độ tham gia học tập từ tín hiệu hành vi quan sát được

**Mã đề tài:** `CVFP26BCPPRJC012`  
**Nhóm:** `CVF25PRJ10`  
**Nhánh phát triển hiện tại:** `feature/ver2`

## Thành viên

| STT | Mã sinh viên | Họ và tên | Vai trò chính |
|---:|---|---|---|
| 1 | B23DCPT250 | Vũ Văn Phong | Dữ liệu, gán nhãn, kiểm định chất lượng (QA) |
| 2 | B23DCPT262 | Nguyễn Hữu Quân | Pose, tracking, tiền xử lý, tích hợp hệ thống |
| 3 | B23DCPT277 | Vũ Đức Tài | LSTM, TCN, huấn luyện, hiệu chỉnh, đánh giá |
| 4 | B23DCPT306 | Nguyễn Dũng Tiến | Streamlit, ứng dụng demo, ẩn danh, báo cáo |

---

## 1. Mục tiêu & phạm vi hệ thống

Xây dựng hệ thống phân tích chuỗi video lớp học để **ước lượng mức độ tham gia học tập quan sát được** (*observable learning participation*) từ tư thế khung xương và chuyển động theo thời gian.

Hệ thống **không** suy diễn cảm xúc, động cơ, ý định, năng lực tiếp thu, mức độ tập trung nội tâm hay nhận diện danh tính người học. Chi tiết phạm vi và thuật ngữ chuẩn xem tại [`docs/scope.md`](docs/scope.md).

### Thuật ngữ chuẩn

| Nên dùng | Không dùng làm kết luận của hệ thống |
|---|---|
| `observable participation` / mức độ tham gia học tập quan sát được | "sinh viên lười", "buồn chán", "mất tập trung", "không có động lực" |
| `pose features` / `motion features` / `pose quality` | Đoán trạng thái tâm lý / chú ý nội tại |
| `head-orientation proxy` | "đang nhìn chính xác vào …" (khi chỉ dùng pose 2D) |
| `anonymous track ID` | Ánh xạ `track_id ↔ tên/MSSV` hay nhận diện khuôn mặt |

---

## 2. Input / Output chính thức

### Input
- Video lớp học hoặc tệp pose trích xuất sẵn (`poses.csv` / `.parquet`).
- Chuẩn khuyến nghị: `1920x1080`, `25–30 FPS` nguồn (lấy mẫu xuống **`10 FPS`**), không yêu cầu thu âm thanh.
- Metadata cho 11 phiên lớp học (`session_001`–`session_006` và `class_1`–`class_5`) nằm trong `data/raw/*/metadata.json`.

### Output chuẩn (`src/contracts/labels.py`)
- **3 nhãn huấn luyện chuẩn (canonical labels):**
  - `HIGH_OBSERVED_PARTICIPATION`
  - `MODERATE_OBSERVED_PARTICIPATION`
  - `LOW_OBSERVED_PARTICIPATION`
- **Trạng thái cổng bất định (chỉ xuất ở bước suy luận/đánh giá):**
  - `UNCERTAIN` — sinh ra khi thiếu điểm khớp (`LOW_VISIBILITY`), độ tin cậy pose thấp (`LOW_KEYPOINT_CONF`) hoặc xác suất dự đoán chưa vượt ngưỡng (`LOW_MODEL_CONF`).
- **Nhãn hiển thị trên UI/báo cáo:** `HIGH` / `MODERATE` / `LOW` / `UNCERTAIN`.

---

## 3. Pipeline kỹ thuật & mô hình

```text
Video lớp học + Metadata (phiên, camera, pha lớp)
    ↓
Frame Sampling (10 FPS)
    ↓
YOLO11m-Pose (17 COCO keypoints; baseline có hỗ trợ YOLOv8n-Pose)
    ↓
ByteTrack (gán anonymous track_id; benchmark thêm BoT-SORT)
    ↓
Pose Quality Gate + Cleaning + Torso Normalization
    ↓
94 đặc trưng pose/motion (posefeat-v2) → Cửa sổ trượt 4s / bước 2s ([N, 40, 94])
    ↓
Customized Temporal Classifiers: LSTM / TCN / Logistic Regression / Ensemble V2
    ↓
Uncertainty Gate (Chất lượng pose + Ngưỡng xác suất)
    ↓
HIGH / MODERATE / LOW / UNCERTAIN
    ↓
Tổng hợp theo thời gian (phút) & vùng lớp 3×3 (F/M/B × L/C/R)
    ↓
Desktop Demo (Tkinter) & Streamlit Dashboard + Báo cáo ẩn danh
```

### Thành phần pretrained vs customized
- **Trích xuất pose pretrained:** `yolo11m-pose.pt` (pipeline chính trên Colab T4 `imgsz=640` / HD `1280px` & suy luận mặc định) và `yolov8n-pose.pt` (mốc tối giản trong `configs/baseline.yaml`).
- **Theo dõi đối tượng:** `ByteTrack` (mặc định).
- **Mô hình phân loại do nhóm thiết kế & huấn luyện (`src/models/`):**
  - `ParticipationLSTM` ([`src/models/lstm.py`](src/models/lstm.py))
  - `ParticipationTCN` ([`src/models/tcn.py`](src/models/tcn.py))
  - `ReviewedEnsemblePredictor` ([`src/models/reviewed_ensemble.py`](src/models/reviewed_ensemble.py)): hỗ trợ 3 chế độ đóng băng gồm `reviewed_pose_classwise_v2` (khuyên dùng), `blend_full50_reviewed_high_low`, và `blend_full50` (kết hợp `Logistic Regression` + `TCN` + cây phân tách/MLP bổ trợ).

---

## 4. Hướng dẫn cài đặt & chạy nhanh

### Kiểm tra môi trường & bộ test
```bash
pip install -r requirements.txt
python scripts/check_setup.py
python -m pytest -q
```
*(Đã cấu hình [`pytest.ini`](pytest.ini) thu thập test trong `tests/`; toàn bộ **`183` test** chạy pass trên môi trường chuẩn.)*

### Khởi chạy Demo Desktop (xem video trực tiếp + lọc theo Track ID)
- Mở nhanh trên Windows bằng [`Mo_Video_Demo.cmd`](Mo_Video_Demo.cmd), hoặc chạy dòng lệnh:
```bash
python app/video_demo_desktop.py
```

### Khởi chạy Web Dashboard (Streamlit — 6 tab)
```bash
python -m streamlit run app/streamlit_app.py
```
Gồm 6 tab: **Demo Video Tập Test**, **Chạy suy luận** (upload video hoặc `.csv`), **Diễn biến theo thời gian**, **Bản đồ vùng lớp 3×3 & Xuất báo cáo**, **Tổng quan experiment**, và **Preview ẩn danh** (làm mờ đầu / skeleton).

### Chạy suy luận CLI trên 1 video mới
```bash
python scripts/predict_video.py \
  --video data/sample/lop_hoc_mau_pexels_8198511.mp4 \
  --ensemble reviewed_pose_classwise_v2 \
  --out-dir reports/inference/demo_run
```

### Khởi chạy công cụ gán nhãn nội bộ
```bash
python -m streamlit run app/annotation_app.py --server.port 8502
```

### Kiểm tra metadata & tái lập thí nghiệm
```bash
python scripts/validate_metadata.py --session data/raw/session_001
python scripts/new_experiment.py --name lstm-baseline --seed 42 --dataset-version v1 --split-version split-v0.1
```

---

## 5. Kết quả benchmark đã ghi nhận (cập nhật 2026-11-29)

> **Lưu ý khoa học:** Phải tách bạch hoàn toàn kết quả chấm trên **nhãn người gán/duyệt (`HUMAN` / `ADJUDICATED`)** với độ khớp trên **nhãn yếu sinh bằng luật (`WEAK_RULE`)**.

| Bộ dữ liệu / Mô hình | Phạm vi nhãn & tập Test | Macro-F1 (Raw) | Accuracy (Raw) | Ghi chú |
|---|---|---:|---:|---|
| **`TCN`** trên [`Dataset v1`](data/features/dataset_v1/README.md) (`20261126-110817...`) | `273` cửa sổ Test `VALID` (nhãn người sau phân xử; Kappa trước phân xử `0.4989`) | `0.4989` | `56.04%` | Sau Uncertainty Gate (coverage `77.66%`): Macro-F1 **`0.5514`**, Acc **`61.32%`** |
| **`LSTM`** / **`TCN`** trên [`dual_label_600`](data/benchmarks/dual_label_600/BAO_CAO.md) | `268` cửa sổ Test `VALID` (chia theo thời gian + embargo `±30s`) | `0.514` / `0.516` | `57.46%` / `56.34%` | Train từ `168` mẫu tham chiếu `VALID` |
| **`blend_full50`** (`LogReg + TCN`) | `3,369` cửa sổ Test mở rộng ([`macro_f1_0491`](data/benchmarks/macro_f1_0491/dataset_manifest.json)) | `0.4914` | `53.64%` | Nền kết hợp Logistic Regression (`6,849` mẫu) + TCN (`2,326` mẫu) |
| **`blend_full50_reviewed_high_low`** | `3,369` cửa sổ Test mở rộng | `0.5177` | `56.25%` | Thêm `pair_trees` tinh chỉnh cặp `HIGH`/`LOW` |
| **`reviewed_pose_classwise_v2`** | `3,369` cửa sổ Test mở rộng | **`0.5430`** | **`60.58%`** | Thêm `TwoSourceNet` + `pose_visual_trees` pha trọng số lớp `[0.80, 0.25, 0.25]` |
| **`LSTM` trên `weak_r2_lecture`** (`20261129-194016...`) | `3,632` Test `WEAK_RULE` vs `273` Test người thật `Dataset v1` | `0.8487` *(weak)* / `0.2606` *(human)* | `87.61%` *(weak)* / `33.33%` *(human)* | **Minh chứng cảnh báo:** chỉ khớp luật yếu `weak-v0.2`, không phản ánh độ chính xác trên người thật |

---

## 6. Cấu trúc repository

```text
observable-learning-engagement/
├── AGENTS.md                        # Hướng dẫn quy tắc cho AI Agent & thành viên mới
├── Mo_Video_Demo.cmd                # Script mở nhanh Demo Desktop trên Windows
├── pytest.ini                       # Cấu hình pytest (testpaths = tests)
├── requirements.txt
├── app/
│   ├── video_demo_desktop.py        # Ứng dụng Desktop Tkinter phân tích video trực quan
│   ├── streamlit_app.py             # Dashboard Web 6 tab (demo, suy luận, biểu đồ, xuất báo cáo)
│   ├── annotation_app.py            # Công cụ gán nhãn Streamlit
│   └── desktop_studio.py            # Studio hỗ trợ gán nhãn nhanh
├── configs/
│   ├── baseline.yaml                # Cấu hình baseline chuẩn
│   └── experiments/                 # Cấu hình cho từng thử nghiệm riêng
├── data/
│   ├── raw/                         # Metadata (session_001..006, class_1..5); video gốc được .gitignore
│   ├── sample/                      # Dữ liệu mẫu & video demo công khai
│   ├── annotations/                 # Phiếu gán nhãn theo người/phiên bản
│   ├── benchmarks/                  # Manifest, split & nhãn các vòng benchmark (600, dual_label, 0.491)
│   ├── poses/                       # Pose CSV/Parquet (ignored lớn)
│   ├── features/                    # Window features & Dataset v1
│   └── splits/                      # Split đóng băng (split-v0.1)
├── docs/
│   ├── TAI_LIEU_CHI_TIET_6_GIAI_DOAN.md  # Tài liệu kỹ thuật chi tiết Giai đoạn 1 → 6
│   ├── scope.md
│   ├── IMPLEMENTATION_PLAN.md
│   ├── PROJECT_STATUS.md
│   ├── LIMITATIONS.md
│   ├── ANNOTATION_RUBRIC_PILOT.md
│   ├── annotation_guide.md
│   ├── data_collection_protocol.md
│   ├── dataset_schema.md
│   └── privacy_and_consent.md
├── models/
│   ├── checkpoints/                 # Checkpoint .pt (local/ignored)
│   └── ensembles/reviewed_v2/       # Manifest, checksum & benchmark tổ hợp reviewed_v2
├── notebooks/                       # Notebook Colab trích pose / train tham khảo
├── reports/
│   ├── benchmarks/                  # Script & kết quả tối ưu Macro-F1, audit dataset
│   └── experiments/                 # Metadata, config snapshot, metrics, predictions từng run
├── scripts/                         # CLI tiền xử lý, train, evaluate, predict_video, QA, validate_metadata
├── src/
│   ├── contracts/                   # Hợp đồng nhãn, rubric, I/O
│   ├── pose/                        # YOLO11/YOLOv8 pose extractor, ByteTrack, renderer
│   ├── preprocessing/               # Cleaner, torso norm, posefeat-v1/v2, sliding windows, weak rules
│   ├── models/                      # LSTM, TCN, factory, ReviewedEnsemblePredictor
│   ├── training/                    # Dataset loader, TemperatureScaler, ECE, metrics
│   ├── uncertainty/                 # Uncertainty gate & giải thích lý do cổng
│   └── reporting/                   # Aggregation theo thời gian/zone 3×3, bias, exporter
├── tests/                           # Bộ kiểm thử tự động (183 tests)
└── .github/workflows/ci.yml
```

---

## 7. Quy tắc dữ liệu & tái lập

1. **Quyền riêng tư:** Không commit video gốc chứa khuôn mặt người học lên repository công khai; không tạo ánh xạ `track_id ↔ danh tính/MSSV`; demo công khai sử dụng skeleton / ID ẩn danh / làm mờ vùng đầu.
2. **Chống rò rỉ dữ liệu (*No Leakage*):** Luôn chia Train/Val/Test theo phiên học (`split-v0.1`) hoặc theo trình tự thời gian kèm vùng đệm **embargo `±30s`** (`split-v0.1-chronological-embargo30s`). Tuyệt đối không chia ngẫu nhiên từng cửa sổ trượt 2s.
3. **Tài liệu tham khảo chi tiết:**
   - Giải trình toàn bộ 6 giai đoạn (kèm công thức & kiến trúc): [`docs/TAI_LIEU_CHI_TIET_6_GIAI_DOAN.md`](docs/TAI_LIEU_CHI_TIET_6_GIAI_DOAN.md)
   - Trạng thái 41 task & giới hạn khoa học: [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md), [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md)
   - Hướng dẫn làm việc cho AI Agent & thành viên: [`AGENTS.md`](AGENTS.md)

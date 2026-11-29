# Dataset 600 cửa sổ · Test v2 theo phiếu Tài

Phiên bản: reference600-test-tai-v2-20261126

| Tập | Tổng số cửa sổ | VALID | Đủ điều kiện benchmark |
|---|---:|---:|---:|
| Train | 200 | 175 | 168 |
| Val | 100 | 92 | 90 |
| Test | 300 | 280 | 275 |
| Tổng | 600 | 547 | 533 |

- `annotations/` có CSV đầy đủ và ba CSV theo split. Test dùng phiếu Tài đã được nhóm chọn. Train/Val lấy từ bộ tham chiếu đã chốt.
- `pose_all_600.npz` có `X` dạng [600, 40, 94], `y`, `window_ids`, `split` và `benchmark_include`. CSV `window_manifest_600.csv` lưu ánh xạ `feature_row` bắt đầu từ 0, chất lượng pose và lý do loại.
- `pose_benchmark.npz` dùng cho train/test. File có `X_train`, `y_train`, `X_val`, `y_val`, `X_test`, `y_test`, và `window_ids_<split>`. Các mảng split chỉ chứa cửa sổ VALID đủ điều kiện.
- `provenance/test_tai_decisions_300.csv` lưu quyết định và đối chiếu nhãn Test v1/v2. `dataset_manifest.json` ghi SHA-256, số mẫu và nguồn.
- Mã lớp: 0 = HIGH, 1 = MODERATE, 2 = LOW. Trong mảng đầy đủ, -1 dành cho cửa sổ không có nhãn hành vi. Đặc trưng posefeat-v2 lấy mẫu 10 FPS. Fit chuẩn hóa và mô hình trên Train, dùng Val để chọn checkpoint và Test để chấm sau khi chốt.
- Benchmark chia theo thời gian với vùng đệm 30 giây mỗi phía ranh giới và loại các clip ngắn chưa xác minh nguồn. Sáu session chính thuộc cùng một bản ghi gốc. Kết quả dùng để đo khả năng dự đoán ở đoạn quay về sau của cùng buổi.
- Gói này có nhãn và đặc trưng pose. Các đường dẫn video trong CSV trỏ về dự án gốc, cần video gốc nếu muốn xem và rà nhãn trong tool.

Mở an toàn với `numpy.load(path, allow_pickle=False)`.

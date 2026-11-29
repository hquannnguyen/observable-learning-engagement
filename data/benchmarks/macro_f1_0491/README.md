# Dataset dùng trong lượt Test macro-F1 0,491

Gói chứa 23.394 cửa sổ pose ở 10 FPS (40 mốc × 94 đặc trưng/cửa sổ) và nhãn CSV
đúng phiên bản. Hai nhánh Train dùng các nguồn giám sát riêng. Một cửa sổ có thể
xuất hiện ở cả hai nhánh Train với nhãn của từng nhánh.

| Vai trò | Số cửa sổ dùng |
|---|---:|
| Train Logistic Regression | 6.849 |
| Train TCN | 2.326 |
| Val | 6.706 |
| Val, tập con có bằng chứng nhãn người dùng để chọn | 90 |
| Test chấm điểm | 3.369 |

- annotations/ lưu phiếu Train, Val, bản Test đã áp dụng 250 đề xuất Sol, và
  bản Test tool lúc đóng băng đầu vào. Các dòng thiếu căn cứ không có điểm.
- splits/ ghi danh sách chính xác, nhãn, chỉ số pose và trọng số của từng nhánh.
- pose_windows.npz có X và window_ids. window_manifest.csv nối đặc trưng với cửa
  sổ. experiment_splits.npz có chỉ số và nhãn để nạp nhanh.
- provenance/ chứa nhật ký thay đổi Test, 213 ca loại vì chưa đủ căn cứ, và
  thông tin về lượt đã chấm. Mã 0 = HIGH, 1 = MODERATE, 2 = LOW.
- Video gốc không nằm trong ZIP. Muốn xem trong tool, dùng đường dẫn video của
  dự án gốc. Đánh giá chia theo thời gian trong cùng bản ghi lớp học.

Ví dụ nạp Test đã dùng để chấm:

```python
import numpy as np
with np.load("pose_windows.npz", allow_pickle=False) as pose:
    frames = pose["X"]
with np.load("experiment_splits.npz", allow_pickle=False) as splits:
    X_test = frames[splits["test_pose_index"]]
    y_test = splits["test_target"]
```

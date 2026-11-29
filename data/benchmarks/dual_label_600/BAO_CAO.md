# Gán nhãn kép và đánh giá theo thời gian từ bộ tham chiếu 600 cửa sổ

Hai mô hình AI dựa trên chuỗi pose 40 × 94 của dự án: Logistic Regression dùng thống kê theo bốn đoạn trong cửa sổ và ExtraTrees dùng phân vị pose, chuyển động và độ rõ của khớp. Mỗi mô hình được huấn luyện độc lập trên cùng 193 mẫu tham chiếu Train đủ điều kiện, gồm 168 mẫu VALID và 25 mẫu OCCLUDED. Hai mô hình không chia sẻ dự đoán hay đọc các nhãn AI đã có trong các phiếu full. Các file đối chiếu chứa dự đoán và điểm của cả hai mô hình trên từng cửa sổ.

| Tập | Cửa sổ | Đồng thuận thô | Cohen's κ | Nhãn AI giữ trong phiếu | Nhãn tham chiếu giữ lại | Chờ rà soát |
|---|---:|---:|---:|---:|---:|---:|
| Train | 9.888 | 78,8% | 0,699 | 5.002 | 200 | 4.686 |
| Val | 8.617 | 72,2% | 0,594 | 3.346 | 100 | 5.171 |
| Test | 4.889 | 61,6% | 0,427 | 1.140 | 300 | 3.449 |

Đồng thuận thô tính trên bốn kết quả: HIGH, MODERATE, LOW và OCCLUDED. Phiếu tổng hợp giữ nhãn AI khi hai mô hình chọn cùng kết quả và mỗi điểm dự đoán đạt 0,60. Điểm này chưa được hiệu chỉnh xác suất. Trong 295 mẫu tham chiếu Test còn lại sau vùng đệm, hai mô hình vượt ngưỡng ở 57 mẫu, trong đó 41 mẫu khớp tham chiếu. Các dự đoán này dùng để đối chiếu, không dùng làm nhãn chấm LSTM/TCN.

## Train và Test

Cấu hình giữ nguyên thứ tự phiên của dự án. Theo `docs/phong_data_workflow.md`, session_001–006 đều thuộc bản ghi IMG_3354.MOV. Thử nghiệm loại các cửa sổ chạm dải ±30 giây quanh hai ranh giới, và loại class_1–5 khỏi huấn luyện/chấm điểm do chưa xác minh nguồn bản ghi. Dự đoán AI vẫn bao phủ các cửa sổ này. Ghép pose và nhãn bằng khóa cửa sổ, phiên, camera, track và hai mốc thời gian. Không tìm thấy tensor pose trùng hệt giữa các tập sau lọc. Các phiếu kết quả giữ đủ số cửa sổ.

LSTM/TCN baseline học trên 168 nhãn tham chiếu VALID. Bản mở rộng học thêm 2.158 cửa sổ AI đồng thuận, bỏ giao thời gian với mẫu tham chiếu trên cùng track và giảm trùng lặp giữa các cửa sổ AI. Mỗi mẫu AI có trọng số 0,07785, giới hạn tổng trọng số AI bằng trọng số tham chiếu. Chuẩn hóa fit riêng trên Train. Kiến trúc nhỏ, dropout 0,35, AdamW và dừng sớm theo macro-F1 trên 90 mẫu Val VALID. Test gồm 268 mẫu VALID sau lọc, với 58 HIGH, 165 MODERATE và 45 LOW. Chọn checkpoint theo Val rồi mới chấm Test. Kết quả là một lần chạy seed 42. Các đoạn thời gian vẫn có thể chứa cùng người học và góc quay, và bộ tham chiếu đã xuất hiện trong các thí nghiệm trước của dự án.

| Mô hình | Dữ liệu học | Macro-F1 Val | Macro-F1 Test | Accuracy Test |
|---|---|---:|---:|---:|
| LSTM | Tham chiếu | 0,692 | 0,514 | 57,46% |
| LSTM | Tham chiếu và AI | 0,671 | 0,486 | 53,36% |
| TCN | Tham chiếu | 0,627 | 0,516 | 56,34% |
| TCN | Tham chiếu và AI | 0,714 | 0,471 | 54,48% |

TCN mở rộng được chọn theo Val. Lợi ích của nhãn AI trên Val không chuyển sang Test: cả hai kiến trúc đều giảm macro-F1 so với baseline tương ứng. Đây là đánh giá trên đoạn thời gian khác trong cùng bản ghi. Hai video ngoài hiện có phiếu tham chiếu trống, nên chưa có điểm đánh giá trên một buổi học độc lập.

## Tệp kết quả

- `compare_{train,val,test}.csv`: hai dự đoán độc lập và kết quả đối chiếu cho toàn bộ 23.394 cửa sổ.
- `consensus_{train,val,test}.csv`: phiếu tổng hợp, giữ nhãn bộ 600, nhãn AI có nguồn WEAK_RULE cho trạng thái VALID và trạng thái rà soát cho các trường hợp còn lại.
- `benchmark_manifest.csv`, `training_rows.csv`: điều kiện đưa vào thử nghiệm, mốc thời gian gốc, nguồn và trọng số từng mẫu.
- `selection_before_test.json`, `test_metrics.json`, `labeler_agreement.json`: tiêu chí, lịch sử huấn luyện, kết quả và ma trận nhầm lẫn.
- `test_reference_predictions.csv`: dự đoán của cả bốn phiên bản trên 268 mẫu chấm điểm.
- `full_test_predictions.csv`: dự đoán của checkpoint đã chọn trên 4.889 cửa sổ Test.
- `*.pt`, `*.joblib`: checkpoint LSTM/TCN và hai mô hình gán nhãn.
- `run_experiment.py`, `verify_and_predict_full_test.py`: chạy lại và kiểm tra các đầu ra trong môi trường dự án.

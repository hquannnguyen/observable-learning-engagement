# Hiệu chỉnh mô hình để tăng macro-F1

Giữ đúng 3.369 cửa sổ chấm và nhãn Test của lượt trước. Các điểm Test chỉ được tính sau khi chọn theo Val.
Mô hình học từ Train full hoặc Train tham chiếu riêng. Trọng số mới cân bằng ảnh hưởng lớp và giảm ảnh hưởng track có quá nhiều cửa sổ.
Điểm chọn là trung bình macro-F1 Val full và macro-F1 trên 90 mẫu Val có nguồn nhãn người.

| Mô hình | Macro-F1 Val full | Macro-F1 Val 90 mẫu | Macro-F1 Test | Accuracy Test |
|---|---:|---:|---:|---:|
| blend_full50 | 0.4947 | 0.6821 | 0.4914 | 53.64% |
| old_linear_aggregate_offset | 0.5245 | 0.4550 | 0.3395 | 40.22% |
| ref_led_tcn | 0.4212 | 0.7256 | 0.4839 | 57.61% |
| old_tcn_baseline | 0.4853 | 0.3992 | 0.3469 | 42.33% |

Mô hình chốt theo Val: blend_full50.
Phiếu Test kết hợp các nguồn nhãn và chủ yếu có nguồn AI/pose. Báo riêng nhóm có bằng chứng đã rà hoặc nhập từ người trong test_metrics.json.
Các phiên được chia theo thời gian trong cùng bản ghi. Kết quả một lần chạy chưa chứng minh tổng quát sang buổi khác.

# Huấn luyện và đánh giá MLP trọng số theo họ

Phần này phát triển nhánh MLP sau phép sàng lọc 10 mô hình trên IDS2018.
Ứng viên được huấn luyện bằng CICIDS2017 P1 Train và một phần IDS2018;
sau đó được đánh giá trên phần IDS2018 còn lại.

## Thứ tự đọc

1. [Huấn luyện và validation](./01_train_family_weighted.ipynb): cấu hình,
   dữ liệu, trọng số mẫu, đường loss và kết quả validation đã lưu.
2. [Đánh giá trên IDS2018 còn lại](./02_evaluate_family_weighted.ipynb):
   cách loại nhóm đã học, các chỉ số gộp và phân tích theo họ.

Các bảng và biểu đồ trong notebook được tạo từ model và kết quả đã lưu;
không cần chạy lại huấn luyện để xem.

## Thiết lập

- Dữ liệu fit: **1.800.661** dòng P1 Train và **1.452.304** dòng IDS2018-A
  adaptation, tổng **3.252.965** dòng. Tập adaptation và validation được
  chia theo nhóm đặc trưng, không tách theo ngày thu thập.
- Ứng viên dùng 78 đặc trưng, `StandardScaler` và MLP 128 nút ẩn; trọng số
  thô Normal 1×, Attack 4×. Sáu họ mục tiêu trong phần adaptation có trọng
  số Attack 8× trước chuẩn hóa. Trọng số chỉ áp dụng khi fit MLP, không áp
  dụng cho scaler.
- Mô hình được fit mới theo cấu hình MLP; P1 MLP đã có được giữ làm mốc,
  không bị ghi đè. Training dừng sau **200 vòng**, với cảnh báo chưa hội tụ.

## Kết quả

| Tập đánh giá | Số dòng | Macro-F1 | Precision Attack | Recall Attack | FPR |
|---|---:|---:|---:|---:|---:|
| A validation theo nhóm đặc trưng | 1.441.363 | 97,33% | 93,83% | 97,33% | 1,24% |
| IDS2018 còn lại sau lọc nhóm train, gộp A+B | 13.888.775 | 96,91% | 94,63% | 95,25% | 1,18% |

Điểm gộp được tính từ tổng ma trận nhầm lẫn, không phải trung bình hai
Macro-F1. Trên tập gộp, Recall Infilteration chỉ **10,50%**; điểm tổng cao
không đồng nghĩa các họ đều được nhận diện tốt. Hai tập trong bảng khác
nhau và không dùng để so sánh trực tiếp với tập sàng lọc 10 mô hình.

## Giới hạn

- IDS2018 và các kết quả đã được xem; đánh giá là thăm dò, không phải kiểm
  thử mù độc lập. A validation và adaptation có chung ngày thu thập.
- Phép đánh giá gộp loại các nhóm đặc trưng trùng dữ liệu train bằng hash
  64 bit sau chuyển `float32`; hash có thể va chạm. Phần B đã được lọc
  trùng A từ bước chuẩn bị dữ liệu trước đó.
- Trước phép đánh giá gộp, model đã có kết quả B lịch sử. Sau lọc thêm
  nhóm train, tập B còn lại nhỏ hơn, nên hai kết quả B không cùng mẫu.
- Hàm huấn luyện được tổ chức lại từ mã tìm thấy cùng cấu hình trong metadata;
  metadata không lưu checksum của mã huấn luyện ban đầu. Vì vậy không khẳng
  định có thể xác minh chính xác phiên bản mã đã tạo model lịch sử.

## Mã và kết quả

- [Mã huấn luyện](./support/train_family_weighted.py) tái sử dụng các hàm
  chuẩn bị dữ liệu và trọng số từ mã lịch sử; lệnh chạy tạo model mới, không
  ghi đè model đã lưu.
- [Mã đánh giá](./support/evaluate_family_remaining.py) và
  [hàm hỗ trợ](./support/family_common.py) tổ chức lại phép đánh giá trên
  dữ liệu còn lại. [Kiểm thử](./tests/test_family_weighted.py) dùng dữ liệu
  nhỏ để kiểm tra trọng số, lọc nhóm và gộp ma trận nhầm lẫn.
- [Model và metadata huấn luyện](../../Dataset/Processed/P1_Random_Group_Aware/20261114_024012_45f47887/validation_runs/20261114_030352_2ac39af2/candidates/mlp_family_weighted_20261224_101215_6c25946b/)
  gồm model, tham số và kết quả validation lịch sử.
- [Protocol và kết quả đánh giá](../../Dataset/Processed/Family_Remaining_Evaluation/20261230_0942/)
  ghi checksum, quy tắc và số liệu chi tiết.

CSV thô, các tập train/validation nén và hash lớn không nằm trong kho. Để
chạy lại cần những đầu vào này tại các đường dẫn run lịch sử và các thư viện
phù hợp, gồm scikit-learn 1.7.2. Kết quả model tạo mới có thể khác file lịch
sử; không dùng model mới để thay thế kết quả đã lưu.

Khi đã có đầu vào, có thể chạy từ thư mục gốc với thư mục output chưa tồn tại:

```powershell
python Research_Process\Family_Weighted_MLP\support\train_family_weighted.py --output Dataset\Processed\Family_Remaining_Evaluation\model_moi
python Research_Process\Family_Weighted_MLP\support\evaluate_family_remaining.py --output Dataset\Processed\Family_Remaining_Evaluation\danh_gia_moi
```

Lệnh đánh giá trên luôn dùng **model lịch sử** trong kho, không tự đánh giá
model tạo bởi lệnh huấn luyện. Việc huấn luyện và đánh giá lại tốn thời gian
và tài nguyên đáng kể.

# Sàng lọc 10 mô hình trên IDS2018

Phần này so sánh 10 mô hình P1/P2 đã huấn luyện trên CICIDS2017 bằng cùng
một tập CSE-CIC-IDS2018. Không mô hình nào được huấn luyện lại trong phép
sàng lọc; mục tiêu là chọn điểm xuất phát cho nghiên cứu tiếp theo.

## Thứ tự đọc

1. [Chuẩn bị dữ liệu IDS2018](./01_prepare_ids2018.ipynb): kiểm tra 10 CSV,
   làm sạch, ánh xạ 77 đặc trưng sang schema 78 đặc trưng và ghi kết quả theo
   từng phần A/B.
2. [Sàng lọc 10 mô hình](./02_screen_10_models.ipynb): xem quy tắc loại
   trùng với tập huấn luyện, mã đánh giá, bảng xếp hạng và Recall theo họ.

Các bảng, biểu đồ và kết quả kiểm tra đã được lưu trong notebook để đọc trực
tiếp. Notebook thứ hai đọc kết quả sàng lọc đã lưu; nó không dự đoán lại dữ
liệu IDS2018.

## Dữ liệu và phương pháp

- Dữ liệu IDS2018 sau làm sạch gồm **15.843.102 dòng** trong hai phần A/B.
  Trước đó, các dòng B có dấu vân tay đặc trưng trùng A đã được loại.
- Khi sàng lọc, loại tiếp **112.383 dòng** có dấu vân tay của 78 đặc trưng
  sau chuyển `float32` trùng tập huấn luyện P1 hoặc P2. Mỗi mô hình được
  đánh giá trên cùng **15.730.719 dòng**: 13.004.639 Normal và 2.726.080
  Attack. So khớp bằng hash 64 bit có khả năng va chạm.
- Cả 10 mô hình dùng ngưỡng xác suất Attack **0,5**. Xếp hạng theo
  Macro-F1; khi bằng điểm, lần lượt xét Recall Attack, FPR và tên mô hình.
- `Fwd Header Length.1` được tạo bằng cách sao chép `Fwd Header Len`.
  Đây là giả định về tương thích đặc trưng, chưa chứng minh đầy đủ tương
  đương ngữ nghĩa giữa hai bộ dữ liệu.

## Kết quả

| Hạng | Mô hình | Macro-F1 | Precision Attack | Recall Attack | FPR |
|---:|---|---:|---:|---:|---:|
| 1 | P1 MLP | **63,40%** | 69,85% | 23,61% | 2,1364% |
| 2 | P2 XGBoost | 57,71% | 98,08% | 13,51% | 0,0554% |
| 3 | P1 XGBoost | 56,12% | 98,25% | 11,59% | 0,0434% |
| 4 | P2 MLP | 56,08% | 94,89% | 11,62% | 0,1310% |
| 5 | P2 Decision Tree | 54,30% | 87,94% | 9,65% | 0,2774% |
| 6 | P1 Random Forest | 52,60% | 97,33% | 7,58% | 0,0436% |
| 7 | P1 Decision Tree | 51,39% | 85,80% | 6,35% | 0,2203% |
| 8 | P1 Logistic Regression | 48,80% | 19,35% | 6,10% | 5,3271% |
| 9 | P2 Random Forest | 46,61% | 88,43% | 1,33% | 0,0363% |
| 10 | P2 Logistic Regression | 45,59% | 7,49% | 1,48% | 3,8226% |

P1 MLP đứng đầu theo Macro-F1 và Recall Attack, nhưng có FPR cao hơn một
số ứng viên; Recall Infilteration khoảng **15,83%** và một số họ có Recall
bằng 0. Kết quả hỗ trợ chọn P1 MLP làm điểm xuất phát, không khẳng định mô
hình tốt nhất theo mọi chỉ số.

## Giới hạn và tệp liên quan

- IDS2018 và các kết quả đã được xem; đây là phép đánh giá thăm dò, không
  phải kiểm thử mù hoặc bằng chứng về khả năng tổng quát hóa trên dữ liệu
  hoàn toàn mới.
- [Manifest tiền xử lý](../../Dataset/Processed/IDS2018_AB/20261126_073117_30a4ea3d/manifest.json)
  mô tả schema, nhãn và số dòng. Các trường chọn model trên A và chính sách B
  trong manifest phản ánh kế hoạch ban đầu; phép sàng lọc hiện tại dùng cả A
  và B, không coi B là holdout.
- [Protocol](../../Dataset/Processed/Initial_Models_IDS2018_Screening/20261231_005451/protocol.json),
  [thứ hạng](../../Dataset/Processed/Initial_Models_IDS2018_Screening/20261231_005451/ranking.json)
  và [kết quả chi tiết](../../Dataset/Processed/Initial_Models_IDS2018_Screening/20261231_005451/results.json)
  lưu cấu hình, kiểm tra đầu vào, ma trận nhầm lẫn và Recall theo họ.
- [Mã sàng lọc](./support/evaluate_initial_models_on_ids2018.py) và
  [hàm hỗ trợ](./support/screening_helpers.py) được tổ chức theo cấu trúc
  thư mục hiện tại; các hàm tính toán giữ nguyên quy tắc của phép đánh giá
  đã lưu. [Kiểm thử](./tests/test_screening.py) kiểm tra lọc trùng và cách
  chọn xác suất lớp Attack trên dữ liệu nhỏ.

CSV gốc, CSV nén sau xử lý và tệp hash lớn không nằm trong kho. Để chạy lại
phép sàng lọc cần các tệp này, bao gồm P1/P2 Train, dữ liệu Train/Validation
nội bộ P1 và các đầu vào IDS2018 tại các thư mục run được mã chỉ định. Run
tiền xử lý mới có ID riêng, nên không tự thay thế các đầu vào lịch sử đó.

Khi các đầu vào đã sẵn sàng, chạy từ thư mục gốc của dự án và chọn thư mục
kết quả chưa tồn tại:

```powershell
python Research_Process\IDS2018_10_Model_Screen\support\evaluate_initial_models_on_ids2018.py --output Dataset\Processed\Initial_Models_IDS2018_Screening\run_moi
```

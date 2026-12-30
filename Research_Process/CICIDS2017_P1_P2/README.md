# CICIDS2017: từ dữ liệu thô đến 10 mô hình ứng viên

Phần này trình bày quá trình xây dựng mô hình phát hiện xâm nhập mạng từ bộ
dữ liệu CICIDS2017. Mỗi bản ghi là một luồng mạng có 78 đặc trưng số; mô hình
phân loại luồng thành **bình thường** (`Normal`) hoặc **tấn công** (`Attack`).

Sau khi làm sạch tám tệp CSV, dữ liệu được chia theo hai phương án. Năm thuật
toán — Logistic Regression, Decision Tree, Random Forest, XGBoost và MLP — được
huấn luyện theo từng phương án, tạo thành **10 ứng viên** được đánh giá và so
sánh trên CICIDS2017.

## Thứ tự đọc

| Bước | Notebook | Nội dung và kết quả |
|---|---|---|
| 1 | [Tiền xử lý CICIDS2017](./01_preprocess_cicids2017.ipynb) | Kiểm tra nhãn, giá trị không hữu hạn, bản ghi trùng và giá trị âm; tạo dữ liệu dùng chung. Xem [báo cáo tiền xử lý](../../Dataset/Processed/audit/20261029_055919_951eee0a/) và [báo cáo kiểm tra loại trùng](../../Dataset/Processed/audit/20261231_021450_90c26b99/). |
| 2 | [Chia và huấn luyện P1](./02_p1_split_and_train.ipynb) | Chia theo nhóm đặc trưng, tạo tập xác thực và đánh giá năm mô hình. Xem [kết quả chia tập P1](../../Dataset/Processed/P1_Random_Group_Aware/20261114_024012_45f47887/) và [kết quả huấn luyện, xác thực, kiểm thử P1](../../Dataset/Processed/P1_Random_Group_Aware/20261114_024012_45f47887/validation_runs/20261114_030352_2ac39af2/). |
| 3 | [Chia và huấn luyện P2](./03_p2_split_and_train.ipynb) | Chia theo ngày, lọc trùng giữa hai phần dữ liệu và đánh giá năm mô hình. Xem [kết quả chia tập P2](../../Dataset/Processed/P2_Day_Disjoint/20261115_031802_3c13ca17/) và [kết quả huấn luyện, xác thực, kiểm thử P2](../../Dataset/Processed/P2_Day_Disjoint/20261115_031802_3c13ca17/validation_runs/20261115_102529_6dbf209b/). |
| 4 | [So sánh 10 ứng viên](./04_compare_10_candidates.ipynb) | Đối chiếu cấu hình, chỉ số, ma trận nhầm lẫn và biểu đồ từ các kết quả đã lưu. |

Mỗi notebook gồm các ô thuyết minh, mã và kết quả tương ứng. Các bảng và biểu
đồ có thể được xem trực tiếp mà không cần chạy lại.

## Dữ liệu và phương án đánh giá

Sau tiền xử lý, bộ dữ liệu có **2.572.640 dòng và 82 cột**: 78 đặc trưng số
và bốn cột lưu tệp nguồn, ngày thu thập, nhãn gốc và nhãn nhị phân. Thông tin
nguồn và nhãn không được đưa vào mô hình như đặc trưng.

| Phương án | Cách chia | Huấn luyện | Kiểm thử |
|---|---|---:|---:|
| **P1** | Chia theo nhóm véc-tơ đặc trưng; các dòng cùng nhóm không nằm ở cả hai tập. | 1.800.661 | 771.979 |
| **P2** | Huấn luyện từ thứ Hai đến thứ Tư, kiểm thử từ thứ Năm đến thứ Sáu; loại khỏi phần huấn luyện các dòng có nhóm đặc trưng trùng phần kiểm thử. | 1.506.387 | 1.037.872 |

Mỗi phương án tiếp tục chia tập huấn luyện thành tập huấn luyện nội bộ và tập
xác thực để chọn cấu hình. Cấu hình đã chọn được huấn luyện lại trên toàn bộ
tập huấn luyện trước khi đánh giá trên tập kiểm thử.

## Tóm tắt kết quả kiểm thử

Các giá trị dưới đây được trích từ kết quả đã lưu; đơn vị là phần trăm.
**Recall tấn công** là tỷ lệ dòng tấn công được phát hiện; **Macro-F1** lấy
trung bình F1 của hai lớp; **FPR** là tỷ lệ dòng bình thường bị cảnh báo nhầm.

| Mô hình | P1 Recall | P1 Macro-F1 | P1 FPR | P2 Recall | P2 Macro-F1 | P2 FPR |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 58,21 | 82,56 | 1,6432 | 36,56 | 71,73 | 1,1073 |
| Decision Tree | 99,77 | 99,78 | 0,1024 | 37,96 | 73,57 | 0,0388 |
| Random Forest | 99,26 | 99,70 | 0,0539 | 36,43 | 72,69 | 0,0168 |
| XGBoost | 99,83 | 99,86 | 0,0618 | 36,41 | 72,67 | 0,0211 |
| MLP | 98,79 | 99,45 | 0,1234 | 19,58 | 61,29 | 0,1845 |

XGBoost đạt Macro-F1 cao nhất trong các ứng viên P1; Decision Tree đạt cao
nhất trong các ứng viên P2. Kết quả P2 cho thấy tỷ lệ cảnh báo nhầm thấp
nhưng vẫn bỏ sót nhiều dòng tấn công. Các bảng đầy đủ và số lượng trong ma
trận nhầm lẫn được trình bày ở notebook so sánh.

## Giới hạn và nguồn kết quả

- Tập kiểm thử P1/P2 đã được xem. P2 còn dùng đặc trưng của tập kiểm thử để
  lọc trùng khỏi tập huấn luyện; đây không phải đánh giá trên một tập hoàn
  toàn chưa từng xem.
- Ngày thu thập và thành phần họ tấn công cùng thay đổi giữa các tập P2.
  Chênh lệch P1/P2 không cho phép tách riêng tác động của ngày hay cách chia.
- Các kết quả hiển thị được lưu từ nhiều lần thực hiện, không phải bằng chứng
  của một lần chạy liên tục từ đầu đến cuối.
- Các báo cáo trùng lặp của hai lần tiền xử lý đã được đối chiếu và khớp
  nhau; kết quả không khẳng định mọi lưu lượng có hành vi tương tự đã được
  tách biệt.

## Tệp mã và kết quả

- [support](./support/) chứa bản sao 13 mô-đun chia tập, xác thực và huấn
  luyện. Khi thực thi, notebook sử dụng các mô-đun tương ứng trong
  [Notebooks](../../Notebooks/); thư mục bản sao phục vụ đọc mã.
- Trong mỗi thư mục kết quả P1/P2, `*_validation_selection.json` ghi kết quả
  chọn cấu hình, `*_selected_training.json` ghi thông tin huấn luyện,
  `*_test_metrics.json` ghi chỉ số kiểm thử và `*.joblib` là mô hình đã lưu.
  MLP P1 tham chiếu thêm `mlp_validation_convergence_200.json`.
- CSV thô, dữ liệu đã xử lý và các tập dữ liệu nén không nằm trong kho mã.
  Cần lấy CSV CICIDS2017 từ nguồn riêng nếu muốn chạy lại quy trình.

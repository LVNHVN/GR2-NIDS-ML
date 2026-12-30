# NIDS-ML

Dự án nghiên cứu phát hiện xâm nhập mạng bằng học máy trên các bộ dữ liệu
**CICIDS2017 và CSE-CIC-IDS2018**. Mỗi bản ghi mô tả một luồng mạng; mô hình
phân loại luồng thành **bình thường** (`Normal`) hoặc **tấn công** (`Attack`).

Tài liệu và mã nguồn trình bày quá trình từ tám tệp CSV CICIDS2017 đến
**10 mô hình ứng viên**: năm thuật toán được huấn luyện theo hai phương án
chia dữ liệu P1 và P2, sau đó được so sánh trên dữ liệu IDS2018. Nhánh MLP
được tiếp tục nghiên cứu với trọng số theo họ tấn công.

## Quy trình

1. **Tiền xử lý:** kiểm tra nhãn, giá trị không hữu hạn và bản ghi trùng;
   ghi nhận các giá trị âm và tạo bộ dữ liệu dùng chung.
2. **Chia dữ liệu:** P1 chia theo nhóm đặc trưng; P2 chia theo ngày và lọc
   khỏi phần huấn luyện các nhóm đặc trưng trùng phần kiểm thử.
3. **Huấn luyện:** chọn cấu hình trên tập xác thực, huấn luyện lại trên toàn
   bộ tập huấn luyện và đánh giá trên tập kiểm thử.
4. **So sánh:** tổng hợp cấu hình, chỉ số và ma trận nhầm lẫn của các ứng viên.
5. **Sàng lọc trên IDS2018:** chuẩn bị dữ liệu, loại nhóm đặc trưng trùng
   tập huấn luyện và đánh giá cả 10 mô hình trên cùng các dòng hợp lệ.
6. **MLP trọng số theo họ:** huấn luyện ứng viên bằng P1 Train và một phần
   IDS2018, rồi đánh giá trên phần IDS2018 còn lại.

CICIDS2017 sau xử lý có **2.572.640 dòng, 82 cột**: 78 đặc trưng số và bốn
cột thông tin nguồn, ngày thu thập và nhãn.

## Kết quả kiểm thử

| Mô hình | P1 Recall tấn công | P1 Macro-F1 | P2 Recall tấn công | P2 Macro-F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 58,21% | 82,56% | 36,56% | 71,73% |
| Decision Tree | 99,77% | 99,78% | 37,96% | 73,57% |
| Random Forest | 99,26% | 99,70% | 36,43% | 72,69% |
| XGBoost | 99,83% | 99,86% | 36,41% | 72,67% |
| MLP | 98,79% | 99,45% | 19,58% | 61,29% |

Recall tấn công đo tỷ lệ dòng tấn công được phát hiện; Macro-F1 là trung bình
F1 của hai lớp. XGBoost đạt Macro-F1 cao nhất trong các ứng viên P1;
Decision Tree đạt cao nhất trong các ứng viên P2.

Trên 15.730.719 dòng IDS2018 được dùng chung để sàng lọc, P1 MLP đạt
Macro-F1 **63,40%**, Recall tấn công **23,61%** và FPR **2,14%**. Đây là
phép đánh giá thăm dò trên dữ liệu đã được xem, không phải kiểm thử mù.

Ứng viên MLP trọng số theo họ đạt Macro-F1 **96,91%** trên phần IDS2018 còn
lại sau lọc nhóm train; Recall riêng Infilteration là **10,50%**. Đây là tập
khác với tập sàng lọc và không phải đánh giá mù trên ngày hoàn toàn mới.

## Tài liệu và kết quả

[**Đọc quy trình CICIDS2017 P1/P2**](./Research_Process/CICIDS2017_P1_P2/README.md)
để xem các notebook theo thứ tự, giải thích từng bước, bảng kết quả, báo cáo
kiểm tra và mô hình đã lưu. Notebook có kết quả hiển thị trực tiếp để theo dõi
mà không cần chạy lại.

Các tập kiểm thử P1/P2 đã được xem; đặc trưng kiểm thử P2 còn được sử dụng
để lọc trùng khỏi tập huấn luyện. Ngày thu thập và thành phần họ tấn công
cùng thay đổi giữa các tập P2, vì vậy không thể quy toàn bộ chênh lệch giữa
P1 và P2 cho riêng yếu tố ngày.

Các tệp CSV thô, dữ liệu đã xử lý và tập dữ liệu nén không nằm trong kho mã;
những kết quả nhỏ, thông tin cấu hình và mô hình được liên kết trong tài liệu
quy trình.

[**Đọc quy trình sàng lọc trên IDS2018**](./Research_Process/IDS2018_10_Model_Screen/README.md)
để xem cách chuẩn bị dữ liệu, so sánh 10 mô hình và phân tích theo họ tấn công.

[**Đọc huấn luyện và đánh giá MLP trọng số theo họ**](./Research_Process/Family_Weighted_MLP/README.md)
để xem cấu hình, kết quả validation và các giới hạn của phép đánh giá.

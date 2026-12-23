# ChurnGuard · Dự đoán khách hàng rời bỏ

Ứng dụng Streamlit tiếng Việt cho dữ liệu dạng bảng có một bản ghi tại một mốc thời gian cho mỗi khách hàng. Xếp hạng đối tượng cần liên hệ, thử ngưỡng trên validation và xem giải thích SHAP. [Figma](https://www.figma.com/design/VKDNzVxsnYRgAY710C65h3?node-id=2-2) · [Prototype](https://www.figma.com/proto/VKDNzVxsnYRgAY710C65h3/ChurnGuard?node-id=2-2&starting-point-node-id=2%3A2)

## Chạy bản mẫu

Trên Windows cài Python 3.12 x64 với Python Launcher, giải nén và nhấp đúp **run.bat**. Lần đầu cần Internet để lấy các thư viện và khoảng 1 MB dữ liệu mẫu. Khi dịch vụ sẵn sàng, mở http://localhost:8501. Dừng bằng Ctrl+C.

Với terminal Linux hoặc macOS, chạy từ thư mục chứa app.py. Trên macOS, cài libomp nếu XGBoost yêu cầu.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python core.py
python -m pytest -q
python -m streamlit run app.py
```

Có thể dùng Docker với `docker build -t churnguard .` và `docker run --rm -p 127.0.0.1:8501:8501 churnguard`. Khi triển khai trên Streamlit Community Cloud, chọn nhánh main, app.py và Python 3.12. Lần khởi động chưa có demo.joblib, ứng dụng tự huấn luyện mẫu và giữ trong bộ nhớ. Không đặt ứng dụng chứa dữ liệu nhạy cảm lên máy chủ công khai.

## Thử trong 3 phút

1. **Tổng quan** — Lọc nhóm khách hàng, kéo thanh số khách hoặc chọn mục tiêu phát hiện để tính ngược số khách cần liên hệ. Quan sát phân bố điểm rủi ro và chọn mức 50, 100 hoặc 200. Quan sát số ca tìm được trong lịch sử và đường tích lũy so với ngẫu nhiên. Di chuột trên vòng 3D để xoay, bấm để dừng. Chọn một dòng để xem SHAP. Hình 3D chỉ trang trí.
2. **Dữ liệu** — Tải CSV UTF-8 hoặc chọn sheet trong XLSX. Chọn nhãn, mã và giá trị rời bỏ. Trong bản IBM, chọn Churn, customerID và Yes. Xác nhận dữ liệu trước khi chuyển trang.
3. **Chọn biến** — Kiểm tra biến bị chặn và tương quan. Loại thông tin phát sinh sau mốc dự báo, kể cả biến có tên vô hại. Lưu lựa chọn.
4. **Huấn luyện** — Chọn thuật toán và F1, F2 hoặc F0.5. Chỉ xác nhận khi đã rà soát biến. Có thể tải pipeline, báo cáo và xem lịch sử của phiên hiện tại.
5. **Đánh giá** — Thanh ngưỡng thay đổi ma trận nhầm lẫn trên validation. Test giữ ngưỡng đã khóa. Tránh chọn mô hình theo kết quả test sau nhiều lần thử.
6. **Dự đoán** — Tải tệp ví dụ hoặc nhập tệp mới đủ mã và các biến đã chọn. Chọn ngày chốt, K và xuất CSV. Cờ alert theo ngưỡng độc lập với thứ hạng Top K. Kiểm tra ô thiếu và khoảng cách phân phối TV. Chọn mã để xem SHAP.
7. **Khách hàng** — Mô phỏng đổi một biến của khách trong validation. Hiệu số điểm là phản ứng của mô hình, chưa đo hiệu quả thực của một chiến dịch.

## Dữ liệu và đánh giá

Nguồn [IBM Telco](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv), cùng chủ đề với [Kaggle Telco](https://www.kaggle.com/datasets/blastchar/telco-customer-churn). Chương trình tự tải từ IBM, kiểm tra SHA-256 trong core.py. Dữ liệu, tệp người dùng và mô hình chứa dữ liệu thô không đưa lên GitHub. Xóa data/telco.csv để tải lại. Không mở tệp joblib không rõ nguồn.

7.043 khách, 1.869 nhãn Yes. Phân tầng seed 42, train 4.507, validation 1.127, test 1.409. Điền thiếu, chuẩn hóa và one-hot nằm trong pipeline của từng fold. Đánh giá hai cấu hình mỗi thuật toán với 3-fold CV trên train. Chọn siêu tham số bằng Average Precision (AP) trung bình, chọn họ mô hình bằng AP validation, chọn ngưỡng theo F-beta validation, đánh giá trên test. Chi tiết tại reports/metrics.json.

| Mô hình | AP validation |
|---|---:|
| Gradient Boosting | 67,04% |
| XGBoost | 66,89% |
| Logistic Regression | 66,43% |
| Random Forest | 66,24% |

Ngưỡng F1 0,3533 trên validation cho Gradient Boosting. Test có 268 dương đúng, 208 dương sai, 106 âm sai và 827 âm đúng. ROC-AUC 0,843, AP 0,659, Recall 71,66%, F1 63,06%. Với nguồn lực 100 cuộc gọi, nhóm 100 điểm cao nhất chứa 81/374 ca rời bỏ thực tế trên test. Đây là 21,66% tổng số ca, không có nghĩa là giữ chân được 81 khách. Chênh lệch AP giữa hai mô hình dẫn đầu nhỏ. Cần kiểm định thêm trước khi triển khai.

## Phạm vi

- Dùng nhãn nhị phân có sẵn với ít nhất 15 dòng mỗi lớp. Loại dòng trùng hoàn toàn, chặn mã lặp còn lại. Không tự suy nhãn từ lịch sử giao dịch, không hỗ trợ chuỗi nhiều mốc mỗi khách. Với dữ liệu theo thời gian, cần thay cách chia ngẫu nhiên bằng tách theo mốc dự báo.
- Bộ lọc tên cột là gợi ý. Trước khi huấn luyện, xác minh thời điểm ghi nhận, quyền sử dụng và khả năng thiên lệch. Loại thủ công mã khác, thông tin riêng tư hoặc biến đại diện. Chọn biến thủ công, chưa có tìm kiếm tổ hợp tự động.
- Giới hạn 25 MB, 50.000 dòng và 150 cột. Nên dùng mã văn bản có tiền tố để giữ số 0 đầu. Dữ liệu phải thống nhất đơn vị, định nghĩa và kiểu cột. Điểm chưa hiệu chuẩn. TV so sánh tỷ lệ theo nhóm, chia biến số theo phân vị train. Lịch sử phiên mất khi tải lại trang.
- Figma mô phỏng phần tổng quan. Streamlit triển khai bảy màn hình chính và một màn hình thương mại điện tử. Đồ họa dùng Canvas với phép chiếu phối cảnh, chạy cục bộ và hỗ trợ giảm chuyển động.

## Đưa mã lên GitHub

Trên Windows có Git và GitHub CLI, mở PowerShell trong thư mục vừa giải nén, chạy `./publish.ps1`. Tập lệnh tạo kho **riêng tư** tên ChurnGuard trên tài khoản GitHub CLI đã chọn, chỉ đưa các tệp mã nguồn, cấu hình, báo cáo tổng hợp và tài liệu vào lần khởi tạo. Dừng nếu đã có remote. Kiểm tra tài khoản bằng `gh auth status` trước khi chạy. Không tự động ghi đè kho đã tồn tại. GitHub Actions chạy huấn luyện và kiểm thử khi push hoặc pull request.

## 08 · Thương mại điện tử — đối chiếu báo cáo IRM

Chọn **Thương mại điện tử → Nạp dữ liệu Kaggle và kích hoạt mô hình**. Khi đó các trang tổng quan, kiểm định, mô phỏng và chấm điểm dùng mô hình thương mại điện tử. Để tái lập riêng, chạy `python ecommerce.py` rồi `python -m pytest -q`. Nếu tải tự động không thành công, tải [E-Commerce Customer Churn](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction) và đặt tệp E Commerce Dataset.xlsx chưa chỉnh sửa tại data/ecommerce.xlsx. Đọc sheet E Comm. Tệp phải khớp mã SHA-256 của bản đã thử nghiệm.

Báo cáo IRM nhóm 4, trang PDF 26, 50–51, 55, 69 và 79 gợi ý kết hợp phân loại với chăm sóc theo nhóm. Đối chiếu tệp gốc cho thấy:

- 5.630 mã, 948 ca rời bỏ và 556 dòng giống nhau khi bỏ mã. Giữ nguyên số khách. Sau khi chuẩn hóa từ đồng nghĩa, loại mã, nhãn, Gender và MaritalStatus, còn 4.825 hồ sơ khác nhau theo 15 biến. Dùng StratifiedGroupKFold cho cả chia tập ngoài và CV bên trong. Các hồ sơ gần giống vẫn có thể ảnh hưởng điểm số. Chưa có mốc thời gian xác minh Complain và các biến tháng trước nhãn nên chỉ dùng để nghiên cứu hồi cứu.
- 3.603 train, 901 validation, 1.126 test. Random Forest ở ngưỡng 0,34668 đạt AP 79,99%, AUC 0,9344, F1 73,35%, Recall 73,16%. 139 TP, 50 FP, 51 FN, 886 TN. Trong 100 khách đầu bảng có 86 ca, tương ứng 45,26% của 190 ca thực. Xem reports/ecommerce.json. Không so sánh trực tiếp với điểm báo cáo vì quy trình chia khác nhau.
- Tỷ lệ rời bỏ trong dữ liệu gốc là 31,67% ở khách có khiếu nại và 10,93% ở nhóm còn lại. CityTier 3 đạt 21,37%, cao hơn CityTier 2 (19,83%). Đây là tương quan mô tả. Nên thử nghiệm đối chứng trước khi nhận định một chính sách giúp giảm rời bỏ.
- Phân nhóm hành vi dùng DaySinceLastOrder (đơn vị ngày) và OrderCount (tháng trước). Từ 7 ngày gọi là gián đoạn, tối đa 3 ngày và ít nhất 4 đơn là thường xuyên, tối đa 3 ngày với ít đơn hơn là tiềm năng. Các dòng còn lại thuộc nhóm thông thường hoặc thiếu dữ liệu. Đây là ngưỡng minh họa. Ưu tiên xử lý khiếu nại nếu có. Không gán Monetary từ cashback hoặc phần trăm tăng giá trị đơn hàng.
- Chế độ chia nhóm gắn với luồng Kaggle riêng. Khi nhập Excel ở trang Dữ liệu chung, quy trình một ảnh chụp mỗi khách vẫn chia phân tầng thông thường. Tệp mới dùng mô hình Kaggle được chuẩn hóa theo hàm prepare trong ecommerce.py.

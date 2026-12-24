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

Có thể dùng Docker với `docker build -t churnguard .` và `docker run --rm -p 127.0.0.1:8501:8501 churnguard`. Khi triển khai trên Streamlit Community Cloud, chọn nhánh main, app.py và Python 3.12. Ứng dụng học lại cấu hình mẫu khi khởi động và giữ trong bộ nhớ. Không đặt ứng dụng chứa dữ liệu nhạy cảm lên máy chủ công khai.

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

## ChurnGuard v3 · kiểm định

- Chọn **Thương mại điện tử → Nạp dữ liệu Kaggle và kích hoạt mô hình** để dùng [bộ gốc](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction). Nếu dịch vụ nguồn gián đoạn, đặt tệp E Commerce Dataset.xlsx nguyên bản tại data/ecommerce.xlsx khi chạy cục bộ. Kiểm tra SHA-256 trước khi đọc. Phân nhóm theo số ngày từ lần mua cuối và số đơn, chưa kiểm định tác động giữ chân.
- **Kiểm định** hiển thị nhóm trùng, số ca mỗi fold, AP trung bình, SD, hiệu chỉnh, SHAP và hệ số Logistic cho biến số (SHAP từng khách ở Khách hàng, Dự đoán hoặc Kiểm tra ngoài). Độ lệch chuẩn mô tả dao động giữa các fold. Không diễn giải là khoảng tin cậy.
- **Ngân sách** quét ngưỡng trên validation, tối đa hóa lợi ích ròng giả định dưới trần chi, giữ cả nhóm bằng điểm và xét phương án không liên hệ. Giá trị minh họa cần thay bằng chi phí và hiệu quả từ thử nghiệm đối chứng. Không dùng để ước lượng quan hệ nhân quả.
- **Kiểm tra ngoài** nhận CSV/XLSX có hoặc không có nhãn. Khi dùng mô hình thương mại điện tử có thể bật bộ [Suraj Bhandari](https://www.kaggle.com/datasets/surajbhandari527/ecommerce-churn-data-for-churn-prediction-models) hoặc tải lên CSV gốc. Từ 10.205 dòng, bỏ toàn bộ mã lặp hoặc thiếu còn 5.434. Gợi ý thận trọng nếu biến bị thiếu toàn bộ, mã trùng nguồn hoặc phân phối biến thay đổi. Kiểm tra đơn vị, cửa sổ thời gian và lớp dương. Tệp thử giả lập đã được xem nhiều lần, không phải bằng chứng xác nhận độc lập. Báo cáo transfer*.json cố định cấu hình từ seed 42 và học lại trên 5 lần chia của bộ gốc. Không tối ưu trên nhãn ngoài.

### Quy trình

Chọn trước biến theo tên và kiểm tra thống kê trên train của tập biến đã chọn. Mã và nhãn không đi vào pipeline. Mỗi khách có một dòng, tối thiểu 15 dòng mỗi lớp, cần đủ số nhóm để mỗi phần có hai nhãn. Dữ liệu tải lên có thể chứa biến đại diện hoặc biến sau kết quả mà kiểm tra tự động không phát hiện. Không dùng để ra quyết định thực tế khi chưa xác nhận mốc thu thập.

Gom hồ sơ trùng đặc trưng. Với ít nhất 6 biến, tìm thêm cặp khớp mọi biến trừ một giá trị số sai khác tối đa 0,1% theo thang tối thiểu 1. Riêng quy luật Kaggle dùng chênh mã 2.815, chênh một thiết bị, chênh 25 đơn vị hoàn tiền và ba thuộc tính trùng. Các liên kết được nối bắc cầu, không dựa vào Churn. Đây là quy tắc phát hiện, không chứng minh cùng danh tính.

Phân tầng theo nhóm khoảng 60/10/10/20 cho train, hiệu chỉnh, validation, test. Tại Chọn biến có thể khai báo ngày chốt YYYY-MM-DD và số ngày theo dõi. Khi đó dùng các khoảng tăng dần, loại quan sát ở khoảng trước nếu nhãn chưa đủ thời gian hoặc trùng nhóm với khoảng sau. Năm lượt kiểm định tiến dần theo thời gian, cũng loại giao nhóm và chừa khoảng trống nhãn. Cần tự bảo đảm nhãn cuối đã quan sát đủ. Hai mẫu có sẵn thiếu ngày chốt nên chỉ kiểm định hồi cứu.

Trong train, so sánh tối đa 17 cấu hình của 4 họ bằng AP trung bình 5 lượt. Điền thiếu, chuẩn hóa và one-hot học trong từng lượt. Học lại cấu hình thắng trên train, hiệu chỉnh sigmoid trên tập riêng khi có ít nhất 10 mẫu mỗi lớp và hệ số dương. Kiểm tra Brier và ECE 10 khoảng. Hiệu chỉnh có thể làm điểm xấu hơn. Chọn ngưỡng F-beta trên validation, báo cáo test với ngưỡng khóa. Thử nhiều cấu hình sau khi đã xem điểm test làm mất tính độc lập. Cần kiểm tra cuối trên lô mới đã khóa. SHAP giải thích điểm trước hiệu chỉnh.

### Tái lập

Ứng dụng mẫu dùng cấu hình đã lưu trong JSON và học lại từ dữ liệu đã xác minh để giảm thời gian khởi động. Huấn luyện tùy chỉnh chạy toàn bộ lưới đã chọn. Để tạo lại các báo cáo theo thứ tự, chạy trong môi trường đã cài requirements.txt.

```bash
python core.py
python ecommerce.py
python portable.py
python external.py
python external.py --portable
python -m pytest -q
```

Chỉ tải các tệp tổng hợp lên GitHub. Cần giữ core.py, validation.py và đúng phiên bản thư viện để đọc pipeline xuất từ ứng dụng. Không mở joblib từ nguồn không tin cậy.

# ChurnGuard v4 · Dự đoán khách hàng rời bỏ trong thương mại điện tử

[Ứng dụng Streamlit](https://churnguard-uel.streamlit.app/) · [Nguồn duy nhất trên Kaggle](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction) · [Kết quả thực nghiệm](reports/ecommerce.json)

## Dữ liệu và quy trình

Ứng dụng dùng duy nhất bộ E-Commerce Customer Churn của Ankit Verma. Hàm load trong ecommerce.py kiểm tra SHA-256 của E Commerce Dataset.xlsx rồi đọc trang E Comm. Chương trình giữ 5.630 khách, gồm 948 ca Churn = 1. Không nối dữ liệu từ các tệp tải lên. Trang Dự đoán chỉ chấm điểm, bỏ qua nhãn và không cập nhật tham số.

Giữ cố định 15 biến liệt kê trong ecommerce.FEATURES. CustomerID dùng để ghép nhóm và hiển thị. Churn là nhãn. Gender, MaritalStatus và NumberOfAddress không dùng làm đầu vào. Chuẩn hóa tên nhóm đồng nghĩa trước khi chia. Bước điền thiếu, chuẩn hóa biến số và one-hot đều học trong từng phần huấn luyện.

Sau chuẩn hóa còn 4.825 hồ sơ phân biệt. Ghép các hồ sơ trùng và 2.815 cặp có mã cách nhau 2.815, số thiết bị chênh 1, hoàn tiền chênh 25, cùng mức hài lòng, cấp khu vực và khiếu nại. Quy tắc này dành riêng cho tệp đã xác minh và không dùng nhãn. Kiểm tra thêm sai khác nhỏ ở một biến số. Nối bắc cầu thành 2.385 nhóm, giữ mỗi nhóm ở cùng một phía khi chia tập ngoài và kiểm định chéo.

| Phần | Khách | Rời bỏ | Mục đích |
|---|---:|---:|---|
| Train | 3.378 | 568 | So sánh 37 cấu hình theo AP trung bình của 5 fold phân tầng theo nhóm |
| Hiệu chỉnh | 564 | 96 | Học sigmoid cho xác suất |
| Validation | 562 | 94 | Chọn ngưỡng F1 trên điểm đã hiệu chỉnh |
| Test | 1.126 | 190 | Đánh giá cấu hình đã khóa |

Dùng seed 42. So sánh Logistic Regression (3 cấu hình), Random Forest (12), Gradient Boosting (4), XGBoost (12) và Extra Trees (6). AP là Average Precision. Mô hình đứng đầu có AP trung bình trên train 79,80% và độ lệch chuẩn giữa fold 4,45 điểm phần trăm. Khóa Random Forest 300 cây, max_features=sqrt và min_samples_leaf=1. Chọn điểm cắt 0,25337 theo F1 validation, áp dụng với độ chính xác đầy đủ.

## Kết quả test nội bộ

| Chỉ số | Giá trị |
|---|---:|
| Precision | 77,66% |
| Recall | 80,53% |
| F1 | 79,07% |
| AP | 85,87% |
| ROC-AUC | 93,54% |
| Accuracy | 92,81% |
| Precision@100 | 95% |

153 ca đúng, 44 báo nhầm, 37 bỏ sót, 892 âm đúng. Trong Top 100 có 95/190 ca rời bỏ. Đây là số phát hiện, chưa đo số giữ chân nhờ liên hệ. Brier trước và sau hiệu chỉnh lần lượt là 0,05874 và 0,05491. Khoảng 95% của F1 xấp xỉ 71,81% đến 85,39% khi lấy mẫu lại theo nhóm 1.000 lần trên test, giữ nguyên mô hình. Đây là ước lượng có điều kiện. Bộ test từng được xem ở phiên bản trước. Chưa thể kết luận cải thiện nhỏ có ý nghĩa thống kê, hay kết quả sẽ lặp lại ở kỳ tương lai. Tệp gốc không có ngày chốt để xác nhận mọi biến đều xuất hiện trước nhãn, đặc biệt Complain. Giới hạn kết luận ở nghiên cứu hồi cứu trên một nguồn.

## Sử dụng

- Tổng quan và Ngân sách dùng validation. K là giới hạn liên hệ. Giá trị giữ thêm và chi phí chỉ là giả định mô phỏng.
- Thanh điều hướng gồm Tổng quan, Dữ liệu, Biến đầu vào, Huấn luyện, Đánh giá, Dự đoán, Khách hàng, Thương mại điện tử, Kiểm định và Ngân sách; các tên tương ứng với `pages` trong `app.py`.
- Dữ liệu, Biến đầu vào và Kiểm định giải thích nguồn, cách chia, phân phối điểm, hệ số và kết quả từng fold.
- Huấn luyện thử trong phiên chỉ báo cáo validation và không chấm test. Khôi phục mô hình chính thức để xem điểm test tại Đánh giá. Thanh trượt chỉ đổi chỉ số validation.
- Dự đoán nhận CSV hoặc XLSX tối đa 25 MB, 50.000 dòng và 150 cột; `app.py` kiểm tra cả ba giới hạn trước khi xử lý. Cần mã duy nhất và các biến tương thích. Không tải thông tin nhạy cảm lên dịch vụ công khai. SHAP giải thích điểm trước hiệu chỉnh.

## Chạy cục bộ và tái lập

Dùng Python 3.12, khuyến nghị môi trường ảo. Trên Windows có thể chạy run.bat. Lần đầu cần kết nối Internet. Nếu Kaggle gián đoạn, đặt bản Excel nguyên gốc tại data/ecommerce.xlsx.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Ứng dụng dùng cấu hình chọn trước trong reports/ecommerce.json rồi học lại mô hình trên phần train đúng phiên bản. Để chạy đầy đủ lưới và kiểm thử, dùng các lệnh sau trong thư mục dự án.

```bash
python ecommerce.py
python -m pytest -q
```

Mô hình và dữ liệu thô không được đưa lên GitHub. Chỉ mở joblib từ nguồn tin cậy và giữ đúng môi trường cùng các mô-đun khi tái sử dụng. Khi triển khai trên Streamlit chọn nhánh main, app.py.

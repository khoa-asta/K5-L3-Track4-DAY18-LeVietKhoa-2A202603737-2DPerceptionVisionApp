# Phân tích lỗi checklist trên test

Ba ảnh dưới đây là các ví dụ chọn từ 113 ảnh test hợp lệ, dùng checkpoint `models/best.pt` với ngưỡng confidence 0,80 đã chọn trên validation. `GT` là số lượng theo nhãn thật; `Pred` là số lượng box dự đoán vượt ngưỡng. Cả ba đều là false negative ở cấp checklist: nhãn thật có một vật thể nhưng mô hình không dự đoán được box nào vượt ngưỡng.

| Ảnh | Ground truth | Dự đoán | Quan sát |
|---|---|---|---|
| [`error_01.jpg`](error_01.jpg) | 1 ballpen | 0 | Bút bi tối màu đặt trên nền vở nhiều họa tiết; có thể khó tách khỏi nền. |
| [`error_02.jpg`](error_02.jpg) | 1 ballpen | 0 | Bút bi đỏ sẫm trên nền xanh; thay đổi màu và ánh sáng có thể làm giảm độ tin cậy. |
| [`error_03.jpg`](error_03.jpg) | 1 eraser | 0 | Tẩy tối màu trên nền trắng, đặt nghiêng; hình dáng/vị trí khác biệt có thể làm mô hình bỏ sót. |

Đây là nhận xét trực quan về ba ví dụ, không chứng minh nguyên nhân tổng quát. Test có 26 ballpen và 28 eraser instances; recall tương ứng là 0,423 và 0,500. Cần thêm đánh giá trên dữ liệu đại diện hơn và rà nhãn trước khi quy kết lỗi cho một đặc trưng cụ thể. Ảnh lỗi được tạo bằng inference trên test ở confidence 0,80; không có train hoặc tải thêm dataset trong bước này.

Metadata gốc được lưu trong [`error_analysis.json`](error_analysis.json).

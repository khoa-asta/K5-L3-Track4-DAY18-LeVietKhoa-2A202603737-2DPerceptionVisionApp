# StudyReady — Kiểm tra đồ dùng trước khi đi học

## 1. Ý tưởng

StudyReady hỗ trợ học sinh, sinh viên kiểm tra đồ dùng trước khi đi học: từ một ảnh chụp đồ bày trên bàn, app nhận diện và đếm bút bi, vở, tẩy, rồi đối chiếu với checklist để thông báo món nào còn thiếu.

### Người dùng và tình huống

Người dùng bày đồ cần mang lên bàn và tải một ảnh tĩnh vào app. Kết quả giúp kiểm tra các vật nhìn thấy trong ảnh; đồ nằm trong cặp hoặc bị che hoàn toàn cần được người dùng kiểm tra riêng.

### Phạm vi chức năng

- Bài toán: object detection, kết hợp đếm và đối chiếu checklist.
- Ba lớp: `ballpen` (bút bi), `notebook` (vở), `eraser` (tẩy). Đối chiếu tên và ID lớp trong bản dataset tải về trước khi chuẩn hóa nhãn.
- Đầu vào: một ảnh tĩnh và số lượng cần có của từng loại; checklist mặc định là 1 bút bi, 1 vở, 1 tẩy.
- Đầu ra: ảnh có bounding box, số lượng nhận diện theo lớp, trạng thái đủ/thiếu và số lượng còn thiếu theo checklist.
- Quy tắc cho mỗi lớp: `so_luong_thieu = max(so_luong_can - so_luong_nhan_dien, 0)`. App báo đủ bộ khi cả ba lớp đều có số lượng thiếu bằng 0.
- Dữ liệu giai đoạn hiện tại: dùng [Stationary Items Dataset v8 của national university fast](https://universe.roboflow.com/national-university-fast/stationary-items-dataset/dataset/8), chọn ba lớp trên và tạm hoãn bổ sung dữ liệu tự thu thập. Báo cáo sẽ ghi rõ nguồn công khai và phần xử lý thực tế đã làm; phần đóng góp dữ liệu theo yêu cầu lab cần được giải quyết trước khi nộp.
- Đã fine-tune YOLO26n pretrained bằng hai giai đoạn trên Colab GPU; cấu hình và kết quả validation được ghi ở mục 3.

### Mục tiêu đánh giá

Chỉ số chính là **tỷ lệ ảnh có checklist đúng hoàn toàn**, mục tiêu **ít nhất 85% trên tập test giữ riêng**. Một ảnh được tính đúng khi trạng thái đủ/thiếu của từng lớp trong cả ba lớp đều khớp với trạng thái suy ra từ nhãn thật, sử dụng cùng checklist đầu vào. Tỷ lệ bằng số ảnh đúng hoàn toàn chia tổng số ảnh test. Chỉ số này trực tiếp đo khả năng app nhắc người dùng chuẩn bị đủ đồ.

Báo cáo bổ sung precision và recall từng lớp tại IoU 0.5 để xác định loại đồ bị nhận nhầm hoặc bỏ sót, cùng số ảnh/checklist có trường hợp đủ và thiếu. Nếu tập đo thiếu một loại tình huống thì phải ghi rõ giới hạn đó.

Checkpoint được chọn theo mAP trên validation; ngưỡng 0,80 được chọn bằng exact match của checklist trên validation. Kết quả test giữ riêng được trình bày ở mục 4.

## 2. Dữ liệu (data card)

Nguồn: [Stationary Items Dataset v8](https://universe.roboflow.com/national-university-fast/stationary-items-dataset/dataset/8), giấy phép CC BY 4.0. ZIP YOLO26 được lưu tại `MyDrive/StudyReady/stationary-items-v8.zip`. Bản gốc có 1.162 ảnh, chia 873 train / 175 val / 114 test và 8 lớp. Khi chuẩn bị train, giữ `ball point`, `notebook`, `eraser`, ánh xạ thành `ballpen`, `notebook`, `eraser`; bỏ nhãn các lớp còn lại. Không bổ sung ảnh tự thu thập. Test set được đánh giá một lần sau khi chọn checkpoint.

## 3. Model và train

Mô hình là Ultralytics YOLO26n pretrained, train trên Google Colab với Tesla T4, Python 3.13.16, PyTorch 2.14.1+cu130 và Ultralytics 8.4.225. Train dùng ảnh 640×640, batch 8; tập train có 864 ảnh và validation có 175 ảnh. Giai đoạn đầu đóng băng 10 lớp đầu trong 15 epoch. Giai đoạn hai fine-tune toàn bộ mô hình trong 25 epoch. Một lượt fine-tune tiếp nối 10 epoch được lưu riêng làm ứng viên; validation của ứng viên này thấp hơn nên không được chọn làm `best.pt`.

Kết quả validation của checkpoint được chọn: precision 0,532; recall 0,641; mAP50 0,570; mAP50–95 0,375. Theo lớp (precision / recall / mAP50 / mAP50–95): ballpen 0,419 / 0,552 / 0,456 / 0,252; notebook 0,592 / 0,621 / 0,660 / 0,507; eraser 0,585 / 0,748 / 0,592 / 0,368. Trọng số ở `MyDrive/StudyReady/best.pt`; log validation ở [`docs/train-log.csv`](docs/train-log.csv). `stage1_best.pt` và `full_finetune_candidate.pt` được giữ để so sánh.

Dataset có cả nhãn segmentation và bounding box detection. Pipeline detection bỏ qua các dòng polygon; Ultralytics loại một ảnh test có file nhãn trộn định dạng không hợp lệ. Vì vậy kết quả cần được đọc cùng giới hạn chất lượng nhãn này.

## 4. Đo trung thực

Trên 175 ảnh validation, mô hình đạt mAP50 0,570 và mAP50–95 0,375; log epoch được lưu tại [`docs/train-log.csv`](docs/train-log.csv).

Kết quả test: precision = 0.625, recall = 0.491, mAP50 = 0.566, mAP50-95 = 0.368 trên 113 ảnh hợp lệ. Số liệu tổng hợp ở [`docs/test-metrics.txt`](docs/test-metrics.txt), bảng theo lớp tại [`docs/test-metrics.md`](docs/test-metrics.md) và dữ liệu máy đọc tại [`docs/test-metrics.json`](docs/test-metrics.json). Ngưỡng confidence 0,80 được chọn trên validation theo exact match checklist. Tỷ lệ exact match validation là 67,4% (118/175); trên test giữ riêng là 62,8% (71/113), thấp hơn mục tiêu 85%. Chi tiết ở [`docs/checklist-metrics.md`](docs/checklist-metrics.md) và [`docs/checklist-metrics.json`](docs/checklist-metrics.json). Một trong 114 ảnh test bị loại vì file nhãn trộn segmentation và detection. Theo lớp, ballpen có recall thấp nhất (0,423), notebook có mAP50 cao nhất (0,735), còn eraser có precision 0,511 và recall 0,500. Ba ví dụ lỗi checklist tại ngưỡng 0,80 đều bỏ sót vật có trong nhãn. Ở cả ba ảnh, dự đoán là 0 vật thể dù ground truth có một vật thể. Các ảnh cho thấy lỗi bỏ sót trong điều kiện nền/độ tương phản khác nhau; chúng minh họa lỗi cụ thể nhưng không đủ để kết luận nguyên nhân chung. Metadata và giới hạn phân tích ở [`docs/error-analysis/README.md`](docs/error-analysis/README.md). Demo giao diện Streamlit trên ảnh validation: [`docs/demo/streamlit-app.jpg`](docs/demo/streamlit-app.jpg); ảnh mẫu gốc tại [`docs/demo/input-example.jpg`](docs/demo/input-example.jpg).

![Bỏ sót ballpen trên nền vở hoa văn](docs/error-analysis/error_01.jpg)

![Bỏ sót ballpen trên nền xanh](docs/error-analysis/error_02.jpg)

![Bỏ sót eraser tối màu](docs/error-analysis/error_03.jpg)

## 5. App

`src/app.py` cung cấp giao diện Streamlit để tải ảnh hoặc thử ảnh mẫu, chỉnh số lượng checklist và ngưỡng confidence, xem bounding box, số lượng từng lớp và đồ dùng còn thiếu. Checkpoint `models/final.pt` được nạp mặc định; ngưỡng 0,80 được chọn trên validation theo exact match. Demo: `docs/demo/streamlit-app.jpg`, ảnh chụp giao diện khi chạy suy luận trên [`docs/demo/input-example.jpg`](docs/demo/input-example.jpg). Môi trường đã chạy thử bằng Python 3.14.10, PyTorch 2.15.0 CPU, Ultralytics 8.4.225 và Streamlit 1.68.0; kết quả thử app được ghi lại trong ảnh demo.

## 6. Thử nghiệm thêm (tuỳ chọn)

Không chạy baseline zero-shot hoặc thí nghiệm bổ sung. Phần thực nghiệm hiện tại tập trung so sánh mô hình đóng băng một phần với fine-tune toàn bộ, rồi chọn checkpoint và confidence bằng validation.

## 7. Hạn chế và bước tiếp

Ballpen là lớp yếu nhất trên test với recall 0,423; eraser cũng còn nhiều dự đoán sai và bỏ sót (precision 0,511; recall 0,500). Exact match checklist 62,8% chưa đạt mục tiêu 85%. Một ảnh test bị loại do nhãn trộn segmentation/detection. Ngoài ra, dataset ghi 873 ảnh train nhưng log train ghi 864 ảnh; nguyên nhân chênh lệch 9 ảnh chưa được xác minh. Theo quyết định hiện tại, dự án tạm dùng dataset công khai và không bổ sung data tự chuẩn bị. Đây là giới hạn đáng kể vì yêu cầu lab ghi rõ cần có dataset do người học tự chuẩn bị hoặc bổ sung phần dữ liệu của mình. Trước khi cải thiện điểm số, cần rà soát chênh lệch dữ liệu và nhãn; mọi thay đổi mô hình/ngưỡng phải chọn trên validation rồi mới đánh giá test mới.

## 8. Cách chạy lại

Để train lại, dùng notebook `StudyReady_YOLO26n_Train.ipynb` và dataset ZIP hiện có trong Drive `MyDrive/StudyReady/stationary-items-v8.zip`. Checkpoint suy luận được đóng gói tại `models/final.pt`; dữ liệu test ở `docs/test-metrics.txt`. Tạo virtual environment, cài dependencies, kiểm tra môi trường rồi chạy app:

```powershell
python -m venv .venv
$LabPython = Join-Path (Get-Location).Path ".venv\Scripts\python.exe"
& $LabPython -m pip install --upgrade pip
& $LabPython -m pip install -r requirements.txt
& $LabPython -m src.check_environment
& $LabPython -m streamlit run src/app.py --browser.gatherUsageStats false
```

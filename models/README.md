# Thư mục lưu trọng số mô hình (`.pt`)

- `models/best.pt`: File trọng số YOLOv8 **cuối cùng** sau khi huấn luyện trên tập dữ liệu nguyên liệu tiếng Việt (`python-ai/training/train_yolo.py` hoặc Google Colab `notebooks/Train_YOLOv8_Ingredients_VI.ipynb`).
- `models/model_info.json`: Metadata được sinh tự động cùng `best.pt` (chứa danh sách 39 nhãn tiếng Việt và các chỉ số mAP/Precision/Recall).
- `models/pretrained/yolov8n.pt`: Trọng số nền tảng pretrained trên COCO (dùng làm backbone transfer learning khi huấn luyện và dùng làm chế độ dự phòng chạy thử trong lúc chưa có `best.pt`).

Khi `models/best.pt` tồn tại, `python-ai/inference.py` và `python-ai/app.py` sẽ **tự động ưu tiên nạp `best.pt`**.

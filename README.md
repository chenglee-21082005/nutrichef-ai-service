# Module Nhận diện Nguyên liệu Tiếng Việt (Môn Nhập môn Xử lý ảnh)

Thư mục độc lập phục vụ môn **Nhập môn Xử lý ảnh**, xây dựng đầy đủ pipeline từ **tiền xử lý ảnh (OpenCV / Pillow)** -> **tạo dataset & huấn luyện mô hình YOLOv8 xuất file `.pt` cuối** -> **dịch vụ AI Python** -> **API Node.js Express kết nối PostgreSQL (`DB.sql` & `Data.sql`)** để app upload ảnh từ máy/điện thoại nhận diện trực tiếp ra nhãn tiếng Việt.

> **Lưu ý:** Toàn bộ module nằm gọn trong `nhap-mon-xu-ly-anh/` và **không chỉnh sửa** mã nguồn gốc trong `backend-api/`, `ai-service/`, `mobile-app/`, `DB.sql` hay `Data.sql`.

---

## 1. Cấu trúc thư mục

```text
nhap-mon-xu-ly-anh/
├── config/
│   ├── ingredients_vi.json                # 72 nhãn nguyên liệu tiếng Việt mở rộng từ Data.sql + bếp Việt + aliases + HSV hint
│   ├── dataset_sources.json               # Ánh xạ 72 lớp sang Open Images V6/V7, Bing, Wikimedia Commons, Openverse & CLIP prompts
│   └── dataset.yaml                       # Cấu hình tập train/val/test YOLO với 72 nhãn tiếng Việt
├── models/
│   ├── pretrained/yolov8n.pt              # Bản sao trọng số COCO dùng transfer learning / demo fallback
│   ├── best.pt                            # File .pt cuối sau khi huấn luyện (tự sinh khi chạy train)
│   └── README.md
├── python-ai/
│   ├── requirements.txt
│   ├── app.py                             # Flask AI Service (/health, /labels, /detect/image, /process/steps)
│   ├── inference.py                       # CLI & module nhận diện bằng best.pt (fallback yolov8n.pt)
│   ├── image_processing/
│   │   ├── pipeline.py                    # Gray-World WB, CLAHE (LAB), Bilateral/Gaussian/Median, Canny, HSV + Morphology, Contours ROI
│   │   └── visualizer.py                  # Vẽ bounding box + nhãn tiếng Việt UTF-8 bằng Pillow & xuất ảnh các bước
│   ├── data_prep/
│   │   ├── dataset_common.py              # Hàm kiểm tra ảnh, MD5 & dHash chống trùng lặp, chuẩn hóa alias
│   │   ├── fetch_openimages.py            # Tải ảnh + bounding box thật từ Open Images (không cần API key)
│   │   ├── collect_web_images.py          # Thu thập ảnh thực từ Bing, Wikimedia Commons & Openverse có lọc CLIP
│   │   ├── auto_label_boxes.py            # Tự động gán nhãn bbox sát vật thể (GrabCut/HSV + tùy chọn YOLO-World)
│   │   ├── generate_multi_ingredient_scenes.py # Sinh ảnh ghép đa nguyên liệu (4-12 món/ảnh) không rò rỉ dữ liệu
│   │   ├── import_yolo_dataset.py         # Import & map nhãn tự động từ dataset YOLO Roboflow/Kaggle (.zip hoặc thư mục)
│   │   ├── dataset_audit.py               # Kiểm toán số lượng ảnh/nhãn, xóa ảnh hỏng/trùng, cân bằng lớp
│   │   ├── prepare_dataset.py             # Chia phân tầng train/val/test 72 lớp, tự gán nhãn GrabCut nếu chưa có .txt
│   │   ├── augment_dataset.py             # Tăng cường dữ liệu tĩnh tùy chọn đồng bộ bbox
│   │   └── build_full_dataset.py          # Lệnh tổng hợp 1 bước tạo đầy đủ dataset 72 lớp + ảnh ghép đa nguyên liệu
│   └── training/
│       ├── train_yolo.py                  # Huấn luyện YOLO11/YOLOv8 (cos_lr, mosaic, copy_paste) -> xuất models/best.pt
│       └── evaluate_model.py              # Đánh giá mAP@50, Precision, Recall trên tập test
├── notebooks/
│   └── Train_YOLOv8_Ingredients_VI.ipynb  # Notebook Google Colab train ra file best.pt cuối
├── backend-express/
│   ├── package.json
│   ├── .env.example
│   ├── server.js                          # Express REST API độc lập (cổng 4000) nhận ảnh upload từ app
│   └── src/                               # Kết nối PostgreSQL (ingredient, recipe, recipe_ingredient_map, recommendation_log)
├── sql/
│   └── verify_ingredients.sql             # Truy vấn kiểm tra dữ liệu DB.sql & Data.sql
├── scripts/
│   ├── generate_sample_synthetic_data.py  # Sinh ảnh mẫu để dry-run kiểm thử pipeline
│   ├── test_image_processing.py           # Kiểm thử nhanh các bước xử lý ảnh trên 1 ảnh
│   └── run_demo.bat                       # Chạy nhanh Python AI + Node.js Express trên Windows
└── tests/
    ├── test_pipeline_unit.py              # Unit test Python (image processing, dataset prep, augmentation, mapping)
    └── test_label_mapper.js               # Unit test Node.js (chuẩn hóa tiếng Việt & đối chiếu Data.sql)
```

---

## 2. Pipeline Xử lý ảnh áp dụng

1. **Đọc ảnh & Chuẩn hóa hướng EXIF (`load_image_rgb`)**: Xử lý ảnh chụp từ điện thoại bị xoay EXIF.
2. **Cân bằng trắng Gray-World (`gray_world_white_balance`)**: Khắc phục ánh sáng vàng/xanh trong bếp.
3. **Tăng cường tương phản cục bộ CLAHE trên kênh L (`apply_clahe_lab`)**: Chuyển `RGB -> CIE LAB`, cân bằng sáng cục bộ không làm bệt màu thực phẩm.
4. **Khử nhiễu bảo toàn biên (`denoise_image`)**: Bộ lọc `Bilateral Filter` (hỗ trợ cả `Gaussian`, `Median`) giảm nhiễu cảm biến nhưng giữ sắc nét viền rau củ/thịt cá.
5. **Phát hiện biên Canny (`detect_edges_canny`) & Phân đoạn HSV + Hình thái học (`segment_foreground_hsv`)**: Kết hợp Otsu thresholding + Morphology (`CLOSE`/`OPEN`) để tách nền và xác định **Contours / ROI ứng viên**.
6. **Suy luận YOLOv8 (`.pt`) & Phân tích màu HSV (`compute_hsv_profile`)**: Trả về nhãn tiếng Việt chuẩn hóa NFC + độ tin cậy + bounding box + tông màu chủ đạo + ảnh kết quả vẽ chữ tiếng Việt bằng Pillow (tránh lỗi `???` của `cv2.putText`).

---

## 3. Quy trình tạo dataset và huấn luyện ra file `models/best.pt` cuối

### Bước A: Cài đặt thư viện Python
```powershell
cd nhap-mon-xu-ly-anh
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r python-ai\requirements.txt
```

### Bước B: Tạo bộ dataset đầy đủ (72 lớp nguyên liệu tiếng Việt + cảnh đa nguyên liệu)

**Cách 1 — Tự động tải, lọc CLIP, auto-label & sinh ảnh ghép đa nguyên liệu (không cần API key):**
```powershell
python python-ai\data_prep\build_full_dataset.py --target-per-class 75 --openimages-splits validation test --multi-train 1400 --multi-val 180 --multi-test 140
```
*(Nếu chạy trên Colab GPU và muốn lấy nhiều hơn từ Open Images + dùng YOLO-World siết bbox: thêm `--openimages-splits validation test train --use-yolo-world`)*

### Bước C: Huấn luyện xuất file `models/best.pt`
- **Chạy trên máy có GPU:**
```powershell
python python-ai\training\train_yolo.py --data dataset\processed\dataset.yaml --base-weights yolo11s.pt --output models\best.pt --epochs 100
```
- **Hoặc chạy trên Google Colab (T4 GPU miễn phí):** Đóng gói bundle `python scripts\build_colab_bundle.py` -> upload `colab_train_bundle_72vi.zip` lên Drive -> mở [Train_YOLOv8_Ingredients_VI.ipynb](notebooks/Train_YOLOv8_Ingredients_VI.ipynb), chạy tuần tự các cell và tải `best.pt` đặt vào `nhap-mon-xu-ly-anh/models/best.pt`.

### Bước D: Đánh giá và suy luận thử bằng CLI
```powershell
python python-ai\training\evaluate_model.py --weights models\best.pt --data dataset\processed\dataset.yaml --split test
python python-ai\inference.py --image path\to\image.jpg --save-steps python-ai\outputs\cli_demo
```

---

## 4. Chạy API Node.js Express + PostgreSQL & Kết nối App upload ảnh từ máy

1. Đảm bảo PostgreSQL đã import `DB.sql` và `Data.sql`.
2. Cài đặt và cấu hình `backend-express`:
```powershell
cd nhap-mon-xu-ly-anh\backend-express
copy .env.example .env
# Sửa DB_NAME, DB_USER, DB_PASSWORD, DB_PORT trong .env cho đúng PostgreSQL của bạn
npm.cmd install
```
*(Trên Windows nếu PowerShell chặn `npm.ps1`, dùng `npm.cmd install`)*

3. Chạy dịch vụ để App upload ảnh trực tiếp:
- **Cách 1 — Gắn vào `backend-api` hiện có của app NutriChef (khuyên dùng):**
  Chạy Python AI Service ở cổng `5000` (hoặc giữ cổng `5001` và đặt `AI_SERVICE_BASE_URL=http://localhost:5001` trong `backend-api/.env`):
  ```powershell
  set PORT=5000
  python nhap-mon-xu-ly-anh\python-ai\app.py
  ```
  Khi người dùng upload ảnh từ máy/điện thoại trên app (`POST /api/ai/detect-ingredients?type=image`), `backend-api` tự gọi sang module mới, nhận nhãn tiếng Việt từ `.pt` và truy vấn PostgreSQL.
- **Cách 2 — Chạy server Express độc lập trong `nhap-mon-xu-ly-anh` (cổng `4000`):**
  ```powershell
  # Terminal 1 (trong venv Python)
  python nhap-mon-xu-ly-anh\python-ai\app.py

  # Terminal 2
  cd nhap-mon-xu-ly-anh\backend-express
  node server.js
  ```
  App hoặc Postman gọi `POST http://localhost:4000/api/ai/detect-ingredients?type=image` (hoặc `POST http://localhost:4000/api/ingredients/detect`) với field `file`.

### Các API chính của Backend Express
- `GET /api/health`: Kiểm tra trạng thái Express, PostgreSQL và Python AI (`.pt` đang nạp).
- `POST /api/ai/detect-ingredients` (và `POST /api/ingredients/detect`): Nhận ảnh upload (`file`), gọi Python AI -> trả về nhãn tiếng Việt, bounding box, màu HSV, đối chiếu `ingredient` trong PostgreSQL và gợi ý món ăn từ `recipe_ingredient_map`.
- `POST /api/ingredients/process-steps`: Chạy riêng các bước tiền xử lý ảnh để xuất ảnh phân tích từng bước khi cần làm báo cáo.
- `GET /api/ingredients`: Lấy danh sách nguyên liệu `ACTIVE` từ PostgreSQL.
- `POST /api/recipes/recommend`: Gợi ý công thức theo `ingredientIds`.

---

## 5. Kiểm thử tự động (Unit Tests)
```powershell
# Test Python (Pipeline Xử lý ảnh, dataset prep, augmentation, ánh xạ nhãn)
python -m unittest discover -s nhap-mon-xu-ly-anh\tests -p "test_*.py" -v

# Test Node.js (Chuẩn hóa tiếng Việt & kiểm tra khớp 39 nhãn với Data.sql)
node --test nhap-mon-xu-ly-anh\tests\test_label_mapper.js
```

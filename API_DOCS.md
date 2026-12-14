# NutriChef AI Service — API Documentation

Tài liệu API cho dịch vụ Python AI (`python-ai/app.py`), phục vụ nhận diện **74 nguyên liệu tiếng Việt** (`YOLO11m`), phân loại **81 món ăn Việt Nam** (`YOLO11s-cls`), nhận diện **giọng nói**, và **pipeline tiền xử lý ảnh**.

- **Local default URL:** `http://localhost:5001` (hoặc `PORT` từ biến môi trường; Docker mặc định `7860`)
- **Production URL (Render):** `https://nutrichef-ai-service.onrender.com`
- **Định dạng ảnh hỗ trợ:** `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`

---

## Biến môi trường

| Biến | Mặc định | Mô tả |
|---|---|---|
| `PORT` | `5001` | Cổng HTTP của Flask server (`7860` trong `Dockerfile`) |
| `YOLO_WEIGHTS_PATH` | `models/best.pt` | Đường dẫn file trọng số nhận diện nguyên liệu |
| `YOLO_DISH_WEIGHTS_PATH` | `models/best_dish_cls.pt` | Đường dẫn file trọng số phân loại món ăn |
| `BACKEND_INGREDIENTS_URL` | `http://localhost:3000/api/internal/all-ingredients` | Endpoint lấy danh sách nguyên liệu từ Backend để `/detect/voice` đối chiếu |

---

## Danh sách Endpoints

### 1. Kiểm tra trạng thái service
- **Method & Path:** `GET /health`
- **Response (`200 OK`):**
```json
{
  "status": "ok",
  "service": "nhap-mon-xu-ly-anh-ai",
  "model_file": "best.pt",
  "model_mode": "custom_pt",
  "num_classes": 74,
  "dish_model_ready": true,
  "num_dish_classes": 81,
  "opencv_available": true,
  "torch_available": true,
  "ultralytics_available": true
}
```

---

### 2. Lấy danh sách 74 nhãn nguyên liệu
- **Method & Path:** `GET /labels`
- **Response (`200 OK`):**
```json
{
  "status": "success",
  "num_classes": 74,
  "classes": [ ... ]
}
```

---

### 3. Lấy danh sách 81 nhãn món ăn
- **Method & Path:** `GET /dishes`
- **Response (`200 OK`):**
```json
{
  "status": "success",
  "model_ready": true,
  "num_classes": 81,
  "classes": [ ... ]
}
```

---

### 4. Nhận diện nguyên liệu từ ảnh
- **Method & Path:** `POST /detect/image`
- **Content-Type:** `multipart/form-data`
- **Body:**
  - `file` *(bắt buộc)*: File ảnh cần nhận diện.
- **Query params hoặc Form fields (tùy chọn):**
  - `conf` *(float, mặc định `0.25`)*: Ngưỡng confidence tối thiểu.
  - `iou` *(float, mặc định `0.45`)*: Ngưỡng IoU cho NMS.
  - `preprocess` *(bool, mặc định `true`)*: Bật/tắt tiền xử lý ảnh OpenCV.
  - `multi_pass` *(bool, mặc định `true`)*: Chạy đa lượt để tăng khả năng bắt nguyên liệu.
  - `tiled_sahi` *(bool, mặc định `true`)*: Cắt lát kiểu SAHI để bắt vật thể nhỏ/nhiều nguyên liệu.
  - `save_steps` *(bool, mặc định `true`)*: Lưu ảnh từng bước xử lý vào `/artifacts/<job_id>/<filename>`.
- **Mã lỗi:** `400` (thiếu/sai file), `503` (model chưa sẵn sàng), `500` (lỗi xử lý).

---

### 5. Phân loại món ăn từ ảnh
- **Method & Path:** `POST /detect/dish`
- **Content-Type:** `multipart/form-data`
- **Body:**
  - `file` *(bắt buộc)*: File ảnh món ăn.
- **Query params hoặc Form fields (tùy chọn):**
  - `top_k` *(int, mặc định `5`, giới hạn `1..5`)*: Số lượng món ăn ứng viên trả về.
- **Response (`200 OK`):** Trả về kết quả dự đoán món ăn (`detected_dish`, `recipe_id`, `confidence`, `detected_ingredients`, ...).
- **Mã lỗi:** `400` (thiếu/sai file), `503` (model món ăn chưa sẵn sàng), `500` (lỗi xử lý).

---

### 6. Nhận diện nguyên liệu từ giọng nói
- **Method & Path:** `POST /detect/voice`
- **Content-Type:** `multipart/form-data`
- **Body:**
  - `file` *(bắt buộc)*: File âm thanh (ví dụ `.m4a`, `.wav`, ...; sử dụng `ffmpeg`/`pydub` và `SpeechRecognition`).
- **Ghi chú:** Service sẽ gọi `BACKEND_INGREDIENTS_URL` để đối chiếu tên nguyên liệu tiếng Việt.
- **Mã lỗi:** `400` (thiếu/sai file), `500` (lỗi xử lý).

---

### 7. Chạy riêng pipeline tiền xử lý ảnh
- **Method & Path:** `POST /process/steps`
- **Content-Type:** `multipart/form-data`
- **Body:**
  - `file` *(bắt buộc)*: File ảnh đầu vào.
- **Response (`200 OK`):**
```json
{
  "status": "success",
  "job_id": "a1b2c3d4e5f6",
  "applied_steps": [ ... ],
  "roi_boxes": [ ... ],
  "metrics": { ... },
  "artifact_urls": {
    "<step_key>": "/artifacts/a1b2c3d4e5f6/<filename>"
  }
}
```

---

### 8. Tải ảnh kết quả từng bước xử lý
- **Method & Path:** `GET /artifacts/<job_id>/<filename>`
- **Mô tả:** Trả về file ảnh sinh ra từ `/detect/image` (khi `save_steps=true`) hoặc `/process/steps`.

---

## Ví dụ gọi nhanh bằng `curl`

```bash
# Kiểm tra health
curl https://nutrichef-ai-service.onrender.com/health

# Nhận diện nguyên liệu trong ảnh
curl -X POST https://nutrichef-ai-service.onrender.com/detect/image \
  -F "file=@test.jpg"

# Nhận diện món ăn
curl -X POST https://nutrichef-ai-service.onrender.com/detect/dish \
  -F "file=@pho_bo.jpg"
```

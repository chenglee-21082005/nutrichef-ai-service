-- Kiểm tra danh sách nguyên liệu trong PostgreSQL sau khi import DB.sql & Data.sql
-- Đảm bảo các nhãn tiếng Việt cốt lõi của module Xử lý ảnh đều có trạng thái ACTIVE

SELECT
    ingredient_id,
    name,
    type,
    is_common,
    COALESCE(status, 'ACTIVE') AS status,
    keywords
FROM ingredient
WHERE LOWER(name) IN (
    'thịt gà ức', 'thịt gà', 'ức gà',
    'thịt bò nạc', 'thịt bò',
    'thịt heo ba chỉ', 'thịt lợn',
    'cá hồi', 'cá thu', 'tôm sú', 'tôm', 'mực',
    'trứng', 'trứng gà', 'đậu phụ', 'bánh mì', 'bún tươi', 'ngô',
    'khoai tây', 'khoai lang', 'cà rốt', 'cà chua',
    'rau muống', 'súp lơ', 'súp lơ xanh', 'cải thìa', 'bắp cải', 'xà lách',
    'hành tây', 'hành lá', 'dưa chuột', 'cà tím', 'bí ngô',
    'mướp đắng', 'giá đỗ', 'nấm kim châm', 'nấm',
    'tỏi', 'ớt', 'gừng', 'sả tươi', 'chanh',
    'táo', 'chuối', 'cam', 'dứa', 'dưa hấu'
)
ORDER BY ingredient_id ASC;

-- Kiểm tra các công thức APPROVED đã map nguyên liệu
SELECT
    r.recipe_id,
    r.title,
    ARRAY_AGG(i.name ORDER BY i.ingredient_id) AS ingredients
FROM recipe r
JOIN recipe_ingredient_map rim ON r.recipe_id = rim.recipe_id
JOIN ingredient i ON i.ingredient_id = rim.ingredient_id
WHERE COALESCE(r.status, 'APPROVED') = 'APPROVED'
GROUP BY r.recipe_id, r.title
ORDER BY r.recipe_id ASC
LIMIT 20;

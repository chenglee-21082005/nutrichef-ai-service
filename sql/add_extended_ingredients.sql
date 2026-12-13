-- Bổ sung 11 nguyên liệu mở rộng ngoài Data.sql gốc vào bảng ingredient (PostgreSQL)
-- Chạy tùy chọn sau khi đã import DB.sql và Data.sql; không làm thay đổi dữ liệu gốc.
INSERT INTO ingredient (name, type, is_common, status, keywords)
SELECT v.name, v.type, v.is_common, 'ACTIVE', v.keywords
FROM (
VALUES
    ('Súp lơ trắng', 'VEGETABLE', true, 'súp lơ trắng, bông cải trắng, cauliflower'),
    ('Cải thảo', 'VEGETABLE', true, 'cải thảo, cải bắc thảo, napa cabbage'),
    ('Đậu cô ve', 'VEGETABLE', true, 'đậu cô ve, đậu ve, đậu đũa, green beans'),
    ('Mướp hương', 'VEGETABLE', true, 'mướp hương, quả mướp, luffa'),
    ('Hành tím', 'SPICE', true, 'hành tím, hành khô, củ hành tím, shallot'),
    ('Nghệ', 'SPICE', true, 'nghệ, củ nghệ, nghệ tươi, turmeric'),
    ('Nấm hương', 'VEGETABLE', true, 'nấm hương, nấm đông cô, shiitake'),
    ('Rau mùi', 'SPICE', true, 'rau mùi, ngò rí, ngò, cilantro, coriander'),
    ('Cua ghẹ', 'MEAT', false, 'cua ghẹ, cua, ghẹ, cua biển, crab'),
    ('Ngao sò', 'MEAT', true, 'ngao sò, ngao, nghêu, sò, clam'),
    ('Thanh long', 'FRUIT', true, 'thanh long, quả thanh long, dragon fruit')
) AS v(name, type, is_common, keywords)
WHERE NOT EXISTS (
    SELECT 1
    FROM ingredient i
    WHERE LOWER(i.name) = LOWER(v.name)
);

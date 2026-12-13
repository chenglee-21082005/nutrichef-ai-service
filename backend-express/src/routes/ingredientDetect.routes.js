'use strict';

const express = require('express');
const router = express.Router();
const { upload } = require('../middlewares/upload');
const {
    getHealth,
    detectIngredients,
    processImageSteps,
    listIngredients,
    getAllIngredientsInternal,
    recommendRecipes,
    proxyArtifact,
} = require('../controllers/ingredientDetectController');

router.get('/health', getHealth);
router.get('/ingredients', listIngredients);
router.get('/internal/all-ingredients', getAllIngredientsInternal);

// Endpoint nhận diện nguyên liệu nhãn tiếng Việt (hỗ trợ cả route chuẩn và route tương thích NutriChef)
router.post('/ingredients/detect', upload.single('file'), detectIngredients);
router.post('/ai/detect-ingredients', upload.single('file'), detectIngredients);

// Endpoint minh họa riêng các bước tiền xử lý ảnh OpenCV
router.post('/ingredients/process-steps', upload.single('file'), processImageSteps);

// Gợi ý công thức từ danh sách ingredient_id trong PostgreSQL
router.post('/recipes/recommend', recommendRecipes);

// Proxy ảnh kết quả & các bước xử lý ảnh từ Python AI Service
router.get('/ai-artifacts/:jobId/:filename', proxyArtifact);

module.exports = router;

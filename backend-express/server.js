'use strict';

const path = require('path');
const express = require('express');
const cors = require('cors');
require('dotenv').config({ path: path.resolve(__dirname, '.env') });

const ingredientDetectRoutes = require('./src/routes/ingredientDetect.routes');
const db = require('./src/config/db');
const { getAiHealth } = require('./src/services/aiClientService');

const app = express();
const PORT = Number(process.env.PORT || 4000);

app.use(cors());
app.use(express.json());
app.use(express.urlencoded({ extended: true }));

// API Routes (tương thích endpoint upload ảnh từ app: POST /api/ai/detect-ingredients)
app.use('/api', ingredientDetectRoutes);

// Error Handler (Multer & Runtime)
app.use((err, req, res, next) => {
    const status = Number(err?.statusCode || 400);
    res.status(status).json({
        status: 'error',
        error: err?.message || 'Lỗi không xác định trên server',
    });
});

if (require.main === module) {
    app.listen(PORT, async () => {
        const [dbHealth, aiHealth] = await Promise.all([db.checkConnection(), getAiHealth()]);
        console.log(`🚀 Express Module Nhập môn Xử lý ảnh chạy tại http://localhost:${PORT}`);
        console.log(`   - PostgreSQL: ${dbHealth.connected ? 'Đã kết nối' : `Chưa kết nối (${dbHealth.reason})`}`);
        console.log(`   - Python AI:  ${aiHealth.reachable ? `Sẵn sàng (${aiHealth.model_file} / ${aiHealth.model_mode})` : 'Chưa bật'}`);
    });
}

module.exports = app;

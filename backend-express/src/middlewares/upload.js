'use strict';

const fs = require('fs');
const path = require('path');
const multer = require('multer');

const uploadDir = path.resolve(__dirname, '../../uploads');
if (!fs.existsSync(uploadDir)) {
    fs.mkdirSync(uploadDir, { recursive: true });
}

const ALLOWED_MIME_TYPES = new Set([
    'image/jpeg',
    'image/jpg',
    'image/png',
    'image/webp',
    'image/bmp',
]);

const upload = multer({
    dest: uploadDir,
    limits: {
        fileSize: 15 * 1024 * 1024, // Tối đa 15 MB
    },
    fileFilter: (req, file, cb) => {
        if (!file.mimetype || ALLOWED_MIME_TYPES.has(file.mimetype.toLowerCase()) || file.mimetype.startsWith('image/')) {
            cb(null, true);
            return;
        }
        cb(new Error('Chỉ chấp nhận định dạng ảnh (JPG, PNG, WEBP, BMP)'));
    },
});

module.exports = { upload };

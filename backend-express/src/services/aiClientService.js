'use strict';

const axios = require('axios');
const FormData = require('form-data');
const fs = require('fs');

const AI_SERVICE_BASE_URL = String(
    process.env.AI_SERVICE_BASE_URL || 'http://localhost:5001'
).replace(/\/$/, '');
const AI_SERVICE_TIMEOUT_MS = Number(process.env.AI_SERVICE_TIMEOUT_MS || 30000);

const getAiHealth = async () => {
    try {
        const res = await axios.get(`${AI_SERVICE_BASE_URL}/health`, { timeout: 3000 });
        return { reachable: true, ...res.data };
    } catch (error) {
        return {
            reachable: false,
            error: error.message,
            url: AI_SERVICE_BASE_URL,
        };
    }
};

const forwardImageToAi = async (endpointPath, file, queryParams = {}) => {
    const formData = new FormData();
    const filename = String(file.originalname || 'upload.jpg').trim();
    const contentType = String(file.mimetype || 'image/jpeg').trim();

    formData.append('file', fs.createReadStream(file.path), {
        filename,
        contentType,
    });

    const response = await axios.post(`${AI_SERVICE_BASE_URL}${endpointPath}`, formData, {
        headers: { ...formData.getHeaders() },
        params: queryParams,
        timeout: AI_SERVICE_TIMEOUT_MS,
    });

    return response.data;
};

const detectIngredientsViaAi = async (file, options = {}) => {
    return forwardImageToAi('/detect/image', file, {
        conf: options.conf ?? 0.25,
        iou: options.iou ?? 0.45,
        preprocess: options.preprocess ?? 'true',
        save_steps: options.save_steps ?? 'true',
    });
};

const processImageStepsViaAi = async (file) => {
    return forwardImageToAi('/process/steps', file);
};

const fetchArtifactStream = async (jobId, filename) => {
    const url = `${AI_SERVICE_BASE_URL}/artifacts/${encodeURIComponent(jobId)}/${encodeURIComponent(filename)}`;
    return axios.get(url, {
        responseType: 'stream',
        timeout: 10000,
    });
};

module.exports = {
    AI_SERVICE_BASE_URL,
    getAiHealth,
    detectIngredientsViaAi,
    processImageStepsViaAi,
    fetchArtifactStream,
};

'use strict';

const fs = require('fs');
const db = require('../config/db');
const {
    getAiHealth,
    detectIngredientsViaAi,
    processImageStepsViaAi,
    fetchArtifactStream,
} = require('../services/aiClientService');
const {
    resolveIngredientsFromDb,
    recommendRecipesByIngredientIds,
    logImageRecommendationIfPossible,
    getAllActiveIngredients,
} = require('../services/ingredientDbService');

const cleanupTempFile = (filePath) => {
    try {
        if (filePath && fs.existsSync(filePath)) {
            fs.unlinkSync(filePath);
        }
    } catch (_) {}
};

const rewriteArtifactUrls = (jobId, artifactUrls = {}) => {
    if (!jobId || !artifactUrls) return {};
    const mapped = {};
    for (const [key, rawUrl] of Object.entries(artifactUrls)) {
        const filename = String(rawUrl || '').split('/').pop();
        if (filename) {
            mapped[key] = `/api/ai-artifacts/${encodeURIComponent(jobId)}/${encodeURIComponent(filename)}`;
        }
    }
    return mapped;
};

const getHealth = async (req, res) => {
    const [dbHealth, aiHealth] = await Promise.all([
        db.checkConnection(),
        getAiHealth(),
    ]);

    res.json({
        status: 'ok',
        service: 'nhap-mon-xu-ly-anh-express',
        postgresql: dbHealth,
        python_ai: aiHealth,
    });
};

const detectIngredients = async (req, res) => {
    const file = req.file;
    if (!file) {
        return res.status(400).json({
            status: 'error',
            error: 'Vui lòng gửi ảnh qua field multipart/form-data tên "file"',
        });
    }

    try {
        const aiData = await detectIngredientsViaAi(file, {
            conf: req.query.conf || req.body?.conf || 0.25,
            iou: req.query.iou || req.body?.iou || 0.45,
            preprocess: req.query.preprocess || req.body?.preprocess || 'true',
            save_steps: req.query.save_steps || req.body?.save_steps || 'true',
        });

        cleanupTempFile(file.path);

        const detectedLabels = Array.isArray(aiData?.detected_ingredients)
            ? aiData.detected_ingredients
            : [];

        const dbLookup = await resolveIngredientsFromDb(detectedLabels);
        const ingredientIds = dbLookup.ingredients
            .map((item) => item.ingredient_id)
            .filter((id) => Number.isInteger(id) && id > 0);

        const suggestedRecipes = dbLookup.db_connected
            ? await recommendRecipesByIngredientIds(ingredientIds, 10)
            : [];

        await logImageRecommendationIfPossible({
            userId: req.body?.user_id || req.query?.user_id,
            detectedLabels,
            ingredientIds,
            recipeIds: suggestedRecipes.map((r) => r.recipe_id),
        });

        const detections = (aiData?.detections || []).map((det) => {
            const matchedDb = dbLookup.ingredients.find((item) => {
                const nameLower = String(item.name || '').toLowerCase();
                const candidates = [det.label_vi, ...(det.db_names || [])].map((x) => String(x || '').toLowerCase());
                return candidates.includes(nameLower);
            });
            return {
                ...det,
                ingredient_id: matchedDb ? matchedDb.ingredient_id : null,
                db_name: matchedDb ? matchedDb.name : null,
            };
        });

        const jobId = aiData?.image_processing?.job_id;
        const proxiedArtifactUrls = rewriteArtifactUrls(
            jobId,
            aiData?.image_processing?.artifact_urls
        );

        res.json({
            status: 'success',
            model: aiData?.model || {},
            detected_ingredients: detectedLabels,
            ingredient_counts: aiData?.ingredient_counts || {},
            total_detections: aiData?.total_detections ?? detections.length,
            detections,
            ingredients: dbLookup.ingredients,
            db_connected: dbLookup.db_connected,
            suggested_recipes: suggestedRecipes,
            image_processing: {
                ...(aiData?.image_processing || {}),
                artifact_urls: proxiedArtifactUrls,
            },
        });
    } catch (error) {
        cleanupTempFile(file.path);
        const upstreamStatus = Number(error?.response?.status);
        const upstreamError = error?.response?.data?.error || error?.message || 'Lỗi gọi Python AI Service';
        const statusCode = upstreamStatus >= 400 && upstreamStatus < 600 ? upstreamStatus : 502;
        res.status(statusCode).json({
            status: 'error',
            error: upstreamError,
            source: 'python-ai',
        });
    }
};

const processImageSteps = async (req, res) => {
    const file = req.file;
    if (!file) {
        return res.status(400).json({
            status: 'error',
            error: 'Vui lòng gửi ảnh qua field "file"',
        });
    }

    try {
        const aiData = await processImageStepsViaAi(file);
        cleanupTempFile(file.path);

        res.json({
            ...aiData,
            artifact_urls: rewriteArtifactUrls(aiData?.job_id, aiData?.artifact_urls),
        });
    } catch (error) {
        cleanupTempFile(file.path);
        res.status(502).json({
            status: 'error',
            error: error?.response?.data?.error || error?.message || 'Không gọi được Python Image Processing Service',
        });
    }
};

const listIngredients = async (req, res) => {
    try {
        const data = await getAllActiveIngredients();
        res.json({
            status: 'success',
            db_connected: data.db_connected,
            total: data.ingredients.length,
            ingredients: data.ingredients,
        });
    } catch (error) {
        res.status(500).json({ status: 'error', error: error.message });
    }
};

const getAllIngredientsInternal = async (req, res) => {
    try {
        const data = await getAllActiveIngredients();
        res.json(data.ingredients.map((item) => item.name));
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
};

const recommendRecipes = async (req, res) => {
    try {
        const ids = req.body?.ingredientIds || req.body?.ingredient_ids || [];
        const recipes = await recommendRecipesByIngredientIds(ids, 20);
        res.json({
            status: 'success',
            total: recipes.length,
            recipes,
        });
    } catch (error) {
        res.status(500).json({ status: 'error', error: error.message });
    }
};

const proxyArtifact = async (req, res) => {
    try {
        const { jobId, filename } = req.params;
        const upstream = await fetchArtifactStream(jobId, filename);
        if (upstream.headers['content-type']) {
            res.setHeader('Content-Type', upstream.headers['content-type']);
        }
        upstream.data.pipe(res);
    } catch (error) {
        res.status(404).json({ status: 'error', error: 'Không tìm thấy ảnh kết quả' });
    }
};

module.exports = {
    getHealth,
    detectIngredients,
    processImageSteps,
    listIngredients,
    getAllIngredientsInternal,
    recommendRecipes,
    proxyArtifact,
};

'use strict';

const db = require('../config/db');
const { expandCandidateDbNames, loadCatalog, resolveCatalogClass } = require('./labelMapper');
const { normalizeSearchKey, normalizeViNfc } = require('../utils/textNormalize');

const matchRowToLabels = (row, candidateKeys) => {
    const rowNameKey = normalizeSearchKey(row.name);
    if (candidateKeys.has(rowNameKey)) {
        return true;
    }

    const keywords = String(row.keywords || '')
        .split(',')
        .map((kw) => normalizeSearchKey(kw))
        .filter(Boolean);

    return keywords.some((kw) => candidateKeys.has(kw));
};

/**
 * Truy vấn danh sách nguyên liệu ACTIVE trong PostgreSQL (DB.sql / Data.sql)
 * và đối chiếu với danh sách nhãn tiếng Việt mà AI phát hiện được.
 */
const resolveIngredientsFromDb = async (detectedLabels = []) => {
    const candidateNames = expandCandidateDbNames(detectedLabels);
    const candidateKeys = new Set(candidateNames.map((n) => normalizeSearchKey(n)).filter(Boolean));

    const dbStatus = await db.checkConnection();
    if (!dbStatus.connected) {
        const offlineRows = [];
        const seen = new Set();
        for (const label of detectedLabels) {
            const cls = resolveCatalogClass(label);
            const name = cls ? cls.name_vi : normalizeViNfc(label);
            if (!name || seen.has(name.toLowerCase())) continue;
            seen.add(name.toLowerCase());
            offlineRows.push({
                id: cls ? cls.id + 1 : null,
                ingredient_id: cls ? cls.id + 1 : null,
                name,
                type: cls ? cls.type : 'OTHER',
                source: 'offline_catalog',
            });
        }
        return {
            db_connected: false,
            db_reason: dbStatus.reason,
            ingredients: offlineRows,
        };
    }

    if (candidateKeys.size === 0) {
        return { db_connected: true, ingredients: [] };
    }

    const result = await db.query(
        `SELECT ingredient_id, name, type, image_url, is_common, keywords
         FROM ingredient
         WHERE COALESCE(status, 'ACTIVE') = 'ACTIVE'
         ORDER BY is_common DESC, ingredient_id ASC`
    );

    const matched = result.rows
        .filter((row) => matchRowToLabels(row, candidateKeys))
        .map((row) => ({
            id: Number(row.ingredient_id),
            ingredient_id: Number(row.ingredient_id),
            name: row.name,
            type: row.type,
            image_url: row.image_url || null,
            is_common: Boolean(row.is_common),
            source: 'postgresql',
        }));

    return {
        db_connected: true,
        ingredients: matched,
    };
};

/**
 * Gợi ý công thức nấu ăn APPROVED từ PostgreSQL dựa trên recipe_ingredient_map.
 */
const recommendRecipesByIngredientIds = async (ingredientIds = [], limit = 10) => {
    const normalizedIds = [...new Set(
        (ingredientIds || [])
            .map((id) => Number(id))
            .filter((id) => Number.isInteger(id) && id > 0)
    )];

    if (normalizedIds.length === 0) {
        return [];
    }

    const dbStatus = await db.checkConnection();
    if (!dbStatus.connected) {
        return [];
    }

    const queryText = `
        SELECT
            r.recipe_id,
            r.title,
            r.description,
            r.dish_type,
            r.image_url,
            r.total_calories,
            r.cooking_time,
            r.difficulty,
            COUNT(DISTINCT rim.ingredient_id)::int AS match_count,
            ARRAY_AGG(DISTINCT i.name) FILTER (WHERE i.ingredient_id = ANY($1::int[])) AS matched_ingredient_names
        FROM recipe r
        INNER JOIN recipe_ingredient_map rim ON r.recipe_id = rim.recipe_id
        INNER JOIN ingredient i ON i.ingredient_id = rim.ingredient_id
        WHERE rim.ingredient_id = ANY($1::int[])
          AND COALESCE(r.status, 'APPROVED') = 'APPROVED'
        GROUP BY
            r.recipe_id,
            r.title,
            r.description,
            r.dish_type,
            r.image_url,
            r.total_calories,
            r.cooking_time,
            r.difficulty
        ORDER BY match_count DESC, r.recipe_id ASC
        LIMIT $2
    `;

    const res = await db.query(queryText, [normalizedIds, limit]);
    return res.rows;
};

/**
 * Lưu lịch sử nhận diện ảnh vào bảng recommendation_log (input_type = 'IMAGE') nếu có user_id.
 */
const logImageRecommendationIfPossible = async ({ userId, detectedLabels, ingredientIds, recipeIds }) => {
    const uid = Number(userId);
    if (!Number.isInteger(uid) || uid <= 0) {
        return false;
    }

    const dbStatus = await db.checkConnection();
    if (!dbStatus.connected) {
        return false;
    }

    try {
        await db.query(
            `INSERT INTO recommendation_log (user_id, input_data, result, input_type)
             VALUES ($1, $2::json, $3::json, 'IMAGE')`,
            [
                uid,
                JSON.stringify({ detected_ingredients: detectedLabels, ingredient_ids: ingredientIds }),
                JSON.stringify({ recommended_recipe_ids: recipeIds }),
            ]
        );
        return true;
    } catch (error) {
        console.warn('⚠️ Không thể ghi recommendation_log:', error.message);
        return false;
    }
};

const getAllActiveIngredients = async () => {
    const dbStatus = await db.checkConnection();
    if (!dbStatus.connected) {
        const catalog = loadCatalog();
        return {
            db_connected: false,
            ingredients: (catalog.classes || []).map((c) => ({
                ingredient_id: c.id + 1,
                name: c.name_vi,
                type: c.type,
                is_common: true,
                keywords: (c.aliases || []).join(', '),
            })),
        };
    }

    const res = await db.query(
        `SELECT ingredient_id, name, type, image_url, is_common, keywords
         FROM ingredient
         WHERE COALESCE(status, 'ACTIVE') = 'ACTIVE'
         ORDER BY is_common DESC, ingredient_id ASC`
    );
    return {
        db_connected: true,
        ingredients: res.rows,
    };
};

module.exports = {
    resolveIngredientsFromDb,
    recommendRecipesByIngredientIds,
    logImageRecommendationIfPossible,
    getAllActiveIngredients,
};

'use strict';

const fs = require('fs');
const path = require('path');
const { normalizeViNfc, normalizeSearchKey } = require('../utils/textNormalize');

const CATALOG_PATH = path.resolve(__dirname, '../../../config/ingredients_vi.json');

let cachedCatalog = null;

const loadCatalog = () => {
    if (cachedCatalog) {
        return cachedCatalog;
    }

    const raw = fs.readFileSync(CATALOG_PATH, 'utf8');
    cachedCatalog = JSON.parse(raw);
    return cachedCatalog;
};

const buildLookupIndex = () => {
    const catalog = loadCatalog();
    const byKey = new Map();

    for (const cls of catalog.classes || []) {
        const candidates = [
            cls.name_vi,
            cls.slug,
            ...(cls.db_names || []),
            ...(cls.aliases || []),
        ];

        for (const candidate of candidates) {
            const key = normalizeSearchKey(candidate);
            if (key && !byKey.has(key)) {
                byKey.set(key, cls);
            }
        }
    }

    return byKey;
};

/**
 * Mở rộng danh sách tên nhãn tiếng Việt nhận diện được sang các tên ứng viên trong DB.sql/Data.sql
 * (ví dụ: "Thịt gà ức" -> ["Thịt gà ức", "Thịt gà", "Ức gà"]).
 */
const expandCandidateDbNames = (detectedLabels) => {
    const byKey = buildLookupIndex();
    const candidates = new Set();

    for (const rawLabel of detectedLabels || []) {
        const cleanLabel = normalizeViNfc(rawLabel);
        if (!cleanLabel) continue;

        candidates.add(cleanLabel);
        const key = normalizeSearchKey(cleanLabel);
        const meta = byKey.get(key);
        if (meta) {
            if (meta.name_vi) candidates.add(normalizeViNfc(meta.name_vi));
            for (const dbName of meta.db_names || []) {
                candidates.add(normalizeViNfc(dbName));
            }
        }
    }

    return [...candidates];
};

/**
 * Chuẩn hóa nhãn đầu ra thành thông tin danh mục tiếng Việt đầy đủ.
 */
const resolveCatalogClass = (label) => {
    const key = normalizeSearchKey(label);
    if (!key) return null;
    const byKey = buildLookupIndex();
    return byKey.get(key) || null;
};

module.exports = {
    CATALOG_PATH,
    loadCatalog,
    expandCandidateDbNames,
    resolveCatalogClass,
};

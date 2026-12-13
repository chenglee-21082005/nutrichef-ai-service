'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');

const {
    normalizeViNfc,
    normalizeSearchKey,
} = require('../backend-express/src/utils/textNormalize');
const {
    loadCatalog,
    expandCandidateDbNames,
    resolveCatalogClass,
} = require('../backend-express/src/services/labelMapper');

test('normalizeViNfc và normalizeSearchKey chuẩn hóa đúng tiếng Việt có dấu', () => {
    const decomposed = 'Ca\u0300 chua'; // NFD
    assert.equal(normalizeViNfc(decomposed), 'Cà chua');
    assert.equal(normalizeSearchKey('Đậu phụ'), 'dau phu');
    assert.equal(normalizeSearchKey('Thịt gà ức'), 'thit ga uc');
});

test('Danh mục ingredients_vi.json có đủ 72 lớp và ánh xạ đúng aliases -> tên DB', () => {
    const catalog = loadCatalog();
    assert.equal(catalog.classes.length, 72);

    const chickenCandidates = expandCandidateDbNames(['Thịt gà ức']);
    assert.ok(chickenCandidates.includes('Thịt gà ức'));
    assert.ok(chickenCandidates.includes('Thịt gà'));
    assert.ok(chickenCandidates.includes('Ức gà'));

    const cls = resolveCatalogClass('bông cải xanh');
    assert.ok(cls);
    assert.equal(cls.name_vi, 'Súp lơ');
    assert.ok(cls.db_names.includes('Súp lơ xanh'));

    const bellPepper = resolveCatalogClass('bell pepper');
    assert.ok(bellPepper);
    assert.equal(bellPepper.name_vi, 'Ớt chuông');

    const dragonFruit = resolveCatalogClass('dragon fruit');
    assert.ok(dragonFruit);
    assert.equal(dragonFruit.name_vi, 'Thanh long');
});

test('Các nhãn thuộc Data.sql trong ingredients_vi.json đều tồn tại trong Data.sql (và nhãn mở rộng tồn tại trong add_extended_ingredients.sql)', () => {
    const dataSqlPath = path.resolve(__dirname, '../../Data.sql');
    const extSqlPath = path.resolve(__dirname, '../sql/add_extended_ingredients.sql');
    const dataSql = fs.readFileSync(dataSqlPath, 'utf8').toLowerCase();
    const extSql = fs.readFileSync(extSqlPath, 'utf8').toLowerCase();
    const catalog = loadCatalog();

    for (const cls of catalog.classes) {
        const expectedLiteral = `'${cls.name_vi.toLowerCase()}'`;
        if (cls.in_data_sql === false) {
            assert.ok(
                extSql.includes(expectedLiteral),
                `Nhãn mở rộng "${cls.name_vi}" chưa tìm thấy trong sql/add_extended_ingredients.sql`
            );
        } else {
            assert.ok(
                dataSql.includes(expectedLiteral),
                `Nhãn "${cls.name_vi}" chưa tìm thấy trong Data.sql`
            );
        }
    }
});

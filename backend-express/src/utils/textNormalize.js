'use strict';

const normalizeViNfc = (value) => String(value || '')
    .normalize('NFC')
    .replace(/\s+/g, ' ')
    .trim();

const normalizeSearchKey = (value) => normalizeViNfc(value)
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/đ/g, 'd')
    .replace(/[^a-z0-9\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();

module.exports = {
    normalizeViNfc,
    normalizeSearchKey,
};

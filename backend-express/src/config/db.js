'use strict';

const { Pool } = require('pg');

const dbHost = String(process.env.DB_HOST || 'localhost').trim();
const dbPort = Number(process.env.DB_PORT || 5432);
const dbName = String(process.env.DB_NAME || '').trim();
const dbUser = String(process.env.DB_USER || '').trim();
const dbPassword = String(process.env.DB_PASSWORD || '').trim();

const isConfigured = Boolean(dbUser && dbName && dbPassword);

let pool = null;

if (isConfigured) {
    pool = new Pool({
        host: dbHost,
        port: dbPort,
        database: dbName,
        user: dbUser,
        password: dbPassword,
        client_encoding: 'UTF8',
        connectionTimeoutMillis: 3000,
    });

    pool.on('error', (err) => {
        console.error('⚠️ PostgreSQL idle client error:', err.message);
    });
}

const checkConnection = async () => {
    if (!pool) {
        return {
            connected: false,
            configured: false,
            reason: 'Chưa cấu hình DB_USER / DB_NAME / DB_PASSWORD trong .env',
        };
    }

    try {
        await pool.query('SELECT 1');
        return {
            connected: true,
            configured: true,
            host: dbHost,
            port: dbPort,
            database: dbName,
        };
    } catch (error) {
        return {
            connected: false,
            configured: true,
            reason: error.message,
        };
    }
};

const query = async (text, params = []) => {
    if (!pool) {
        throw new Error('PostgreSQL chưa được cấu hình');
    }
    return pool.query(text, params);
};

module.exports = {
    isConfigured,
    checkConnection,
    query,
};

/**
 * sqlite-vec 取数层。
 *
 * 为什么不用把向量读进内存：29799 块 × 1024 维是 117MB，加上 59MB 文本
 * 解析出来的对象，进程里要占一百七十多兆。放进 sqlite 之后进程只留页缓存，
 * KNN 交给 vec0 扩展在 C 里扫，实测比 JS 暴力扫还快一截（146ms → 100ms）。
 *
 * 库文件由 sbi/build_vec_db.mjs 全量重建（写 .tmp 再原子改名），这层只读。
 */
import fs from 'node:fs';
import { DatabaseSync } from 'node:sqlite';

function findExtension() {
  const candidates = [
    new URL('../node_modules/sqlite-vec-linux-arm64/vec0.so', import.meta.url).pathname,
    new URL('../node_modules/sqlite-vec/vec0.so', import.meta.url).pathname,
  ];
  for (const c of candidates) if (fs.existsSync(c)) return c;
  throw new Error(`找不到 vec0 扩展：${candidates.join(', ')}`);
}

/**
 * 打开一个可复用的库连接。库文件被重建（mtime 变了）时自动重连，
 * 这样每天 build_vec_db.mjs 跑完之后不用重启宿主。
 */
export function openVecStore({ dbPath, dim = 1024, logger } = {}) {
  if (!dbPath) throw new Error('dbPath 必填');
  const ext = findExtension();
  let db = null;
  let stamp = '';
  let cachedDim = dim;
  let cachedRows = 0;

  function currentStamp() {
    try {
      const st = fs.statSync(dbPath);
      return `${st.mtimeMs}:${st.size}`;
    } catch {
      return '';
    }
  }

  function ensure() {
    const now = currentStamp();
    if (!now) throw new Error(`语料库还没建好：${dbPath}（先跑 sbi/build_vec_db.mjs）`);
    if (db && stamp === now) return db;
    try { db?.close(); } catch (e) { logger?.warn?.(`sbi vec store 旧连接关闭失败：${e?.message || e}（${dbPath}）`); }
    const started = Date.now();
    db = new DatabaseSync(dbPath, { allowExtension: true, readOnly: true });
    db.loadExtension(ext);
    stamp = now;
    try {
      const rows = db.prepare('SELECT key, value FROM meta WHERE key IN (?, ?)').all('rows', 'dim');
      for (const r of rows) {
        if (r.key === 'rows') cachedRows = Number(r.value) || 0;
        if (r.key === 'dim') cachedDim = Number(r.value) || dim;
      }
    } catch {
      cachedRows = 0;
    }
    if (!cachedRows) {
      cachedRows = Number(db.prepare('SELECT max(id) AS m FROM chunks').get()?.m) || 0;
    }
    logger?.info?.(`sbi vec store opened: ${cachedRows} chunks × ${cachedDim} in ${Date.now() - started}ms`);
    return db;
  }

  const metaStmt = () => ensure().prepare('SELECT * FROM chunks WHERE id = ?');
  const knnStmt = () => ensure().prepare('SELECT rowid, distance FROM vec_items WHERE embedding MATCH ? AND k = ? ORDER BY distance');

  return {
    get ready() { currentStamp(); return Boolean(stamp); },
    get dim() { ensure(); return cachedDim; },
    get rows() { ensure(); return cachedRows; },

    /** 库文件时间戳，变了说明该重连了 */
    get stamp() { return currentStamp(); },

    /**
     * KNN 检索。query 是归一化后的 Float32Array。
     * limit 最多 4096（vec0 的 k 有上限），要过滤就多拿一些再在调用方筛。
     */
    search(query, limit) {
      const k = Math.max(1, Math.min(4096, Math.trunc(limit)));
      const q = new Uint8Array(query.buffer, query.byteOffset, query.byteLength);
      const rows = knnStmt().all(q, BigInt(k));
      return rows.map((r) => ({ id: Number(r.rowid), distance: Number(r.distance) }));
    },

    /** 取片段的整行（各插件的列不一样，调用方自己取需要的字段） */
    meta(id) {
      const r = metaStmt().get(BigInt(id));
      return r ? { ...r, offset: Number(r.off) || 0 } : null;
    },

    count() { ensure(); return cachedRows; },

    /** 通用只读查询（调用方自己保证 SQL 只读） */
    query(sql, ...params) { return ensure().prepare(sql).all(...params); },

    close() {
      try { db?.close(); } catch (e) { logger?.warn?.(`chatlog vec store 关闭失败：${e?.message || e}（${dbPath}）`); }
      db = null;
      stamp = '';
    },
  };
}

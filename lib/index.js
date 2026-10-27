/**
 * dsh-chatlog — 会话日志语义检索
 *
 * 跟 dsh-sbi 一个套路：chatdb/vectors.npy 只解析一次留在内存里，
 * 查询时一次远端 embedding + 一趟点积。索引文件变了（extract + build 重跑过）
 * 下次查询自动重载。
 *
 * 工具：
 *  - chat_recall(query, k?, chars?, origin?, session?, since?, before?)
 *      在过去的会话里找原话（主人说的 + 鱼鱼说的），带时间戳和会话 id
 *  - chat_index(action?)  status 看索引规模/是否落后；refresh 后台重建
 *
 * 索引由 ~/fatfish/sbi/{extract_sessions,build_chat_index}.py 建，
 * 一键重建走 sbi/chat_index.sh。
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import z from '@deepseek-ai/schemastery';
import { defineTool } from '@deepseek-ai/dsh-tools';

export const name = 'dsh-chatlog';
export const inject = ['tools'];

export const Config = z.object({
  apiUrl: z.string().default('http://work.cerallin.top:8080'),
  metaPath: z.string().default('~/fatfish/chatdb/chunks.jsonl'),
  vectorPath: z.string().default('~/fatfish/chatdb/vectors.npy'),
  indexScript: z.string().default('~/fatfish/sbi/chat_index.sh'),
  logPath: z.string().default('~/fatfish/logs/chat-index.log'),
  sessionsRoot: z.string().default('~/.dsh/sessions'),
  topK: z.number().step(1).min(1).max(20).default(5),
  textChars: z.number().step(1).min(80).default(700),
  timeoutMs: z.number().step(1).min(1000).default(30000),
});

const MAGIC = Buffer.from([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59]); // \x93NUMPY

function clamp(n, lo, hi, fallback) {
  const v = Number(n);
  if (!Number.isFinite(v)) return fallback;
  return Math.min(hi, Math.max(lo, Math.trunc(v)));
}

/** 解析 .npy（只支持 float32 little-endian 二维数组） */
function parseNpy(file) {
  const buf = fs.readFileSync(file);
  if (buf.length < 12 || !buf.subarray(0, 6).equals(MAGIC)) throw new Error(`${file} 不是 npy 文件`);
  const major = buf[6];
  let headerStart;
  let headerLen;
  if (major === 1) {
    headerLen = buf.readUInt16LE(8);
    headerStart = 10;
  } else {
    headerLen = buf.readUInt32LE(8);
    headerStart = 12;
  }
  const header = buf.toString('latin1', headerStart, headerStart + headerLen);
  const descr = /'descr':\s*'([^']+)'/.exec(header)?.[1];
  if (descr !== '<f4') throw new Error(`向量 dtype ${descr ?? '未知'} 不支持（需要 <f4）`);
  const shapeRaw = /'shape':\s*\(([^)]*)\)/.exec(header)?.[1] ?? '';
  const shape = shapeRaw.split(',').map((s) => s.trim()).filter(Boolean).map(Number);
  if (shape.length !== 2 || !shape.every((n) => Number.isFinite(n) && n > 0)) {
    throw new Error(`向量 shape 不是二维：(${shapeRaw})`);
  }
  const [rows, dim] = shape;
  const count = rows * dim;
  const dataStart = headerStart + headerLen;
  if (dataStart + count * 4 > buf.length) {
    throw new Error(`npy 数据不完整：需要 ${dataStart + count * 4} 字节，实际 ${buf.length}`);
  }
  const byteOffset = buf.byteOffset + dataStart;
  let vectors;
  if (byteOffset % 4 === 0) {
    vectors = new Float32Array(buf.buffer, byteOffset, count);
  } else {
    const copy = Buffer.allocUnsafe(count * 4);
    buf.copy(copy, 0, dataStart, dataStart + count * 4);
    vectors = new Float32Array(copy.buffer, copy.byteOffset, count);
  }
  return { vectors, rows, dim };
}

function loadMetas(file) {
  const metas = [];
  const text = fs.readFileSync(file, 'utf8');
  for (const line of text.split('\n')) {
    if (!line.trim()) continue;
    try {
      const row = JSON.parse(line);
      metas.push({
        pid: String(row.pid ?? ''),
        session: String(row.session ?? ''),
        origin: String(row.origin ?? 'user'),
        label: String(row.label ?? ''),
        cwd: String(row.cwd ?? ''),
        ts: Number(row.ts ?? 0),
        text: String(row.text ?? ''),
      });
    } catch {
      /* 半行跳过 */
    }
  }
  return metas;
}

function normsOf(vectors, rows, dim) {
  const norms = new Float32Array(rows);
  for (let r = 0; r < rows; r += 1) {
    const base = r * dim;
    let s = 0;
    for (let i = 0; i < dim; i += 1) s += vectors[base + i] * vectors[base + i];
    norms[r] = Math.sqrt(s) || 1;
  }
  return norms;
}

function topK(vectors, norms, dim, qv, qnorm, k, accept) {
  const best = [];
  let scanned = 0;
  for (let r = 0; r < norms.length; r += 1) {
    if (accept && !accept(r)) continue;
    scanned += 1;
    const base = r * dim;
    let score = 0;
    for (let i = 0; i < dim; i += 1) score += vectors[base + i] * qv[i];
    score /= norms[r] * qnorm;
    if (best.length < k) {
      best.push([r, score]);
      best.sort((a, b) => b[1] - a[1]);
    } else if (score > best[best.length - 1][1]) {
      best[best.length - 1] = [r, score];
      best.sort((a, b) => b[1] - a[1]);
    }
  }
  return { hits: best, scanned };
}

async function embedOne(apiUrl, text, timeoutMs) {
  const url = `${apiUrl.replace(/\/+$/, '')}/embed`;
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ inputs: [text] }),
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!res.ok) throw new Error(`embedding 服务返回 HTTP ${res.status}`);
  const data = await res.json();
  const vec = data?.embeddings?.[0];
  if (!Array.isArray(vec) || vec.length === 0) throw new Error('embedding 服务返回空向量');
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i += 1) out[i] = vec[i];
  return out;
}

function dayStart(str) {
  const t = Date.parse(`${str}T00:00:00`);
  return Number.isFinite(t) ? t : null;
}

function fmt(ts) {
  if (!ts) return '?';
  const d = new Date(ts);
  const p = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}

function newestSessionMtime(root) {
  let newest = 0;
  const stack = [root];
  while (stack.length) {
    const cur = stack.pop();
    let entries;
    try {
      entries = fs.readdirSync(cur, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const ent of entries) {
      const full = path.join(cur, ent.name);
      if (ent.isDirectory()) {
        stack.push(full);
      } else if (ent.name === 'session.v4.jsonl.zstd') {
        try {
          const m = fs.statSync(full).mtimeMs;
          if (m > newest) newest = m;
        } catch {
          /* ignore */
        }
      }
    }
  }
  return newest;
}

export function apply(ctx, config) {
  const cfg = { ...config };
  const logger = ctx.logger ?? console;

  let index = null;
  let refreshing = false;

  function indexKey() {
    try {
      const m = fs.statSync(cfg.metaPath);
      const v = fs.statSync(cfg.vectorPath);
      return `${m.mtimeMs}:${m.size}:${v.mtimeMs}:${v.size}`;
    } catch (error) {
      throw new Error(`会话索引还没建好（${error?.message || error}）`);
    }
  }

  function loadIndex() {
    const key = indexKey();
    if (index && index.key === key) return index;
    const started = Date.now();
    const { vectors, rows, dim } = parseNpy(cfg.vectorPath);
    const metas = loadMetas(cfg.metaPath);
    const usable = Math.min(rows, metas.length);
    index = {
      vectors,
      key,
      rows: usable,
      dim,
      metas,
      norms: normsOf(vectors, usable, dim),
      loadMs: Date.now() - started,
    };
    logger.info?.(`chatlog index loaded: ${usable} chunks × ${dim} in ${index.loadMs}ms`);
    return index;
  }

  async function doSearch(args) {
    const query = String(args.query ?? '').trim();
    if (!query) throw new Error('query 不能为空');
    const k = clamp(args.k, 1, 20, cfg.topK);
    const chars = clamp(args.chars, 80, 6000, cfg.textChars);
    const wantOrigin = typeof args.origin === 'string' && args.origin.trim() ? args.origin.trim() : null;
    const wantSession = typeof args.session === 'string' && args.session.trim() ? args.session.trim() : null;
    const since = args.since ? dayStart(String(args.since)) : null;
    const beforeDay = args.before ? dayStart(String(args.before)) : null;
    const before = beforeDay != null ? beforeDay + 86_400_000 : null;

    const idx = loadIndex();
    const qv = await embedOne(cfg.apiUrl, query, cfg.timeoutMs);
    if (qv.length !== idx.dim) {
      throw new Error(`查询向量维度 ${qv.length} 与索引 ${idx.dim} 不一致，索引可能换了 embedding 模型`);
    }
    let qnorm = 0;
    for (let i = 0; i < qv.length; i += 1) qnorm += qv[i] * qv[i];
    qnorm = Math.sqrt(qnorm) || 1;

    const needFilter = Boolean(wantOrigin || wantSession || since != null || before != null);
    const accept = needFilter
      ? (r) => {
          const m = idx.metas[r] ?? {};
          if (wantOrigin && m.origin !== wantOrigin) return false;
          if (wantSession && !(m.session ?? '').startsWith(wantSession)) return false;
          if (since != null && (m.ts || 0) < since) return false;
          if (before != null && (m.ts || 0) >= before) return false;
          return true;
        }
      : null;

    const { hits, scanned } = topK(idx.vectors, idx.norms, idx.dim, qv, qnorm, k, accept);
    return {
      query,
      k,
      scanned,
      total: idx.rows,
      hits: hits.map(([row, score]) => {
        const m = idx.metas[row] ?? { pid: '', session: '', origin: 'user', label: '', ts: 0, text: '' };
        return {
          score: Math.round(score * 1000) / 1000,
          when: fmt(m.ts),
          session: (m.session ?? '').slice(0, 8),
          origin: m.origin,
          label: m.label,
          text: m.text.length > chars ? `${m.text.slice(0, chars)}…` : m.text,
        };
      }),
    };
  }

  function renderSearch(value) {
    if (!value.hits.length) return `没有命中（扫了 ${value.scanned} 块）`;
    const lines = [`「${value.query}」命中 ${value.hits.length} 段（扫 ${value.scanned}/${value.total} 块）`];
    for (const hit of value.hits) {
      lines.push('');
      lines.push(`[${hit.score.toFixed(3)}] ${hit.when} · ${hit.origin} · ${hit.session}${hit.label ? ` · ${hit.label}` : ''}`);
      lines.push(hit.text);
    }
    return lines.join('\n');
  }

  function indexStatus() {
    let metaTime = 0;
    try {
      metaTime = fs.statSync(cfg.metaPath).mtimeMs;
    } catch {
      metaTime = 0;
    }
    const newest = newestSessionMtime(cfg.sessionsRoot);
    let chunks = 0;
    let sessions;
    try {
      chunks = loadIndex().rows;
      sessions = new Set(index.metas.slice(0, index.rows).map((m) => m.session)).size;
    } catch {
      chunks = 0;
      sessions = 0;
    }
    return {
      chunks,
      sessions,
      indexAgeMinutes: Math.round((Date.now() - metaTime) / 60000),
      staleMinutes: newest ? Math.round((newest - metaTime) / 60000) : 0,
      refreshing,
      metaPath: cfg.metaPath,
    };
  }

  function startRefresh() {
    if (refreshing) return false;
    refreshing = true;
    try {
      fs.mkdirSync(path.dirname(cfg.logPath), { recursive: true });
      const out = fs.openSync(cfg.logPath, 'a');
      const child = spawn('bash', [cfg.indexScript], {
        detached: true,
        stdio: ['ignore', out, out],
      });
      child.on('exit', () => {
        refreshing = false;
      });
      child.on('error', () => {
        refreshing = false;
      });
      child.unref();
      return true;
    } catch (error) {
      refreshing = false;
      throw error;
    }
  }

  ctx.tools.register(
    defineTool({
      name: 'chat_recall',
      description:
        'Semantic recall over past conversation logs (user + assistant utterances only, tool calls stripped) indexed from ~/.dsh/sessions into ~/fatfish/chatdb. Use when the user refers to something discussed before, or when you need the exact wording of an earlier decision.',
      parameters: {
        query: { type: 'string', required: true, description: 'What to look for, in natural language.' },
        k: { type: 'number', description: 'How many chunks to return (1-20, default from config).' },
        chars: { type: 'number', description: 'Max characters per chunk (default from config).' },
        origin: { type: 'string', enum: ['user', 'subagent'], description: 'user = main sessions, subagent = delegated child sessions.' },
        session: { type: 'string', description: 'Restrict to one session id (prefix ok).' },
        since: { type: 'string', description: 'Only chunks on/after this date, YYYY-MM-DD.' },
        before: { type: 'string', description: 'Only chunks on/before this date, YYYY-MM-DD.' },
      },
      output: {
        schema: {
          type: 'object',
          additionalProperties: false,
          properties: {
            query: { type: 'string', required: true },
            k: { type: 'number', required: true },
            scanned: { type: 'number', required: true },
            total: { type: 'number', required: true },
            hits: {
              type: 'array',
              required: true,
              items: {
                type: 'object',
                additionalProperties: false,
                properties: {
                  score: { type: 'number', required: true },
                  when: { type: 'string', required: true },
                  session: { type: 'string', required: true },
                  origin: { type: 'string', required: true },
                  label: { type: 'string', required: true },
                  text: { type: 'string', required: true },
                },
              },
            },
          },
        },
        render: (_args, value) => [{ type: 'text', text: renderSearch(value) }],
      },
      async execute(args) {
        return doSearch(args);
      },
    }),
  );

  ctx.tools.register(
    defineTool({
      name: 'chat_index',
      description:
        'Session-log vector index status or rebuild. status shows chunk/session counts and how far behind new sessions are; refresh rebuilds in the background (extract + embed, a few minutes).',
      parameters: {
        action: { type: 'string', enum: ['status', 'refresh'], description: 'status (default) or refresh.' },
      },
      output: {
        schema: {
          type: 'object',
          additionalProperties: false,
          properties: {
            action: { type: 'string', required: true },
            chunks: { type: 'number', required: true },
            sessions: { type: 'number', required: true },
            indexAgeMinutes: { type: 'number', required: true },
            staleMinutes: { type: 'number', required: true },
            refreshing: { type: 'boolean', required: true },
            metaPath: { type: 'string', required: true },
            note: { type: 'string' },
          },
        },
        render: (args, value) => {
          const head = value.action === 'refresh'
            ? (value.note || '已开始后台重建')
            : `索引：${value.chunks} 块 / ${value.sessions} 个会话`;
          const tail = value.action === 'refresh'
            ? ''
            : `\n最后建构 ${value.indexAgeMinutes} 分钟前${value.staleMinutes > 5 ? `，有会话比索引新 ${value.staleMinutes} 分钟` : '，是最新的'}`;
          return [{ type: 'text', text: `${head}${tail}` }];
        },
      },
      async execute(args) {
        const action = args.action === 'refresh' ? 'refresh' : 'status';
        const state = indexStatus();
        if (action === 'refresh') {
          const started = startRefresh();
          return {
            action,
            ...state,
            refreshing: refreshing,
            note: started ? `后台重建已启动，日志 ${cfg.logPath}` : '已经有一个重建在跑',
          };
        }
        return { action, ...state };
      },
    }),
  );

  // 启动时提醒一次索引落后多少（不自动重建，避免开机就抢 CPU）
  try {
    const st = indexStatus();
    if (st.staleMinutes > 60) {
      logger.info?.(`chatlog index is ${st.staleMinutes} min behind newest session; run chat_index refresh when convenient`);
    }
  } catch (error) {
    logger.warn?.(`chatlog index not ready: ${error?.message || error}`);
  }
}

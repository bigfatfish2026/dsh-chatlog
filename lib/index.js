/**
 * dsh-chatlog — 会话日志语义检索
 *
 * 检索方式和 dsh-sbi 一个套路：向量在 chatdb/chat.db 里，进程里只留连接，
 * 查询时一次远端 embedding + 一趟点积。索引文件变了（extract + build 重跑过）
 * 下次查询自动重载。
 *
 * 工具：
 *  - chat_recall(query, k?, chars?, origin?, session?, since?, before?)
 *      在过去的会话里找原话（主人说的 + 鱼鱼说的），带时间戳和会话 id
 *  - chat_index(action?)  status 看索引规模/是否落后；refresh 后台重建
 *
 * 索引由本插件 scripts/{extract_sessions,build_chat_index}.py 建，
 * 一键重建走本插件 scripts/chat_index.sh。
 */
import fs from 'node:fs';
import path from 'node:path';
import { homedir } from 'node:os';
import { spawn } from 'node:child_process';
import z from '@deepseek-ai/schemastery';
import { defineTool } from '@deepseek-ai/dsh-tools';
import { openVecStore } from './vecstore.js';

export const name = 'dsh-chatlog';
export const inject = ['tools'];

/**
 * 会话日志根目录的唯一来源。宿主暂无会话接口（等 session/reader，见 docs），
 * chat 索引只能直读盘；将来接上了就换成 ctx.get('sessions')，这个常量随之删掉。
 */
const DEFAULT_SESSIONS_ROOT = process.env.DSH_SESSIONS_DIR || path.join(homedir(), '.dsh', 'sessions');

/** 配置里的 `~` 只按当前用户展开；fs / spawn 都不认波浪号。 */
function expandHome(value) {
  return value.replace(/^~(?=$|\/)/, homedir());
}

export const Config = z.object({
  apiUrl: z.string().default('http://work.cerallin.top:8080'),
  dbPath: z.string().default(path.join(homedir(), 'fatfish', 'chatdb', 'chat.db')),
  indexScript: z.string().default(path.join(homedir(), 'fatfish', 'plugins', 'dsh-chatlog', 'scripts', 'chat_index.sh')),
  logPath: z.string().default(path.join(homedir(), 'fatfish', 'logs', 'chat-index.log')),
  sessionsRoot: z.string().default(DEFAULT_SESSIONS_ROOT),
  topK: z.number().step(1).min(1).max(20).default(5),
  textChars: z.number().step(1).min(80).default(700),
  timeoutMs: z.number().step(1).min(1000).default(30000),
});


function clamp(n, lo, hi, fallback) {
  const v = Number(n);
  if (!Number.isFinite(v)) return fallback;
  return Math.min(hi, Math.max(lo, Math.trunc(v)));
}

/** 解析 .npy（只支持 float32 little-endian 二维数组） */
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
  const cfg = {
    ...config,
    dbPath: expandHome(config.dbPath),
    indexScript: expandHome(config.indexScript),
    logPath: expandHome(config.logPath),
    sessionsRoot: expandHome(config.sessionsRoot),
  };
  const logger = ctx.logger ?? console;

  let refreshing = false;

  // 只留一个 sqlite 连接，向量不进进程堆
  const store = openVecStore({ dbPath: cfg.dbPath, dim: 1024, logger });
  // 句柄归插件 fiber 所有：卸载或热重载换 fiber 时交还，否则每 apply 一次就多挂一组 fd
  // 到 chat.db（db + wal + shm）。释放照本仓现有写法，走 ctx.effect 的清理函数。
  ctx.effect(() => () => {
    const opened = store.ready;
    store.close();
    if (opened) logger.info?.(`chatlog vec store closed（${cfg.dbPath}）`);
  }, 'dsh-chatlog.vec-store');
  function getStore() {
    if (!store.rows) throw new Error(`会话索引还没建好：${cfg.dbPath}（跑一遍本插件 scripts/chat_index.sh）`);
    return store;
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

    const db = getStore();
    const qv = await embedOne(cfg.apiUrl, query, cfg.timeoutMs);
    if (qv.length !== db.dim) {
      throw new Error(`查询向量维度 ${qv.length} 与库 ${db.dim} 不一致，索引可能换了 embedding 模型`);
    }

    const needFilter = Boolean(wantOrigin || wantSession || since != null || before != null);
    const accept = needFilter
      ? (m) => {
          if (wantOrigin && m.origin !== wantOrigin) return false;
          if (wantSession && !(m.session ?? '').startsWith(wantSession)) return false;
          if (since != null && (m.ts || 0) < since) return false;
          if (before != null && (m.ts || 0) >= before) return false;
          return true;
        }
      : null;

    // 有过滤条件就多取候选，筛完再截到 k
    const pool = needFilter ? Math.min(2048, Math.max(200, k * 50)) : k;
    const rawHits = db.search(qv, pool);
    const hits = [];
    for (const h of rawHits) {
      const m = db.meta(h.id);
      if (!m) continue;
      if (accept && !accept(m)) continue;
      hits.push([m, 1 - h.distance]);
      if (hits.length >= k) break;
    }
    return {
      query,
      k,
      scanned: rawHits.length,
      total: db.rows,
      hits: hits.map(([m, score]) => {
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
    const lines = [`「${value.query}」命中 ${value.hits.length} 段（库里 ${value.total} 块，取了 ${value.scanned} 个候选）`];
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
      metaTime = fs.statSync(cfg.dbPath).mtimeMs;
    } catch {
      metaTime = 0;
    }
    const newest = newestSessionMtime(cfg.sessionsRoot);
    let chunks = 0;
    let sessions = 0;
    try {
      chunks = getStore().rows;
      sessions = Number(store.query('SELECT count(distinct session) AS n FROM chunks')[0]?.n ?? 0) || 0;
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
      dbPath: cfg.dbPath,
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
            metaPath: { type: 'string' },
            dbPath: { type: 'string', required: true },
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

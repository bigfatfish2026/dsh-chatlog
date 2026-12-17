#!/usr/bin/env python3
"""给会话日志建向量索引，直接写 chatdb/chat.db（sqlite-vec），跟跑团库分开互不干扰。

2026-10-31 改造：不再产出 vectors.npy / chunks.jsonl，也不再维护 embed_cache.npz——
旧库里按 hash 直接复用向量，只把新的块送去 embedding 服务。每晚全量重建一遍
（922 条，不到一秒），顺手把失效块也清掉。

用法：
  ./extract_sessions.py            # 先切块 → chatdb/chunks_raw.jsonl
  ./build_chat_index.py            # 再打向量 → chatdb/chat.db
  ./build_chat_index.py --batch 16 --full   # 不复用旧库向量，全部重嵌
"""
import argparse
import json
import os
import sqlite3
import struct
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.expanduser("~/fatfish")
SBI = os.path.join(ROOT, "sbi")
CD = os.environ.get('CHATDB_DIR') or os.path.join(ROOT, 'chatdb')
DB = os.path.join(CD, "chat.db")
VEC_SO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "node_modules/sqlite-vec-linux-arm64/vec0.so")
# 占位地址：按需替换成本地 embedding 服务，或用 EMBED_API 环境变量覆盖
API = os.environ.get('EMBED_API') or "https://api.example.com/embed"
JOB = "会话索引"
DIM = 1024


def say(msg):
    # progress.sh 2026-11-01 挪进了 attic/，有的地方干脆没有；
    # 有就用，没有就写标准输出（timer 的 StandardOutput 追加进 chat-index.log），
    # 别静默：2026-12-18 补索引那次整整六十分钟一句日志都没有，进度只能拿 ss 数连接猜。
    script = os.path.join(ROOT, "progress.sh")
    if not os.path.exists(script):
        print(msg, flush=True)
        return
    try:
        subprocess.run(["bash", script, JOB, msg], timeout=20, check=False)
    except (OSError, subprocess.SubprocessError):
        pass


def embed(texts, retries=3):
    body = json.dumps({"inputs": texts}).encode()
    req = urllib.request.Request(API, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode())["embeddings"]


def load_old_vectors(conn):
    """旧库里的 hash → 向量，代替原来的 npz 缓存"""
    out = {}
    try:
        rows = conn.execute(
            "SELECT c.hash, v.embedding FROM chunks c JOIN vec_items v ON v.rowid = c.id"
            " WHERE c.hash IS NOT NULL AND c.hash != ''"
        ).fetchall()
    except sqlite3.Error:
        return out
    for h, blob in rows:
        if blob and len(blob) == DIM * 4:
            out[h] = struct.unpack(f"{DIM}f", blob)
    return out


def make_db(path):
    if os.path.exists(path):
        os.remove(path)
    conn = sqlite3.connect(path, timeout=60)
    conn.enable_load_extension(True)
    conn.load_extension(VEC_SO)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=OFF")
    conn.executescript(
        f"CREATE VIRTUAL TABLE vec_items USING vec0(embedding float[{DIM}] distance_metric=cosine);"
        "CREATE TABLE chunks(id INTEGER PRIMARY KEY, session TEXT, origin TEXT, label TEXT,"
        " cwd TEXT, ts INTEGER, chars INTEGER, text TEXT, hash TEXT);"
        "CREATE INDEX chunks_hash ON chunks(hash);"
        "CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);"
    )
    return conn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(CD, "chunks_raw.jsonl"))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--full", action="store_true", help="忽略旧库向量，全部重嵌")
    args = ap.parse_args()

    if not os.path.exists(VEC_SO):
        sys.exit(f"找不到 sqlite-vec 扩展：{VEC_SO}（先在 dsh-chatlog 里 npm i）")

    rows = [json.loads(l) for l in open(args.src, encoding="utf-8") if l.strip()]
    if not rows:
        sys.exit(f"{args.src} 是空的，先跑 extract_sessions.py")

    cache = {}
    if not args.full and os.path.exists(DB):
        old = sqlite3.connect(DB, timeout=30)
        old.enable_load_extension(True)
        old.load_extension(VEC_SO)
        cache = load_old_vectors(old)
        old.close()

    reuse = sum(1 for r in rows if r["hash"] in cache)
    todo = [(i, r) for i, r in enumerate(rows) if r["hash"] not in cache]
    say(f"共 {len(rows)} 块：复用 {reuse} 块，新嵌 {len(todo)} 块")
    t0 = time.time()

    vecs = [None] * len(rows)
    for i, r in enumerate(rows):
        if r["hash"] in cache:
            vecs[i] = cache[r["hash"]]

    done = 0
    for start in range(0, len(todo), args.batch):
        batch = todo[start:start + args.batch]
        texts = [r["text"] for _, r in batch]
        for attempt in range(3):
            try:
                got = embed(texts)
                break
            except Exception as e:  # noqa: BLE001
                say(f"第 {start//args.batch+1} 批失败（{type(e).__name__}），重试 {attempt+1}/3")
                time.sleep(5)
        else:
            sys.exit(f"第 {start//args.batch+1} 批三次都失败，中止（没动库）")
        for (idx, _r), v in zip(batch, got):
            vecs[idx] = tuple(v)
        done += len(batch)
        if (start // args.batch) % 5 == 0:
            say(f"{done}/{len(todo)} 块新嵌｜已用 {(time.time()-t0)/60:.1f} 分钟")

    # 先建在 .tmp 上，整份写完再换上去：插件按 db 的 mtime+size 自动重连
    tmp = f"{DB}.tmp"
    for f in (tmp, f"{tmp}-wal", f"{tmp}-shm"):
        if os.path.exists(f):
            os.remove(f)
    conn = make_db(tmp)
    cur = conn.cursor()
    for i, r in enumerate(rows, 1):
        v = vecs[i - 1]
        if v is None:
            continue
        cur.execute("INSERT INTO vec_items(rowid, embedding) VALUES (?, ?)",
                    (i, struct.pack(f"{DIM}f", *v)))
        cur.execute(
            "INSERT INTO chunks(id, session, origin, label, cwd, ts, chars, text, hash)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (i, r.get("session", ""), r.get("origin", "user"), r.get("label", ""),
             r.get("cwd", ""), r.get("ts", 0), r.get("chars", 0), r.get("text", ""), r.get("hash", "")),
        )
    conn.executemany("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", [
        ("rows", str(len(rows))),
        ("dim", str(DIM)),
        ("builtAt", time.strftime("%Y-%m-%dT%H:%M:%S")),
    ])
    conn.commit()
    conn.close()
    os.replace(tmp, DB)

    say(f"完成：{len(rows)} 块（复用 {reuse}，新嵌 {len(todo)}），用时 {(time.time()-t0)/60:.1f} 分钟")
    print(f"saved chatdb/chat.db rows={len(rows)} reuse={reuse} embed={len(todo)}")


if __name__ == "__main__":
    main()

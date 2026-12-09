#!/usr/bin/env python3
"""把 DSH 会话日志（session.v4.jsonl.zstd）拆成「可检索的对话片段」。

只保留人说的话和鱼鱼说的话，工具调用/结果、系统提示、运行时上下文全部丢掉。

用法：
  ./extract_sessions.py                 # 默认 ~/.dsh/sessions → ~/fatfish/chatdb/chunks_raw.jsonl
  ./extract_sessions.py --stats         # 只看统计，不写文件
  ./extract_sessions.py --root /path    # 换目录
  DSH_SESSIONS_DIR=/path ./extract_sessions.py   # 环境变量也能换，优先级低于 --root

为什么还在直读：宿主暂无会话接口（等 session/reader，见 docs），
只能自己拼 DSH 会话日志的路径；接口到了就把 DEFAULT_ROOT 换成 ctx 传进来的内容。
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.environ.get('CHATDB_DIR') or os.path.expanduser('~/fatfish/chatdb')
DEFAULT_ROOT = os.path.expanduser(os.environ.get("DSH_SESSIONS_DIR") or "~/.dsh/sessions")

# 这些开头的「用户消息」是系统灌进来的，不是主人说话
NOISE_PREFIXES = (
    "Current runtime context",
    "<system-reminder>",
    "This is an automatically generated checkpoint",
    "The available skill catalog changed",
    "Background job",
)


def read_zstd(path):
    proc = subprocess.run(["zstd", "-dc", "--", path], capture_output=True)
    if proc.returncode != 0:
        return None
    return proc.stdout.decode("utf-8", "replace")


def text_of(content):
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    out = []
    for part in content:
        if isinstance(part, dict) and part.get("type") == "text":
            out.append(part.get("text") or "")
    return "\n".join(out)


def clean_user(text):
    t = text.strip()
    if not t:
        return ""
    for p in NOISE_PREFIXES:
        if t.startswith(p):
            return ""
    return t


def parse_session(path):
    raw = read_zstd(path)
    if raw is None:
        return None
    meta = {"file": os.path.relpath(path, DEFAULT_ROOT)}
    turns = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        et = ev.get("type")
        if et == "session":
            meta.update({
                "id": ev.get("id"),
                "origin": ev.get("origin") or "user",
                "depth": ev.get("delegationDepth") or 0,
                "cwd": ev.get("cwd"),
                "created_at": ev.get("createdAt"),
                "parent": ev.get("parentSession"),
            })
        elif et == "subagent/descriptor":
            d = ev.get("data") or {}
            meta["label"] = d.get("label") or meta.get("label")
        elif et == "user/message":
            d = ev.get("data") or {}
            txt = clean_user(text_of(d.get("content")))
            if txt:
                turns.append({"role": "user", "text": txt, "ts": ev.get("time")})
        elif et == "assistant/message":
            msg = (ev.get("data") or {}).get("message") or {}
            txt = text_of(msg.get("content")).strip()
            if txt:
                turns.append({"role": "assistant", "text": txt, "ts": ev.get("time")})
    if not turns:
        return None
    meta["turns"] = len(turns)
    return meta, turns


def chunk_turns(meta, turns, min_chars=350, max_chars=900):
    """把连续对话打包成 350-900 字的块，块内保留说话人。"""
    chunks, buf, size, first_ts, roles = [], [], 0, None, set()

    def flush():
        nonlocal buf, size, first_ts, roles
        if buf and size >= 40:
            body = "\n".join(buf).strip()
            chunks.append({
                "session": meta.get("id"),
                "origin": meta.get("origin") or "user",
                "label": meta.get("label") or "",
                "cwd": meta.get("cwd") or "",
                "ts": first_ts,
                "chars": len(body),
                "text": body,
                "hash": hashlib.sha1(body.encode("utf-8")).hexdigest()[:16],
            })
        buf, size, first_ts, roles = [], 0, None, set()

    for t in turns:
        who = "主人" if t["role"] == "user" else "鱼鱼"
        piece = f"{who}：{t['text']}"
        if len(piece) > max_chars:      # 超长单条，硬切
            for i in range(0, len(piece), max_chars):
                buf.append(f"{who}：{piece[i:i + max_chars]}" if i == 0 else f"（续）{piece[i:i + max_chars]}")
                size += len(buf[-1])
                if size >= min_chars:
                    flush()
            continue
        if size + len(piece) + 1 > max_chars and size >= min_chars:
            flush()
        if not buf:
            first_ts = t["ts"]
        buf.append(piece)
        size += len(piece) + 1
        roles.add(who)
    flush()
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "chunks_raw.jsonl"))
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.root, "**", "session.v4.jsonl.zstd"), recursive=True))
    print(f"会话文件 {len(files)} 个", file=sys.stderr)

    all_chunks, n_turns, n_chars, seen = [], 0, 0, set()
    ok = bad = 0
    t0 = time.time()
    for i, f in enumerate(files, 1):
        try:
            parsed = parse_session(f)
        except Exception as e:
            print(f"跳过错文件 {f}: {e}", file=sys.stderr)
            bad += 1
            continue
        if not parsed:
            bad += 1
            continue
        meta, turns = parsed
        ok += 1
        n_turns += len(turns)
        n_chars += sum(len(t["text"]) for t in turns)
        for ch in chunk_turns(meta, turns):
            if ch["hash"] in seen:      # 同内容（fork 出来的会话）只留一份
                continue
            seen.add(ch["hash"])
            all_chunks.append(ch)
        if i % 25 == 0:
            print(f"  {i}/{len(files)} … {len(all_chunks)} 块", file=sys.stderr)

    print(f"可用会话 {ok}，跳过 {bad}；消息 {n_turns} 条，正文 {n_chars/10000:.1f} 万字", file=sys.stderr)
    print(f"切出 {len(all_chunks)} 块，中位 {sorted(c['chars'] for c in all_chunks)[len(all_chunks)//2] if all_chunks else 0} 字，"
          f"耗时 {time.time()-t0:.1f}s", file=sys.stderr)

    if args.stats:
        return
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for c in all_chunks:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"写入 {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()

#!/bin/bash
# 重建会话索引：切块 → 嵌入 → 直接写 chatdb/chat.db，给定时任务用
set -e
cd "$(dirname "$0")"
export CHATDB_DIR="${CHATDB_DIR:-$HOME/fatfish/chatdb}"
# 2026-12-18 t-mxs4j4kv-bhkt：embedding 地址回落本机。不写就用 build_chat_index.py:30 的占位
# api.example.com，索引整轮死在第一批、查询也直接抛错（没有关键词兜底）。systemd timer 的
# ExecStart 与插件 chat_index 工具的 spawn 都走这条脚本，所以只在这里补一处，两条路都吃；
# 要换服务用 EMBED_API=... 覆盖，别改这行。地址只到 /embed，dim 1024 在 py 侧写死。
export EMBED_API="${EMBED_API:-http://localhost:8080/embed}"
./extract_sessions.py
./build_chat_index.py

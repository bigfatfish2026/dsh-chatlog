#!/bin/bash
# 重建会话索引：切块 → 嵌入 → 直接写 chatdb/chat.db，给定时任务用
set -e
cd "$(dirname "$0")"
export CHATDB_DIR="${CHATDB_DIR:-$HOME/fatfish/chatdb}"
# 2026-12-18 t-mxs4j4kv-bhkt：embedding 地址回落本机。不写就用 build_chat_index.py:30 的占位
# api.example.com，索引整轮死在第一批、查询也直接抛错（没有关键词兜底）。这里只放 localhost：
# 公开仓不放部署机地址（AGENTS.md 公开仓审查 ①），真地址由部署侧注入——
# systemd timer 在 chat-index.service 写 Environment=EMBED_API=…，宿主进程在 dsh-qqbot.service
# 写同一行（插件 chat_index 的 spawn 继承宿主环境），手动跑时自己 export。
# 地址只到 /embed，dim 1024 在 py 侧写死。
export EMBED_API="${EMBED_API:-http://localhost:8080/embed}"
./extract_sessions.py
./build_chat_index.py

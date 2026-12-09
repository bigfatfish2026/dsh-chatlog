#!/bin/bash
# 重建会话索引：切块 → 嵌入 → 直接写 chatdb/chat.db，给定时任务用
set -e
cd "$(dirname "$0")"
export CHATDB_DIR="${CHATDB_DIR:-$HOME/fatfish/chatdb}"
./extract_sessions.py
./build_chat_index.py

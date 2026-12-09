# dsh-chatlog

过去的会话日志（`~/.dsh/sessions/**/session.v4.jsonl.zstd`）的语义检索。
索引数据在 `~/fatfish/chatdb/`，构建脚本在本插件 `scripts/` 下，
和跑团库 `vectordb/` 完全分开。

## 工具

| 工具 | 干什么 |
|---|---|
| `chat_recall(query, k?, chars?, origin?, session?, since?, before?)` | 在历史会话里找原话，返回时间、会话 id、origin、命中文本 |
| `chat_index(action?)` | `status` 看规模/落后多少分钟；`refresh` 后台重建（extract + embed，约 3 分钟） |

## 构建

```bash
cd ~/fatfish/plugins/dsh-chatlog
bash scripts/chat_index.sh          # extract + embed，直接写 chatdb/chat.db
```

数据目录默认 `~/fatfish/chatdb`，可用 `CHATDB_DIR` 覆盖。

## 数据从哪来

`scripts/extract_sessions.py` 只保留 `user/message` 和 `assistant/message` 的正文，
工具调用、工具结果、system 提示、运行时上下文全部丢弃；打成 350–900 字的块，
块内保留「主人：」「鱼鱼：」标记；同内容块按哈希去重（fork 出来的会话不重复占位）。

`scripts/build_chat_index.py` 用 bge-m3（默认占位 `https://api.example.com`，按需替换成本地服务或设 `EMBED_API`）打 1024 维向量。

## 自动更新

- `chat-index.timer`（systemd user，每天 04:30）跑 `scripts/chat_index.sh` 全量重建
- 库文件 mtime/size 一变，插件下次查询自动重载，不用重启宿主
- 旧块按文本哈希复用向量，只有新块才送 embedding 服务（一次几百块也就几十秒）

## 注意

- 插件只读 `chatdb/`，从不写会话文件
- 查询时一次远端 embedding 请求，失败会抛错而不是返回空结果
- `origin=user` 是主会话，`subagent` 是派出去的子任务会话（内容更碎）

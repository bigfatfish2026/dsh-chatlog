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

手动跑要自己给 embedding 地址：先 `export EMBED_API=http://<你的服务>/embed`（写到 `/embed`）。
不给的话脚本回落到 `http://localhost:8080/embed`，本机没这个服务就立刻连接拒绝——第一批就报错退出，
是快失败，不是静默拖死。systemd timer 和插件触发的重建不靠这个环境变量，地址在 unit 的
`Environment=` 里注入。

## 数据从哪来

`scripts/extract_sessions.py` 只保留 `user/message` 和 `assistant/message` 的正文，
工具调用、工具结果、system 提示、运行时上下文全部丢弃；打成 350–900 字的块，
块内保留「主人：」「鱼鱼：」标记；同内容块按哈希去重（fork 出来的会话不重复占位）。

`scripts/build_chat_index.py` 用 bge-m3 打 1024 维向量。地址取自 `EMBED_API`，py 里的默认值只是占位域名
`https://api.example.com/embed`，按那个字面值发请求必然解析失败，等于没配。

部署时必须覆盖它，二选一：

- profile 的 `dsh-chatlog` 段写 `apiUrl`（只写 base，代码自己拼 `/embed`；dim 1024 在 py 侧写死）；
- 或设环境变量 `EMBED_API`（写到 `/embed` 为止，优先级高于 py 里的默认值）。

`scripts/chat_index.sh` 在调 python 之前把 `EMBED_API` 默认回落到 embedding 服务，所以 systemd timer
和插件 `chat_index` spawn 的两条路都不会踩占位地址。这一行里写的是本仓部署机用的地址，
换部署记得跟着改，或用 `EMBED_API` 覆盖（优先级更高）。

默认值没被覆盖时会怎样：查询和建索引都因为 DNS 解析失败直接抛错，没有关键词兜底——
`chat_recall` 当场报错，`build_chat_index.py` 在第 1 批重试三次后 `sys.exit`，库一个字节不动。

## 自动更新

- `chat-index.timer`（systemd user，`OnCalendar=*:0/10:00`，每 10 分钟）跑 `scripts/chat_index.sh` 全量重建
- 库文件 mtime/size 一变，插件下次查询自动重载，不用重启宿主
- 旧块按文本哈希复用向量，只有新块才送 embedding 服务（一次几百块也就几十秒）

## 注意

- 插件只读 `chatdb/`，从不写会话文件
- 查询时一次远端 embedding 请求，失败会抛错而不是返回空结果
- `origin=user` 是主会话，`subagent` 是派出去的子任务会话（内容更碎）

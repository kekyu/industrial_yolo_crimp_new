-- Agent 助手的库结构（SQLite）。
-- 由 store.py 启动时自动执行；全是 IF NOT EXISTS，重复跑不会坏。
--
-- 一条贯穿全库的规矩：**指标数值存 TEXT，不存 REAL**。
-- 平台的验收标准是"报告/面板数值与上游逐位一致"，存成浮点就等于把
-- 226.36 和 226.360 当成同一个数，那一列从此再也证明不了一致性。
--
-- 另一处小取舍：限值列在 SQL 里叫 limit_v，不叫 limit —— limit 是 SQL 关键字，
-- 虽然 SQLite 容忍，但每次写都要想着加引号，迟早踩坑。出库时仍还原成 limit。

-- 限值：存整份文件快照 + 版本，才能回答"这个超标是按哪套限值判的"
CREATE TABLE IF NOT EXISTS limits (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    name         TEXT NOT NULL,
    unit         TEXT NOT NULL,
    content_json TEXT NOT NULL,               -- 整份文件原样留着，不重新序列化
    note         TEXT DEFAULT '',
    is_example   INTEGER DEFAULT 0,           -- 1 = 随包示例值，不是真实规格
    created_at   TEXT NOT NULL,
    UNIQUE(name, content_json)                -- 内容一样就不重复插
);

-- 批次：每跑一次测量建一条
CREATE TABLE IF NOT EXISTS batches (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL UNIQUE,          -- 导入时按名字去重
    created_at  TEXT NOT NULL,
    source_csv  TEXT DEFAULT '',
    unit        TEXT DEFAULT 'px',
    limits_id   INTEGER REFERENCES limits(id),
    note        TEXT DEFAULT '',
    results_dir TEXT DEFAULT ''                -- 批量检测结果文件夹路径, 复核改轮廓保存时按此回写 PNG + labels
);

-- 样本：挂在批次下。同一批里样本名唯一
CREATE TABLE IF NOT EXISTS samples (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id     INTEGER NOT NULL REFERENCES batches(id) ON DELETE CASCADE,
    no           TEXT DEFAULT '',             -- 序号 #NN，与 sheet.png 对齐
    name         TEXT NOT NULL,
    status       TEXT DEFAULT '',
    overlay_path TEXT DEFAULT '',             -- 只存路径，图不进库
    image_path   TEXT DEFAULT '',
    image_hash   TEXT DEFAULT '',             -- 原图字节 SHA-256, 同图再上传时复用已编辑轮廓
    outer_json   TEXT DEFAULT '',             -- 外轮廓点集 [[x,y],...] 持久化, 供后端重启后复核
    inner_json   TEXT DEFAULT '',             -- 内轮廓点集, 同上
    UNIQUE(batch_id, name)
);

-- 指标：value 是 TEXT，见文件开头的规矩
CREATE TABLE IF NOT EXISTS metrics (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id INTEGER NOT NULL REFERENCES samples(id) ON DELETE CASCADE,
    seq       INTEGER NOT NULL DEFAULT 0,     -- 保持插入顺序，读出来不走样
    name      TEXT NOT NULL,
    value     TEXT NOT NULL,
    unit      TEXT DEFAULT '',
    pass      TEXT DEFAULT 'unknown',         -- pass / fail / unknown
    kind      TEXT,                           -- 超标方向：upper / lower
    limit_v   REAL,                           -- 限值，见文件开头
    dev       REAL                            -- 偏差，已四舍五入到两位
);

-- 报告：B2 的产物入库
CREATE TABLE IF NOT EXISTS reports (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id      INTEGER NOT NULL REFERENCES batches(id) ON DELETE CASCADE,
    created_at    TEXT NOT NULL,
    markdown      TEXT NOT NULL,
    artifact_json TEXT NOT NULL,
    llm_used      INTEGER DEFAULT 0,
    llm_model     TEXT DEFAULT '',
    llm_reason    TEXT DEFAULT '',
    guard_ok      INTEGER DEFAULT 0,
    guard_checked INTEGER DEFAULT 0
);

-- 单图诊断报告：挂在 detection_records（单图人工确认记录）下。
-- 不塞进 reports 表：那张表的 batch_id 是 NOT NULL 且外键指向 batches，
-- 单图报告塞进去就等于给它编了一个批次，数据来源就错了。
CREATE TABLE IF NOT EXISTS single_reports (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    record_id     INTEGER NOT NULL REFERENCES detection_records(id) ON DELETE CASCADE,
    created_at    TEXT NOT NULL,
    markdown      TEXT NOT NULL,
    artifact_json TEXT NOT NULL,
    llm_used      INTEGER DEFAULT 0,
    llm_model     TEXT DEFAULT '',
    llm_reason    TEXT DEFAULT '',
    guard_ok      INTEGER DEFAULT 0,
    guard_checked INTEGER DEFAULT 0
);

-- 对话与消息：问过什么、答的什么、当时数字校验过没有
CREATE TABLE IF NOT EXISTS conversations (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    title      TEXT DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL,            -- user / assistant
    content         TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    tool_name       TEXT DEFAULT '',          -- 这次回答调了哪个工具
    tool_args       TEXT DEFAULT '',
    tool_result     TEXT DEFAULT '',
    numbers_ok      INTEGER                   -- NULL = 不适用（用户说的话）
);

-- 检测记录：人工确认闭环的最终产物（B4 之后由工程师提交）。
-- 算法结果 + AI 意见 + 人工最终判定同一行留档，供历史追溯 / 误判统计 / 模型优化。
-- 图片不进库：文件存 data/images/<id><ext>，这里只记路径。
CREATE TABLE IF NOT EXISTS detection_records (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at       TEXT NOT NULL,
    article          TEXT DEFAULT '',
    batch_id         INTEGER,                   -- 预留：批次样本确认时挂批次
    image_path       TEXT DEFAULT '',           -- 图片在磁盘上, 库里只存路径
    ch               TEXT DEFAULT '',           -- 数值仍是 TEXT, 与全库逐位一致规矩一致
    cw               TEXT DEFAULT '',
    la               TEXT DEFAULT '',
    aw               TEXT DEFAULT '',
    measures_json    TEXT DEFAULT '',           -- 全量测量行(含单位/判定)保真留档
    algorithm_result TEXT DEFAULT 'unknown',    -- ok / ng / unknown, 服务端重判
    ai_opinion       TEXT DEFAULT '',           -- 当时展示的 AI 意见 JSON, 仅留档不生效
    human_result     TEXT NOT NULL              -- ok / ng, 人工最终决定
);

CREATE INDEX IF NOT EXISTS idx_samples_batch ON samples(batch_id);
CREATE INDEX IF NOT EXISTS idx_metrics_sample ON metrics(sample_id);
CREATE INDEX IF NOT EXISTS idx_reports_batch ON reports(batch_id);
CREATE INDEX IF NOT EXISTS idx_single_reports_record ON single_reports(record_id);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id);
CREATE INDEX IF NOT EXISTS idx_detection_records_time ON detection_records(id);

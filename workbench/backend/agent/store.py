# -*- coding: utf-8 -*-
"""SQLite 读写 —— 本功能里**唯一认识 SQL 的地方**。

上层（tools / api）要的是字典，不是游标，所以每个方法都把行转成 dict 再返回，
``sqlite3.Row`` 不出这个文件。这样将来把库换成 MySQL，只改这一个文件。

三条规矩：

1. **数值进库必须是字符串。** ``replace_metrics`` 收到 float 会当场报 TypeError，
   不给"顺手存成浮点"留后路——存成浮点就等于承认 226.36 和 226.360 是一回事。
2. **SQL 一律用参数占位符**，绝不拼字符串。``find_samples`` 的阈值直接来自
   用户输入，拼字符串就是注入。
3. **写操作走同一把锁。** HTTP 服务是多线程的（模型调用会阻塞整个请求），
   而 sqlite3 的连接不是线程安全的。
"""
import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"
DEFAULT_DB = Path(__file__).resolve().parent.parent.parent / "data" / "crimp.db"

# detection_trend 的 batch_id 默认值：不按批次过滤（调用方要按批次时显式传）
_ANY_BATCH = object()

# find_metrics 的比较符白名单。**比较符只能拼进 SQL**——占位符顶不了运算符的位置，
# 所以这里用一张封闭的表把可选项钉死，表外的一律拒绝。这就是防注入的那道门。
OP_SQL = (">", ">=", "<", "<=", "=")


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _row(row):
    """sqlite3.Row → dict，查不到就是 None。"""
    return dict(row) if row is not None else None


def _parse_points(text):
    """outer_json/inner_json → list。空串或非法 JSON 返回 None（前端据此判"无轮廓"）。"""
    if not text:
        return None
    try:
        pts = json.loads(text)
    except (ValueError, TypeError):
        return None
    return pts if isinstance(pts, list) and pts else None


def _metric_dict(row):
    """指标行 → 字典。limit_v 还原成 limit，和 metrics.py 的形状对齐。"""
    return {"name": row["name"], "value": row["value"], "unit": row["unit"],
            "pass": row["pass"], "kind": row["kind"],
            "limit": row["limit_v"], "dev": row["dev"]}


def _metric_row(row):
    """find_metrics 的行：指标字段 + 它属于哪个样本。形状和 _metric_dict 一致。"""
    return {"no": row["no"], "sample": row["sample"], "name": row["name"],
            "value": row["value"], "unit": row["unit"], "pass": row["pass"],
            "kind": row["kind"], "limit": row["limit_v"], "dev": row["dev"]}


def _to_float(v):
    """TEXT 列里的数值安全转 float；空串/None/坏值返回 None。"""
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# 指标英文名 → 中文名（缺陷统计图例用）
LABEL_CN = {'Ch': '压接高度', 'Cw': '压接宽度', 'αw': '支撑角', 'La': '支撑间距'}


class Store:
    def __init__(self, path=DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.init_schema()

    def init_schema(self):
        with self._lock:
            self.conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
            # 增量迁移：CREATE TABLE IF NOT EXISTS 不会给已建好的表补字段，
            # 所以老库要靠 ALTER 把 outer_json / inner_json 两列加上。
            # 加过就跳过（PRAGMA table_info 查不到列名才 ALTER）。
            cols = {row["name"] for row in self.conn.execute(
                "PRAGMA table_info(samples)")}
            if "outer_json" not in cols:
                self.conn.execute(
                    "ALTER TABLE samples ADD COLUMN outer_json TEXT DEFAULT ''")
            if "inner_json" not in cols:
                self.conn.execute(
                    "ALTER TABLE samples ADD COLUMN inner_json TEXT DEFAULT ''")
            # image_hash: 同一张图再次上传时, 按它找到上次编辑保存的轮廓直接复用
            if "image_hash" not in cols:
                self.conn.execute(
                    "ALTER TABLE samples ADD COLUMN image_hash TEXT DEFAULT ''")
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_samples_hash"
                " ON samples(image_hash)")
            # 同理给 batches 补 results_dir(批量结果文件夹路径, 复核回写用)
            # 和 article(端子型号, 按型号选限值判定用)
            bcols = {row["name"] for row in self.conn.execute(
                "PRAGMA table_info(batches)")}
            if "results_dir" not in bcols:
                self.conn.execute(
                    "ALTER TABLE batches ADD COLUMN results_dir TEXT DEFAULT ''")
            if "article" not in bcols:
                self.conn.execute(
                    "ALTER TABLE batches ADD COLUMN article TEXT DEFAULT ''")
            self.conn.commit()

    def close(self):
        self.conn.close()

    # ---------- 批次 ----------

    def upsert_batch(self, name, created_at=None, source_csv="", unit="px",
                     limits_id=None, note="", results_dir="", article=""):
        """按名字建批次。已存在就更新，返回同一个 id（重复导入不会翻倍）。

        results_dir 是批量检测结果文件夹路径; 复核改轮廓保存时按它找回写位置
        (重画 PNG + 重写 labels .txt)。空串表示无磁盘同步需求(单图入库 / CSV 入库)。
        重复 ingest 同名批次时 results_dir 会被覆盖为最新值, 避免旧路径失效。
        article 是端子型号(限值按型号匹配); 空串不清空已有值。
        """
        created_at = created_at or _now()
        with self._lock:
            row = self.conn.execute("SELECT id FROM batches WHERE name = ?",
                                    (name,)).fetchone()
            if row:
                batch_id = row["id"]
                self.conn.execute(
                    "UPDATE batches SET created_at=?, source_csv=?, unit=?, note=?,"
                    " results_dir=? WHERE id=?",
                    (created_at, source_csv, unit, note, results_dir, batch_id))
                if limits_id is not None:
                    self.conn.execute("UPDATE batches SET limits_id=? WHERE id=?",
                                      (limits_id, batch_id))
                if article:
                    self.conn.execute(
                        "UPDATE batches SET article=? WHERE id=?",
                        (article, batch_id))
            else:
                cursor = self.conn.execute(
                    "INSERT INTO batches (name, created_at, source_csv, unit,"
                    " limits_id, note, results_dir, article) VALUES (?,?,?,?,?,?,?,?)",
                    (name, created_at, source_csv, unit, limits_id, note,
                     results_dir, article))
                batch_id = cursor.lastrowid
            self.conn.commit()
        return batch_id

    def set_batch_limits(self, batch_id, limits_id):
        with self._lock:
            self.conn.execute("UPDATE batches SET limits_id=? WHERE id=?",
                              (limits_id, batch_id))
            self.conn.commit()

    def update_batch_unit(self, batch_id, unit):
        """只改批次单位（重标定 px→mm 用），不动 created_at/limits 等其它列。"""
        with self._lock:
            self.conn.execute("UPDATE batches SET unit=? WHERE id=?",
                              (unit, batch_id))
            self.conn.commit()

    def get_batch(self, batch_id):
        with self._lock:
            return _row(self.conn.execute("SELECT * FROM batches WHERE id=?",
                                          (batch_id,)).fetchone())

    def find_batch(self, name):
        with self._lock:
            return _row(self.conn.execute("SELECT * FROM batches WHERE name=?",
                                          (name,)).fetchone())

    def list_batches(self):
        """新导入的排在前面。"""
        with self._lock:
            rows = self.conn.execute("SELECT * FROM batches ORDER BY id DESC")
            return [dict(row) for row in rows]

    def sample_counts(self):
        """每批各有多少样本，一次查完：{batch_id: 数量}。"""
        with self._lock:
            rows = self.conn.execute(
                "SELECT batch_id, COUNT(*) AS n FROM samples GROUP BY batch_id")
            return {row["batch_id"]: row["n"] for row in rows}

    def delete_batch(self, batch_id):
        """删一个批次。

        schema 里 samples/metrics/reports 都对着 batches(id) 建了
        ``ON DELETE CASCADE``，并且 Store.__init__ 已开 PRAGMA foreign_keys = ON，
        所以这里只删 batches 的一行，下属样本/指标/报告会自动级联消失。
        返回受影响行数（0 表示该 id 不存在）。
        """
        with self._lock:
            cursor = self.conn.execute(
                "DELETE FROM batches WHERE id=?", (batch_id,))
            self.conn.commit()
            return cursor.rowcount

    # ---------- 样本与指标 ----------

    def upsert_sample(self, batch_id, name, no="", status="",
                      overlay_path="", image_path="",
                      outer_json="", inner_json="", image_hash=""):
        """按 (批次, 样本名) 去重，返回稳定的 id。

        outer_json / inner_json 存点集 JSON 串，供后端重启后从 db 恢复核。
        image_hash 存原图字节指纹；空串不清空已有值（兼容不传的 CSV 入口）。
        """
        with self._lock:
            row = self.conn.execute(
                "SELECT id FROM samples WHERE batch_id=? AND name=?",
                (batch_id, name)).fetchone()
            if row:
                sample_id = row["id"]
                self.conn.execute(
                    "UPDATE samples SET no=?, status=?, overlay_path=?,"
                    " image_path=?, outer_json=?, inner_json=?,"
                    " image_hash=COALESCE(NULLIF(?, ''), image_hash) WHERE id=?",
                    (no, status, overlay_path, image_path,
                     outer_json, inner_json, image_hash, sample_id))
            else:
                cursor = self.conn.execute(
                    "INSERT INTO samples (batch_id, no, name, status,"
                    " overlay_path, image_path, outer_json, inner_json,"
                    " image_hash) VALUES (?,?,?,?,?,?,?,?,?)",
                    (batch_id, no, name, status, overlay_path, image_path,
                     outer_json, inner_json, image_hash))
                sample_id = cursor.lastrowid
            self.conn.commit()
        return sample_id

    def find_edited_sample_by_hash(self, image_hash):
        """按图片指纹找最近一次"编辑保存过轮廓"的样本（跨批次，取最新一条）。

        只认带外轮廓点集的行（outer_json 非空）；没有任何编辑历史时返回 None。
        同一张图被多个批次保存过时，最新编辑的生效。
        """
        if not image_hash:
            return None
        with self._lock:
            row = self.conn.execute(
                "SELECT s.*, b.name AS batch_name FROM samples s"
                " JOIN batches b ON b.id = s.batch_id"
                " WHERE s.image_hash=? AND s.outer_json<>''"
                " ORDER BY s.id DESC LIMIT 1", (image_hash,)).fetchone()
        return self._attach_points(_row(row))

    def replace_metrics(self, sample_id, metrics):
        """整批替换该样本的指标。重复导入不会堆叠。

        value 必须是字符串：上游 CSV 单元格里是什么就传什么。
        """
        rows = []
        for seq, metric in enumerate(metrics):
            value = metric["value"]
            if not isinstance(value, str):
                raise TypeError(
                    "指标 value 必须是字符串（上游怎么写的就怎么传），收到 %s：%r"
                    % (type(value).__name__, value))
            rows.append((sample_id, seq, metric["name"], value,
                         metric.get("unit", ""), metric.get("pass", "unknown"),
                         metric.get("kind"), metric.get("limit"),
                         metric.get("dev")))
        with self._lock:
            self.conn.execute("DELETE FROM metrics WHERE sample_id=?",
                              (sample_id,))
            self.conn.executemany(
                "INSERT INTO metrics (sample_id, seq, name, value, unit, pass,"
                " kind, limit_v, dev) VALUES (?,?,?,?,?,?,?,?,?)", rows)
            self.conn.commit()

    def prune_samples(self, batch_id, keep_names):
        """删掉这批里已经不在上游结果中的样本（重导一个更小的 CSV 时用）。"""
        keep = list(keep_names)
        with self._lock:
            if keep:
                marks = ",".join("?" * len(keep))
                self.conn.execute(
                    "DELETE FROM samples WHERE batch_id=? AND name NOT IN (%s)"
                    % marks, [batch_id] + keep)
            else:
                self.conn.execute("DELETE FROM samples WHERE batch_id=?",
                                  (batch_id,))
            self.conn.commit()

    def _attach_points(self, sample):
        """把 outer_json/inner_json 解析成 outer/inner 挂到样本字典上。
        空或非法返回 None，前端据此判"无轮廓,不可编辑"。"""
        if sample is None:
            return sample
        sample["outer"] = _parse_points(sample.get("outer_json"))
        sample["inner"] = _parse_points(sample.get("inner_json"))
        return sample

    def list_samples(self, batch_id):
        """按序号排序返回样本，每个都带自己的指标。"""
        with self._lock:
            samples = [dict(row) for row in self.conn.execute(
                "SELECT * FROM samples WHERE batch_id=? ORDER BY no, name",
                (batch_id,))]
            rows = list(self.conn.execute(
                "SELECT m.* FROM metrics m JOIN samples s ON s.id = m.sample_id"
                " WHERE s.batch_id=? ORDER BY m.sample_id, m.seq", (batch_id,)))
        by_sample = {}
        for row in rows:
            by_sample.setdefault(row["sample_id"], []).append(_metric_dict(row))
        for sample in samples:
            sample["metrics"] = by_sample.get(sample["id"], [])
            self._attach_points(sample)
        return samples

    def get_sample(self, sample_id):
        with self._lock:
            sample = _row(self.conn.execute("SELECT * FROM samples WHERE id=?",
                                            (sample_id,)).fetchone())
            if sample is None:
                return None
            rows = list(self.conn.execute(
                "SELECT * FROM metrics WHERE sample_id=? ORDER BY seq",
                (sample_id,)))
        sample["metrics"] = [_metric_dict(row) for row in rows]
        return self._attach_points(sample)

    def find_sample(self, batch_id, name):
        with self._lock:
            sample = _row(self.conn.execute(
                "SELECT * FROM samples WHERE batch_id=? AND name=?",
                (batch_id, name)).fetchone())
            if sample is None:
                return None
            rows = list(self.conn.execute(
                "SELECT * FROM metrics WHERE sample_id=? ORDER BY seq",
                (sample["id"],)))
        sample["metrics"] = [_metric_dict(row) for row in rows]
        return self._attach_points(sample)

    def metric_names(self, batch_id):
        """这批出现过哪些指标名。用来把"指标名"这个参数钉在真实存在的取值上。"""
        with self._lock:
            rows = self.conn.execute(
                "SELECT m.name, MIN(m.id) AS first FROM metrics m"
                " JOIN samples s ON s.id = m.sample_id WHERE s.batch_id=?"
                " GROUP BY m.name ORDER BY first", (batch_id,))
            return [row["name"] for row in rows]

    def find_metrics(self, batch_id, name, op, value, limit=50):
        """按数值条件筛指标行，返回 (符合条件的总数, 最多 limit 行)。

        value 列是 TEXT，比大小必须 CAST 成 REAL——不 CAST 的话 SQLite 会按
        字符串比，"99" > "100" 会成立。空值（没测出来的）先排掉。
        """
        if op not in OP_SQL:
            raise ValueError("比较符只允许 %s，收到 %r" % ("、".join(OP_SQL), op))
        where = ("FROM metrics m JOIN samples s ON s.id = m.sample_id"
                 " WHERE s.batch_id=? AND m.name=? AND m.value<>''"
                 " AND CAST(m.value AS REAL) %s ?" % op)
        order = " ORDER BY CAST(m.value AS REAL) DESC, s.no"
        with self._lock:
            total = self.conn.execute(
                "SELECT COUNT(*) AS n " + where, (batch_id, name, value)).fetchone()["n"]
            rows = list(self.conn.execute(
                "SELECT s.no, s.name AS sample, m.name, m.value, m.unit, m.pass,"
                " m.kind, m.limit_v, m.dev " + where + order + " LIMIT ?",
                (batch_id, name, value, limit)))
        return total, [_metric_row(row) for row in rows]

    # ---------- 限值 ----------

    def insert_limits(self, name, unit, content_json, note="", is_example=False,
                      created_at=None):
        """同名同内容只留一份，返回已存在的 id。"""
        created_at = created_at or _now()
        with self._lock:
            row = self.conn.execute(
                "SELECT id FROM limits WHERE name=? AND content_json=?",
                (name, content_json)).fetchone()
            if row:
                return row["id"]
            cursor = self.conn.execute(
                "INSERT INTO limits (name, unit, content_json, note, is_example,"
                " created_at) VALUES (?,?,?,?,?,?)",
                (name, unit, content_json, note, 1 if is_example else 0,
                 created_at))
            self.conn.commit()
        return cursor.lastrowid

    def get_limits(self, limits_id):
        with self._lock:
            limits = _row(self.conn.execute("SELECT * FROM limits WHERE id=?",
                                            (limits_id,)).fetchone())
        if limits is not None:
            limits["is_example"] = bool(limits["is_example"])
        return limits

    def list_limits(self):
        with self._lock:
            limits = [dict(row) for row in self.conn.execute(
                "SELECT * FROM limits ORDER BY id DESC")]
        for entry in limits:
            entry["is_example"] = bool(entry["is_example"])
        return limits

    # ---------- 报告 ----------

    def insert_report(self, batch_id, markdown, artifact_json, created_at=None,
                      llm_used=False, llm_model="", llm_reason="",
                      guard_ok=False, guard_checked=0):
        with self._lock:
            cursor = self.conn.execute(
                "INSERT INTO reports (batch_id, created_at, markdown,"
                " artifact_json, llm_used, llm_model, llm_reason, guard_ok,"
                " guard_checked) VALUES (?,?,?,?,?,?,?,?,?)",
                (batch_id, created_at or _now(), markdown, artifact_json,
                 1 if llm_used else 0, llm_model, llm_reason,
                 1 if guard_ok else 0, guard_checked))
            self.conn.commit()
        return cursor.lastrowid

    def get_report(self, report_id):
        with self._lock:
            report = _row(self.conn.execute("SELECT * FROM reports WHERE id=?",
                                            (report_id,)).fetchone())
        if report is not None:
            report["llm_used"] = bool(report["llm_used"])
            report["guard_ok"] = bool(report["guard_ok"])
        return report

    def latest_report(self, batch_id):
        with self._lock:
            report = _row(self.conn.execute(
                "SELECT * FROM reports WHERE batch_id=? ORDER BY id DESC LIMIT 1",
                (batch_id,)).fetchone())
        if report is not None:
            report["llm_used"] = bool(report["llm_used"])
            report["guard_ok"] = bool(report["guard_ok"])
        return report

    def list_reports(self, batch_id):
        with self._lock:
            return [dict(row) for row in self.conn.execute(
                "SELECT id, batch_id, created_at, llm_used, llm_model,"
                " llm_reason, guard_ok, guard_checked FROM reports"
                " WHERE batch_id=? ORDER BY id DESC", (batch_id,))]

    def list_report_summaries(self, limit=200):
        """全部批次报告的清单（带批次名/样本数），诊断报告页用。

        只取清单需要的列，正文与结构化产物按 id 再查，避免一次拉回大字段。
        """
        with self._lock:
            rows = self.conn.execute(
                "SELECT r.id, r.batch_id, r.created_at, r.llm_used, r.guard_ok,"
                " r.guard_checked, b.name AS batch_name,"
                " b.created_at AS batch_created_at, b.article AS article,"
                " (SELECT COUNT(*) FROM samples s WHERE s.batch_id = b.id)"
                " AS sample_count"
                " FROM reports r JOIN batches b ON b.id = r.batch_id"
                " ORDER BY r.id DESC LIMIT ?", (limit,))
            return [dict(row) for row in rows]

    def delete_report(self, report_id):
        """删一份批次报告（只删报告，不碰批次/样本）。返回受影响行数。"""
        with self._lock:
            cursor = self.conn.execute("DELETE FROM reports WHERE id=?",
                                       (report_id,))
            self.conn.commit()
            return cursor.rowcount

    # ---------- 单图诊断报告 ----------

    def insert_single_report(self, record_id, markdown, artifact_json,
                             created_at=None, llm_used=False, llm_model="",
                             llm_reason="", guard_ok=False, guard_checked=0):
        with self._lock:
            cursor = self.conn.execute(
                "INSERT INTO single_reports (record_id, created_at, markdown,"
                " artifact_json, llm_used, llm_model, llm_reason, guard_ok,"
                " guard_checked) VALUES (?,?,?,?,?,?,?,?,?)",
                (record_id, created_at or _now(), markdown, artifact_json,
                 1 if llm_used else 0, llm_model, llm_reason,
                 1 if guard_ok else 0, guard_checked))
            self.conn.commit()
        return cursor.lastrowid

    def get_single_report(self, report_id):
        with self._lock:
            report = _row(self.conn.execute(
                "SELECT * FROM single_reports WHERE id=?",
                (report_id,)).fetchone())
        if report is not None:
            report["llm_used"] = bool(report["llm_used"])
            report["guard_ok"] = bool(report["guard_ok"])
        return report

    def latest_single_report(self, record_id):
        with self._lock:
            report = _row(self.conn.execute(
                "SELECT * FROM single_reports WHERE record_id=?"
                " ORDER BY id DESC LIMIT 1", (record_id,)).fetchone())
        if report is not None:
            report["llm_used"] = bool(report["llm_used"])
            report["guard_ok"] = bool(report["guard_ok"])
        return report

    def list_single_report_summaries(self, limit=200):
        """全部单图报告的清单（带记录时间/型号/人工判定）。"""
        with self._lock:
            rows = self.conn.execute(
                "SELECT sr.id, sr.record_id, sr.created_at, sr.llm_used,"
                " sr.guard_ok, sr.guard_checked,"
                " dr.created_at AS record_created_at, dr.article AS article,"
                " dr.algorithm_result, dr.human_result"
                " FROM single_reports sr"
                " JOIN detection_records dr ON dr.id = sr.record_id"
                " ORDER BY sr.id DESC LIMIT ?", (limit,))
            return [dict(row) for row in rows]

    def delete_single_report(self, report_id):
        with self._lock:
            cursor = self.conn.execute("DELETE FROM single_reports WHERE id=?",
                                       (report_id,))
            self.conn.commit()
            return cursor.rowcount

    def batch_failed_counts(self):
        """每批有多少个样本存在不合格指标：{batch_id: 数量}。

        报告页/问答页的批次摘要用；按样本去重，一个样本多个超标项只算一个。
        """
        with self._lock:
            rows = self.conn.execute(
                "SELECT s.batch_id AS batch_id, COUNT(DISTINCT s.id) AS n"
                " FROM samples s JOIN metrics m ON m.sample_id = s.id"
                " WHERE m.pass = ? GROUP BY s.batch_id", ("fail",))
            return {row["batch_id"]: row["n"] for row in rows}

    # ---------- 检测记录（人工确认闭环） ----------

    @property
    def images_dir(self):
        """确认记录的图片目录：跟库文件同级的 images/。图不进库，只存路径。"""
        d = self.path.parent / "images"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def add_detection_record(self, article, batch_id, measures, algorithm_result,
                             ai_opinion, human_result, created_at=None):
        """插入一条人工确认记录，返回 id（图片路径由调用方拿 id 落盘后补写）。

        human_result 是人工的最终决定，只接受 ok/ng。
        ch/cw/la/aw 四列是为了 SQL 直接筛选做的冗余；完整保真在 measures_json。
        """
        if human_result not in ("ok", "ng"):
            raise ValueError("human_result 只接受 ok/ng，收到 %r" % human_result)
        flat = {m.get("name"): m.get("value") for m in measures}
        cell = lambda name: ("" if flat.get(name) is None else str(flat[name]))
        with self._lock:
            cursor = self.conn.execute(
                "INSERT INTO detection_records (created_at, article, batch_id,"
                " ch, cw, la, aw, measures_json, algorithm_result, ai_opinion,"
                " human_result) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (created_at or _now(), article or "", batch_id,
                 cell("Ch"), cell("Cw"), cell("La"), cell("αw"),
                 json.dumps(measures, ensure_ascii=False),
                 algorithm_result, ai_opinion or "", human_result))
            self.conn.commit()
        return cursor.lastrowid

    def set_detection_image(self, record_id, image_path):
        with self._lock:
            self.conn.execute(
                "UPDATE detection_records SET image_path=? WHERE id=?",
                (image_path, record_id))
            self.conn.commit()

    def get_detection_record(self, record_id):
        with self._lock:
            return _row(self.conn.execute(
                "SELECT * FROM detection_records WHERE id=?",
                (record_id,)).fetchone())

    def list_detection_records(self, limit=50):
        """新确认的在前。不含 measures_json/ai_opinion（体量大，详情按 id 再查）。

        mismatch = 算法判定与人工判定不一致——误判统计的源头；算法 unknown 不算。
        本机绝对路径不下发，图片走 /api/detection-records/{id}/image。
        """
        with self._lock:
            records = [dict(row) for row in self.conn.execute(
                "SELECT id, created_at, article, batch_id, ch, cw, la, aw,"
                " algorithm_result, human_result, image_path"
                " FROM detection_records ORDER BY id DESC LIMIT ?", (limit,))]
        for rec in records:
            rec["has_image"] = bool(rec.pop("image_path"))
            rec["mismatch"] = (rec["algorithm_result"] in ("ok", "ng")
                               and rec["algorithm_result"] != rec["human_result"])
        return records

    def detection_stats(self):
        """人工确认记录的全量统计（历史面板顶部用）：
        总数 / 人工 OK / 人工 NG / 算法与人工不一致数（误判留档）。"""
        with self._lock:
            total, ok, ng = self.conn.execute(
                "SELECT COUNT(*),"
                " SUM(CASE WHEN human_result='ok' THEN 1 ELSE 0 END),"
                " SUM(CASE WHEN human_result='ng' THEN 1 ELSE 0 END)"
                " FROM detection_records").fetchone()
            mismatch = self.conn.execute(
                "SELECT COUNT(*) FROM detection_records"
                " WHERE algorithm_result IN ('ok','ng')"
                " AND algorithm_result <> human_result").fetchone()[0]
        return {"total": total or 0, "ok": ok or 0, "ng": ng or 0,
                "mismatch": mismatch or 0}

    # ---------- 数据面板统计（ECharts 数据源） ----------

    def detection_today_count(self):
        """今天(自然日)确认了几条记录。created_at 是 'YYYY-MM-DD HH:MM:SS'。"""
        prefix = datetime.now().strftime('%Y-%m-%d')
        with self._lock:
            n = self.conn.execute(
                'SELECT COUNT(*) AS n FROM detection_records'
                ' WHERE created_at LIKE ?', (prefix + '%',)).fetchone()['n']
        return n or 0

    def detection_trend(self, limit=50, article=None, batch_id=_ANY_BATCH):
        """最近确认记录的尺寸序列(时间正序, 老在前)。ch/cw/la/aw 缺测为 None。

        article 非空时只取该型号；batch_id 显式传入时只取该批次
        （None 表示"无批次归属"的记录）。
        漂移趋势必须限定在同一批次，否则算出来的是不同样本/型号之间的差异。
        """
        conds, args = [], []
        if article:
            conds.append('article = ?')
            args.append(article)
        if batch_id is not _ANY_BATCH:
            if batch_id is None:
                conds.append('batch_id IS NULL')
            else:
                conds.append('batch_id = ?')
                args.append(batch_id)
        where = (' WHERE ' + ' AND '.join(conds)) if conds else ''
        with self._lock:
            rows = list(self.conn.execute(
                'SELECT created_at, ch, cw, la, aw FROM detection_records%s'
                ' ORDER BY id DESC LIMIT ?' % where, (*args, limit)))
        trend = []
        for r in reversed(rows):
            stamp = r['created_at']
            trend.append({
                'time': stamp[11:16] if len(stamp) >= 16 else stamp,
                'ch': _to_float(r['ch']), 'cw': _to_float(r['cw']),
                'la': _to_float(r['la']), 'aw': _to_float(r['aw']),
            })
        return trend

    def detection_metric_fails(self):
        """每个指标被判不合格的次数(缺陷统计)。

        以入库 measures_json 里 pass='fail' 的行计; 老数据没有判定字段时,
        用 αw>30° 硬规则兜底补一个支撑角, 避免把 NG 全记到"未知"头上。
        """
        counts = {'Ch': 0, 'Cw': 0, 'αw': 0, 'La': 0}
        with self._lock:
            rows = list(self.conn.execute(
                'SELECT measures_json, aw FROM detection_records'
                ' WHERE algorithm_result = ?', ('ng',)))
        for r in rows:
            try:
                measures = json.loads(r['measures_json'] or '[]')
            except (ValueError, TypeError):
                measures = []
            found = False
            for m in measures:
                if not isinstance(m, dict):
                    continue
                name = str(m.get('name', ''))
                if m.get('pass') == 'fail' and name in counts:
                    counts[name] += 1
                    found = True
            if not found:
                aw = _to_float(r['aw'])
                if aw is not None and aw > 30:
                    counts['αw'] += 1
        return [{'name': k, 'label': LABEL_CN[k], 'fails': v}
                for k, v in counts.items()]

    def detection_ai_verdicts(self):
        """AI 二诊意见分布: 同意 / 存疑 / 未做二诊。"""
        agree = doubt = none = 0
        with self._lock:
            rows = list(self.conn.execute('SELECT ai_opinion FROM detection_records'))
        for r in rows:
            text = (r['ai_opinion'] or '').strip()
            if not text:
                none += 1
                continue
            try:
                obj = json.loads(text)
            except (ValueError, TypeError):
                none += 1
                continue
            local = obj.get('local') if isinstance(obj, dict) else None
            verdict = local.get('verdict') if isinstance(local, dict) else None
            if verdict == 'agree':
                agree += 1
            elif verdict == 'doubt':
                doubt += 1
            else:
                none += 1
        return [{'name': '同意', 'value': agree},
                {'name': '存疑', 'value': doubt},
                {'name': '未二诊', 'value': none}]

    def batch_stats(self, limit=20):
        """每批样本总数 + ok/ng/其他 拆分(近 limit 批, 新在前)。"""
        with self._lock:
            batches = [dict(row) for row in self.conn.execute(
                'SELECT id, name, created_at, article FROM batches'
                ' ORDER BY id DESC LIMIT ?', (limit,))]
            raw = list(self.conn.execute(
                'SELECT batch_id, status, COUNT(*) AS n FROM samples'
                ' GROUP BY batch_id, status'))
        per = {}
        for c in raw:
            per.setdefault(c['batch_id'], {})[c['status'] or ''] = c['n']
        rows = []
        for b in batches:
            c = per.get(b['id'], {})
            rows.append({
                'name': b['name'], 'created_at': b['created_at'],
                'article': b.get('article') or '',
                'total': sum(c.values()),
                'ok': c.get('ok', 0),
                'ng': c.get('ng', 0),
                'other': sum(v for k, v in c.items() if k not in ('ok', 'ng')),
            })
        return rows

    # ---------- 对话 ----------

    def create_conversation(self, title="", created_at=None):
        with self._lock:
            cursor = self.conn.execute(
                "INSERT INTO conversations (title, created_at) VALUES (?,?)",
                (title, created_at or _now()))
            self.conn.commit()
        return cursor.lastrowid

    def list_conversations(self):
        """最近问的在前面。"""
        with self._lock:
            return [dict(row) for row in self.conn.execute(
                "SELECT * FROM conversations ORDER BY id DESC")]

    def get_conversation(self, conversation_id):
        with self._lock:
            return _row(self.conn.execute(
                "SELECT * FROM conversations WHERE id=?",
                (conversation_id,)).fetchone())

    def add_message(self, conversation_id, role, content, tool_name="",
                    tool_args="", tool_result="", numbers_ok=None,
                    created_at=None):
        """numbers_ok 传 None 表示不适用（用户说的话不做数字校验）。"""
        with self._lock:
            cursor = self.conn.execute(
                "INSERT INTO messages (conversation_id, role, content,"
                " created_at, tool_name, tool_args, tool_result, numbers_ok)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (conversation_id, role, content, created_at or _now(),
                 tool_name, tool_args, tool_result,
                 None if numbers_ok is None else (1 if numbers_ok else 0)))
            self.conn.commit()
        return cursor.lastrowid

    def list_messages(self, conversation_id):
        with self._lock:
            messages = [dict(row) for row in self.conn.execute(
                "SELECT * FROM messages WHERE conversation_id=? ORDER BY id",
                (conversation_id,))]
        for message in messages:
            if message["numbers_ok"] is not None:
                message["numbers_ok"] = bool(message["numbers_ok"])
        return messages

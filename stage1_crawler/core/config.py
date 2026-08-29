"""
足球数据采集爬虫 — 统一配置模块

所有路径使用 Path 和绝对路径。
支持 FOOTBALL_DB_PATH 环境变量覆盖默认数据库路径。
"""

from pathlib import Path
import os

# 本文件位于 stage1_crawler/core/ → 项目根 = 向上三级
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

_default_db = PROJECT_ROOT / "data" / "football.db"
DB_PATH = Path(
    os.getenv("FOOTBALL_DB_PATH", str(_default_db))
).expanduser().resolve()

LOCK_PATH = DB_PATH.with_suffix(DB_PATH.suffix + ".lock")
_DATA_DIR = DB_PATH.parent

# pytest 全局夹具：隔离输出目录、关闭真实高德调用
"""测试公共环境：隔离输出目录、关闭真实高德调用。"""
from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 下单和导出的用例会真的写盘。指到临时目录，免得每跑一次测试就往工作空间的
# orders/ 和 output/ 里堆一份订单和一套行程书。
_TMP_DIR = tempfile.mkdtemp(prefix="yyt_test_")
os.environ["OUTPUT_DIR"] = _TMP_DIR
os.environ["ORDER_DIR"] = str(Path(_TMP_DIR) / "orders")
os.environ.setdefault("GDT_TEST", "1")
# 单测绝不真调高德：即使本机 .env 配了真 key，测试里也强制清空，
# 需要高德的用例自行 monkeypatch G.get / G.requests.get。
os.environ["AMAP_API_KEY"] = ""
# 重排序默认走硅基流动接口；单测关掉，避免文献用例联网改变排序结果
os.environ["GDT_RERANK"] = "0"
atexit.register(lambda: shutil.rmtree(_TMP_DIR, ignore_errors=True))
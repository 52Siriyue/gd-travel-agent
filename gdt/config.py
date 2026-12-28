# 配置加载：读取项目根目录 .env，缺省值兜底
"""配置加载：从项目根目录 .env 读取，未配置时使用安全默认值。"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---- 默认配置（可通过 .env / 环境变量覆盖）----
DEFAULTS = {
    # LLM（OpenAI 兼容协议；默认智谱 GLM，glm-5.3-flash 当前 key 可用）
    "LLM_BASE_URL": "https://open.bigmodel.cn/api/paas/v4",
    "LLM_MODEL": "glm-5.3-flash",
    "LLM_API_KEY": "",
    # Embedding（可与 LLM 不同服务商；留空则回退到 LLM 的地址和 key）
    "EMB_BASE_URL": "",
    "EMB_API_KEY": "",
    "EMB_MODEL": "embedding-3",
    # 重排序（RAG 精排；留空复用 EMB 服务的地址与 key，GDT_RERANK=0 关闭）
    "RERANK_BASE_URL": "",
    "RERANK_API_KEY": "",
    "RERANK_MODEL": "BAAI/bge-reranker-v2-m3",
    # 联网搜索：tavily（有 key 时优先，质量最好）
    "TAVILY_API_KEY": "",
    # 高德 Web服务 key（可选，车程实测）
    "AMAP_API_KEY": "",
    # 公网部署访问令牌（可选；设置后所有功能需携带，行程分享页除外）
    "ACCESS_TOKEN": "",
    # 输出目录
    "OUTPUT_DIR": str(PROJECT_ROOT / "output"),
    "ORDER_DIR": str(PROJECT_ROOT / "orders"),
}


def _load_dotenv() -> None:
    """极简 .env 加载器（KEY=VALUE，#注释），不引入额外依赖。"""
    env_file = PROJECT_ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv()


def get(key: str) -> str:
    return os.environ.get(key, DEFAULTS.get(key, ""))

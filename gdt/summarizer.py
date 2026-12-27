# LLM 客户端（OpenAI 兼容协议）与攻略摘要、流式输出
"""LLM 客户端（OpenAI 兼容协议）+ 攻略摘要。

- 配置 .env 的 LLM_API_KEY 即启用（当前用智谱 glm-5.3-flash）。
- 无 key / 调用失败时自动降级为抽取式摘要，功能不中断。
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter

import requests

from .config import get
from .search import SearchResult

# 上游抖动/限流：值得等半秒再来一次的状态码
_RETRY_STATUS = {429, 500, 502, 503, 504}


class LLMClient:
    def __init__(self) -> None:
        self.api_key = get("LLM_API_KEY")
        self.base_url = get("LLM_BASE_URL").rstrip("/")
        self.model = get("LLM_MODEL")

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             temperature: float = 0.3, timeout: int = 60, retries: int = 1) -> dict:
        """调用 chat/completions，返回 choices[0].message（dict）。

        限流（429）和上游 5xx 是常态，一次就放弃等于让摘要整个降级成抽取式；
        退避一次再试，仍然失败才抛给调用方兜底。
        """
        payload: dict = {"model": self.model, "messages": messages, "temperature": temperature}
        if tools:
            payload["tools"] = tools
        for attempt in range(retries + 1):
            try:
                resp = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=payload, timeout=timeout,
                )
            except requests.RequestException:
                if attempt < retries:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise
            if resp.status_code in _RETRY_STATUS and attempt < retries:
                time.sleep(0.6 * (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:     # 内容被风控拦掉时会返回空 choices，别让它变成 IndexError
                raise ValueError(f"LLM 返回空 choices：{str(data)[:120]}")
            return choices[0]["message"]
        raise RuntimeError("LLM 重试后仍然失败")

    def chat_stream(self, messages: list[dict], tools: list[dict] | None = None,
                    temperature: float = 0.3, timeout: int = 120):
        """流式 chat：依次 yield ("text", 增量) / ("reasoning", 增量) / ("tool_calls", [...]) / ("final", 全文)。"""
        payload: dict = {"model": self.model, "messages": messages,
                         "temperature": temperature, "stream": True}
        if tools:
            payload["tools"] = tools
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload, timeout=timeout, stream=True,
        )
        resp.raise_for_status()
        content_parts: list[str] = []
        tool_calls: dict[int, dict] = {}
        for raw in resp.iter_lines(decode_unicode=True):
            if not raw or not raw.startswith("data:"):
                continue
            data = raw[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            # 上游限流或报错时 SSE 里会返回 {"error":...}，抛出异常让上层降级处理。
            if chunk.get("error"):
                raise RuntimeError(f"LLM 流式返回错误：{str(chunk['error'])[:120]}")
            delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
            # 推理模型会先推 reasoning_content；不转发的话前端在首段正文前只会看到空白
            rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if isinstance(rc, dict):
                rc = rc.get("content") or ""
            if rc:
                yield ("reasoning", rc)
            if delta.get("content"):
                content_parts.append(delta["content"])
                yield ("text", delta["content"])
            for tc in delta.get("tool_calls") or []:
                idx = tc.get("index", 0)
                slot = tool_calls.setdefault(idx, {"id": "", "name": "", "args": ""})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["name"] = fn["name"]
                if fn.get("arguments"):
                    slot["args"] += fn["arguments"]
        if tool_calls:
            yield ("tool_calls", list(tool_calls.values()))
        yield ("final", "".join(content_parts))


_llm: LLMClient | None = None


def get_llm() -> LLMClient:
    global _llm
    if _llm is None:
        _llm = LLMClient()
    return _llm


# ------------------------------------------------------------- 攻略摘要
_STOPWORDS = set("的了和与及或在是有去玩旅游攻略推荐一下我们你可以这个那个怎么什么哪些非常真的而且但是因为所以如果就是还也很比较比较".split() + list("的了和与及或在是有去玩一下吧呢吗啊呀"))


def _tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[\u4e00-\u9fa5a-zA-Z0-9]+", text) if w not in _STOPWORDS and len(w) > 1]


def extractive_summary(items: list[SearchResult], top_n: int = 5) -> str:
    """无 LLM 时的降级摘要：按关键词覆盖度挑选最有信息量的条目。"""
    if not items:
        return "暂无攻略内容。"
    freq = Counter(w for r in items for w in _tokenize(r.title + " " + r.snippet))
    scored = sorted(
        items,
        key=lambda r: -sum(freq[w] for w in set(_tokenize(r.title + " " + r.snippet))),
    )
    lines = []
    for r in scored[:top_n]:
        lines.append(f"- {r.title}：{r.brief(90)}")
    return "\n".join(lines)


def summarize_guides(spot_name: str, items: list[SearchResult]) -> str:
    """LLM 总结攻略；失败/无 key 降级为抽取式摘要。"""
    if not items:
        return f"未搜到“{spot_name}”的公开攻略，建议直接查看小红书/马蜂窝站内搜索。"
    raw = "\n".join(f"{i+1}. 《{r.title}》 {r.snippet[:150]}" for i, r in enumerate(items[:10]))
    prompt = (
        f"以下是关于“{spot_name}”的网络搜索结果（来自小红书/马蜂窝/携程/知乎等）：\n{raw}\n\n"
        "请用中文总结为旅游攻略要点，输出：\n"
        "1. 3-6 条要点（门票/时长/交通/最佳时段/避坑等 actionable 信息）\n"
        "2. 1 条“小红书网友高频提醒”。\n"
        "只输出要点本身，不要客套话，每条一行，用“- ”开头。"
    )
    llm = get_llm()
    if llm.available:
        try:
            msg = llm.chat([{"role": "user", "content": prompt}], temperature=0.2)
            content = (msg.get("content") or "").strip()
            if content:
                return content
        except Exception:
            pass
    return extractive_summary(items)


def summarize_food(city: str, items: list[SearchResult], offline_line: str) -> str:
    if not items:
        return offline_line
    raw = "\n".join(f"- {r.title}：{r.snippet[:120]}" for r in items[:8])
    prompt = (
        f"以下是关于“{city}”美食的搜索结果：\n{raw}\n"
        f"内置资料：{offline_line}\n"
        "请总结 5 条以内“到该城市必吃”要点（菜品/店铺/觅食街区），每条一行、以“- ”开头，"
        "只输出要点，用中文。"
    )
    llm = get_llm()
    if llm.available:
        try:
            msg = llm.chat([{"role": "user", "content": prompt}], temperature=0.2)
            content = (msg.get("content") or "").strip()
            if content:
                return content
        except Exception:
            pass
    return "\n".join(f"- {r.title}：{r.brief(80)}" for r in items[:5])

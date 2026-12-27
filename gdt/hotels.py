# 住宿建议：按住宿城市联网搜索推荐并生成预订深链
"""住宿建议：按行程住宿城市联网搜索酒店推荐 + 预订深链。"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from urllib.parse import quote_plus

from .config import PROJECT_ROOT
from .planner import Itinerary
from .search import online_search
from .summarizer import get_llm

# 城市级住宿建议缓存：搜索各家网页并调用一次 LLM，半小时内复用
_HOTEL_TTL_S = 1800.0
_HOTEL_MAX = 32
_HOTEL_CACHE: dict[str, tuple[float, str]] = {}
_HOTEL_LOCK = threading.Lock()

# 进程内缓存活不过重启；导出同一个行程（城市+日期+偏好都没变）第二次，本来
# 可以一次都不算。落盘到 kb/（已在 .gitignore 里），命中就不再调搜索和 LLM。
_DISK_PATH = PROJECT_ROOT / "kb" / "hotel_cache.json"
_DISK_TTL_S = 7 * 24 * 3600.0
_DISK_MAX = 200
_DISK: dict[str, tuple[float, str]] | None = None
_DISK_DIRTY = False


def _disk_load() -> dict[str, tuple[float, str]]:
    global _DISK
    if _DISK is not None:
        return _DISK
    data: dict[str, tuple[float, str]] = {}
    try:
        raw = json.loads(_DISK_PATH.read_text(encoding="utf-8"))
        for k, v in raw.items():
            if isinstance(v, list) and len(v) == 2:
                data[k] = (float(v[0]), str(v[1]))
    except (OSError, ValueError, TypeError):
        data = {}
    _DISK = data
    return data


def _disk_get(key: str) -> str | None:
    now = time.time()
    with _HOTEL_LOCK:
        hit = _disk_load().get(key)
    if hit and now - hit[0] < _DISK_TTL_S:
        return hit[1]
    return None


def _disk_set(key: str, text: str) -> None:
    global _DISK_DIRTY
    now = time.time()
    with _HOTEL_LOCK:
        data = _disk_load()
        if len(data) >= _DISK_MAX:              # 满了就丢最旧的那条
            oldest = min(data, key=lambda k: data[k][0])
            data.pop(oldest, None)
        data[key] = (now, text)
        _DISK_DIRTY = True
        snapshot = dict(data)
    tmp = _DISK_PATH.with_name(_DISK_PATH.name + f".{os.getpid()}.tmp")
    try:
        _DISK_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, _DISK_PATH)             # 原子替换，别让并发读到半截 JSON
        _DISK_DIRTY = False
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def overnight_cities(it: Itinerary) -> list[str]:
    """真正要在外过夜的城市，按先后去重。

    n 天行程只有 n-1 晚，最后一晚看完就回程了，所以只看前 n-1 天。落脚点取
    “当天结束时人在哪”：当天转场就落在新城市，否则落在当天末位城市。

    以前是把第 1 天所在城市也算进来，于是广州本地一日游会推荐广州的酒店
    （人就在家），广州加潮州的两天行程会同时推荐广州和潮州（第 1 天下午已经
    转到潮州，那一晚不在广州）。
    """
    cities: list[str] = []
    for d in it.days[:-1]:
        if d.transfer_same_day and d.transfer_to:
            city = d.transfer_to
        elif d.cities:
            city = d.cities[-1]
        else:
            continue
        if city not in cities:
            cities.append(city)
    return cities


def booking_links(city: str) -> list[tuple[str, str]]:
    kw = quote_plus(f"{city} 酒店")
    return [
        ("美团酒店", "https://hotel.meituan.com/"),
        ("携程酒店-站内搜索", f"https://cn.bing.com/search?q={kw}%20site%3Ahotels.ctrip.com"),
        ("美团酒店-站内搜索", f"https://cn.bing.com/search?q={kw}%20site%3Ameituan.com"),
    ]


def _build_hotels(city: str, n: int, scope: str = "") -> tuple[str, bool]:
    """真正去搜一把。第二个返回值表示"搜到东西了没有"，决定要不要缓存。"""
    results = online_search(f"{city} 酒店 推荐 性价比 交通方便", n + 2)
    links = booking_links(city)
    if not results:
        return (f"🏨 {city} 住宿：未搜到可用攻略。直接比价入口：\n" +
                "\n".join(f"  - {name}：{u}" for name, u in links)), False
    raw = "\n".join(f"- {r.title}：{r.snippet[:100]}" for r in results[:n + 2])
    summary = ""
    llm = get_llm()
    if llm.available:
        try:
            ctx_line = f"出行安排：{scope}。\n" if scope else ""
            # 上游 LLM 偶尔 10~18 秒才回；导出不能干等它。最多等 4 秒，
            # 超时就用下面的抽取式要点兜底（信息都在，只是少了润色）。
            msg = llm.chat([
                {"role": "system", "content": "你是订房顾问，只依据给定资料输出要点，中文。"},
                {"role": "user", "content":
                    f"以下是关于{city}住宿的搜索结果：\n{raw}\n{ctx_line}"
                    f"总结3-4条住宿建议（推荐区域/酒店类型/价位参考），每条一行以“- ”开头；"
                    f"如果资料里有具体酒店名就点名。"}], temperature=0.2, timeout=3.5, retries=0)
            summary = (msg.get("content") or "").strip()
            # 模型时不时吐“- - 潮州商务酒店”这种双连字符，前端按 Markdown 渲染会
            # 变成“- • 潮州…”，一条要点看着像两条
            summary = "\n".join(
                re.sub(r"^(?:-\s+)+", "- ", ln.strip())
                for ln in summary.splitlines() if ln.strip())
        except Exception:
            summary = ""
    if not summary:
        summary = "\n".join(f"- {r.title}：{r.brief(70)}" for r in results[:n])
    lines = [f"🏨 {city} 住宿建议\n", summary, "\n预订/比价入口："]
    lines.extend(f"  - {name}：{u}" for name, u in links)
    return "\n".join(lines), True


def suggest_hotels(city: str, n: int = 4, scope: str = "") -> str:
    """联网搜索并总结某城市的酒店推荐（内存 30 分钟 + 磁盘 7 天复用）。

    一次搜索 + 一次 LLM 调用实测 7 秒左右；两城过夜的行程要问两遍，用户
    追问"那潮州住哪"时又得重来一遍。城市级结果半小时内基本不变，缓存住。

    scope 是"出行安排"的描述（日期区间 + 节奏 + 预算），一并进缓存键与提示词：
    同一个城市、不同日期/偏好，建议本来就该不一样；同一份行程再导一次则直接命中。
    搜不到的那份不缓存——可能是搜索通道临时风控，过一会儿就通了。
    """
    city = (city or "").strip()
    if not city:
        return "想住哪个城市？例如：广州 住宿推荐"
    scope = (scope or "").strip()
    key = f"{city}|{n}|{scope}"
    now = time.monotonic()
    with _HOTEL_LOCK:
        hit = _HOTEL_CACHE.get(key)
    if hit and now - hit[0] < _HOTEL_TTL_S:
        return hit[1]
    disk = _disk_get(key)
    if disk:
        with _HOTEL_LOCK:
            _HOTEL_CACHE[key] = (now, disk)
        return disk
    text, ok = _build_hotels(city, n, scope)
    if ok:
        with _HOTEL_LOCK:
            if len(_HOTEL_CACHE) >= _HOTEL_MAX:      # 城市数有限，满了就清最旧
                oldest = min(_HOTEL_CACHE, key=lambda k: _HOTEL_CACHE[k][0])
                _HOTEL_CACHE.pop(oldest, None)
            _HOTEL_CACHE[key] = (now, text)
        _disk_set(key, text)
    return text

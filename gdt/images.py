# 景点图片抓取：百度图片为主、Bing 兜底并缓存
"""景区图片：百度图片为主源，Bing 兜底。

- 百度图片接口返回 JSON，带 fromPageTitleEnc 标题，能按标题判断相关性；
- Bing 的 async 接口对中文景点名经常拆词（“韩文公祠”被拆成“韩文”，返回韩语
  学习图；“沙面岛 广州”甚至返回物联网文章），只能当兜底，而且必须过滤标题；
- 结果按景点缓存到 kb/images_cache.json，避免重复请求。
"""
from __future__ import annotations

import html as html_lib
import json
import re
import threading

import requests

from .config import PROJECT_ROOT
from .data_spots import Spot

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"}
CACHE_PATH = PROJECT_ROOT / "kb" / "images_cache.json"
_IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")
# 导出行程书现在并发抓图（几个景点同时搜），同一个缓存文件会被几个线程
# 读-改-写；不加锁的话后写的会把先写的整份覆盖掉，白抓一遍。
_CACHE_LOCK = threading.Lock()
# 搜索结果里混进来的站点：字体字典站会把景点名当成一个汉字出图，汽车之家是
# 车辆图。这类图跟景点毫无关系，宁可少一张也不要放错。
_BAD_HOST = ("hanyuguoxue.com", "autoimg.cn")


def _load_cache() -> dict:
    if CACHE_PATH.exists():
        try:
            data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}
    return {}


def _put_cache(spot_id: str, items: list[dict]) -> None:
    """只写一个景点的结果，锁内重新读一遍再合并。

    并发抓图时每个线程手里都是一份旧缓存，直接整份写回会把别人刚存的那几条
    冲掉。
    """
    with _CACHE_LOCK:
        cache = _load_cache()
        cache[spot_id] = items
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")


def _keep(title: str, url: str, must_include: tuple[str, ...]) -> bool:
    if any(h in url for h in _BAD_HOST):
        return False
    # 空标题没法判断相关性，交给调用方决定；这里只挡明确跑偏的
    if must_include and title and not any(k and k in title for k in must_include):
        return False
    return True


def _search_baidu(query: str, count: int, must_include: tuple[str, ...] = ()) -> list[dict]:
    """百度图片 JSON 接口。标题跟着图一起返回，相关性最好判断。"""
    try:
        r = requests.get(
            "https://image.baidu.com/search/acjson",
            params={"tn": "resultjson_com", "logid": "1", "ipn": "rj",
                    "ct": "201326592", "is": "", "fp": "result", "fr": "",
                    "word": query, "queryWord": query, "cl": "2", "lm": "-1",
                    "ie": "utf-8", "oe": "utf-8", "st": "-1", "z": "", "ic": "",
                    "hd": "", "latest": "", "copyright": "", "s": "0",
                    "pn": "0", "rn": str(max(count * 3, 12)), "gsm": "1e"},
            headers={**UA, "Referer": "https://image.baidu.com/"}, timeout=12,
        )
        r.raise_for_status()
        items: list[dict] = []
        seen: set[str] = set()
        for x in r.json().get("data", []):
            if not x:
                continue
            thumb = x.get("thumbURL") or x.get("hoverURL") or ""
            full = x.get("middleURL") or x.get("objURL") or thumb
            if not thumb or thumb in seen:
                continue
            title = html_lib.unescape(x.get("fromPageTitleEnc") or "")
            if not _keep(title, full + thumb, must_include):
                continue
            seen.add(thumb)
            items.append({"thumb": thumb, "full": full, "page": "", "title": title})
            if len(items) >= count:
                break
        return items
    except Exception:
        return []


def _search_bing(query: str, count: int, must_include: tuple[str, ...] = ()) -> list[dict]:
    """Bing 图片兜底。中文景点名常被拆词，结果一律要过标题过滤。"""
    try:
        r = requests.get(
            "https://cn.bing.com/images/async",
            params={"q": query, "first": 0, "count": count * 2, "mmasync": 1},
            headers=UA, timeout=12,
        )
        r.raise_for_status()
        text = html_lib.unescape(r.text)
        items: list[dict] = []
        seen: set[str] = set()
        for m, t, p, ti in zip(
            re.findall(r'"murl":"(.*?)"', text),
            re.findall(r'"turl":"(.*?)"', text),
            re.findall(r'"purl":"(.*?)"', text),
            re.findall(r'"t":"(.*?)"', text),
        ):
            m, t = m.replace("&amp;", "&"), t.replace("&amp;", "&")
            title = ti.replace("&amp;", "&")
            if not m.lower().endswith(_IMG_EXT) or m in seen:
                continue
            if not _keep(title, m + t, must_include):
                continue
            seen.add(m)
            items.append({"thumb": t or m, "full": m, "page": p, "title": title})
            if len(items) >= count:
                break
        return items
    except Exception:
        return []


def search_images(query: str, count: int = 6, must_include: tuple[str, ...] = ()) -> list[dict]:
    """搜图，百度优先、Bing 兜底，返回 [{thumb, full, page, title}]。"""
    return _search_baidu(query, count, must_include) or _search_bing(query, count, must_include)


def _relevant(item: dict, spot: Spot) -> bool:
    """老缓存里可能有跑偏的图，读到就丢，别一直挂在卡片上。"""
    url = item.get("full", "") + item.get("thumb", "")
    if any(h in url for h in _BAD_HOST):
        return False
    title = item.get("title", "")
    if not title:
        # 没有标题的缓存条目无法校验来源，一律视为不可信并重新搜索
        return False
    return spot.name in title or spot.city in title


def spot_images(spot: Spot, count: int = 4, refresh: bool = False) -> list[dict]:
    """带缓存的景点图片。"""
    cache = _load_cache()
    cached = [x for x in cache.get(spot.id, []) if _relevant(x, spot)]
    if not refresh and len(cached) >= 1:
        return cached[:count]
    # 查询词只留景点名加城市：加“景点 实拍”这种泛词会把名字拆开，结果更差
    items = search_images(f"{spot.name} {spot.city}", count,
                          must_include=(spot.name, spot.city))
    # 标题里直接写了景点名的排前面，只沾了城市名的往后放
    items.sort(key=lambda x: spot.name not in x.get("title", ""))
    if items:
        _put_cache(spot.id, items)
        return items
    return cached[:count]


def format_images(spot: Spot, count: int = 4) -> str:
    items = spot_images(spot, count)
    if not items:
        return f"⚠ 未获取到“{spot.name}”的图片（可稍后重试）"
    lines = [f"🖼 “{spot.name}”景区图片（{len(items)} 张）："]
    lines.extend(f"  {i}. 原图：{it['full']}\n     缩略图：{it['thumb']}" for i, it in enumerate(items, 1))
    return "\n".join(lines)

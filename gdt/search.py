"""联网搜索：国内可达的通用引擎解析（免 key）。

通道优先级：Tavily(需key) → 百度 → 搜狗 → 360 → Bing → 离线。
每个通道都做了轻量 HTML 解析与噪声域名过滤，任一通道拿到结果即返回。
百度需先拿首页 cookie 再搜（见 BaiduSearch）；搜狗/360 对本机 IP 常甩验证码。
"""
from __future__ import annotations

import html as html_lib
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from urllib.parse import quote_plus, parse_qs, unquote, urlparse

import requests

from .config import get

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
      "Accept-Language": "zh-CN,zh;q=0.9"}

# 结果里常见的信息噪声源
JUNK_HOSTS = ("baike.baidu.com", "wenku.baidu.com", "baijiahao.baidu.com",
              "wenku.so.com", "map.360.cn", "gov.cn", ".gov.cn",
              "image.baidu.com")


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    channel: str = ""
    raw: str = ""

    def brief(self, n: int = 70) -> str:
        s = re.sub(r"\s+", " ", self.snippet)
        return s[:n] + ("…" if len(s) > n else "")


class BlockedError(RuntimeError):
    """通道被反爬拦了（验证码页），和"页面结构变了"区分开。"""


def _strip(s: str) -> str:
    return html_lib.unescape(re.sub(r"<[^>]+>", "", s)).strip()


def _ok_url(url: str) -> bool:
    return url.startswith("http") and not any(h in url for h in JUNK_HOSTS)


# 搜狗/360 在机房 IP 上常把请求甩到验证码页：HTTP 200、正文两三千字、一条结果
# 都没有。旧的链路解析不到就静默往下走——每搜一次白等 1~1.7 秒。
_BLOCK_MARKS = ("antispider", "访问异常页面", "请输入验证码", "安全验证",
                "captcha", "qcaptcha", "unusual traffic")


def _blocked(resp) -> bool:
    """这次响应是不是被反爬拦了（而不是页面结构又变了）。"""
    try:
        url = (resp.url or "").lower()
        if "captcha" in url or "antispider" in url:
            return True
        text = (resp.text or "")[:4000].lower()
    except Exception:
        return False
    return any(mark in text for mark in _BLOCK_MARKS)


# 熔断：某个通道连着被拦/连着空手，就先冷它 10 分钟，别让每次搜索都白等一遍。
# 冷掉之后仍会再试——拦是临时的，结构也可能被改回来。
_BREAKER: dict[str, float] = {}          # name -> 冷却截止时间（time.monotonic）
_BREAK_LOCK = threading.Lock()
_BREAK_FAILS = 3                          # 连续几次失败开始冷
_BREAK_S = 600.0


def _note_failure(name: str, immediate: bool = False) -> None:
    """记一次失败；immediate=True 表示验证码这种确定性封禁，直接进冷却。"""
    with _BREAK_LOCK:
        if immediate:
            _BREAKER[name] = time.monotonic() + _BREAK_S
            _BREAKER[f"fails:{name}"] = 0
            return
        fails = _BREAKER.get(f"fails:{name}", 0) + 1
        _BREAKER[f"fails:{name}"] = fails
        if fails >= _BREAK_FAILS:
            _BREAKER[name] = time.monotonic() + _BREAK_S
            _BREAKER[f"fails:{name}"] = 0


def _note_success(name: str) -> None:
    with _BREAK_LOCK:
        _BREAKER.pop(name, None)
        _BREAKER[f"fails:{name}"] = 0


def _cooling(name: str) -> bool:
    with _BREAK_LOCK:
        until = _BREAKER.get(name)
    return bool(until and until > time.monotonic())


# ---------------------------------------------------------------- 通道实现
class SogouSearch:
    """搜狗网页搜索（旅行内容质量最好）。"""

    name = "sogou"

    def search(self, query: str, max_results: int = 8) -> list[SearchResult]:
        r = requests.get("https://www.sogou.com/web", params={"query": query},
                         headers=UA, timeout=12)
        r.raise_for_status()
        if _blocked(r):
            raise BlockedError("sogou 返回验证码页")
        out: list[SearchResult] = []
        for blk in re.split(r'<div class="vrwrap', r.text)[1:]:
            m = re.search(r'<h3[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', blk, re.S)
            if not m:
                continue
            url = html_lib.unescape(m.group(1))
            if url.startswith("/link"):
                url = "https://www.sogou.com" + url
            sm = re.search(r'<p class="star-wiki[^>]*>(.*?)</p>|'
                           r'<div class="fz-mid space-txt[^>]*>(.*?)</div>|'
                           r'<div class="text-layout[^>]*>(.*?)</div>', blk, re.S)
            snippet = _strip(next((g for g in sm.groups() if g), "")) if sm else ""
            title = _strip(m.group(2))
            if title and _ok_url(url):
                out.append(SearchResult(title, url, snippet))
            if len(out) >= max_results:
                break
        return out


class So360Search:
    """360 搜索：走移动版 m.so.com（桌面版 www.so.com 对本机 IP 一律验证码页）。

    移动版结果卡是 <a href="https://m.so.com/jump?u=真实URL&..."> 包着
    <h3 class="res-title">标题</h3>，摘要跟在后面带 summary 的 div/p 里。
    跳转链接的 u= 参数就是真实 URL（百分号编码），直接解出来当结果链接，
    省掉一次跳转解析。
    """

    name = "so360"
    MUA = {"User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 16_6 like Mac OS X) "
                        "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.6 Mobile/15E148 Safari/604.1",
           "Accept-Language": "zh-CN,zh;q=0.9"}
    _NOISE_TITLE = ("猜您关注", "相关地点", "相关景点", "相关搜索", "视频")

    @staticmethod
    def _real_url(raw: str) -> str:
        raw = html_lib.unescape(raw)
        if "so.com/jump" in raw:
            q = parse_qs(urlparse(raw).query)
            return unquote(q.get("u", [""])[0])
        return raw

    def search(self, query: str, max_results: int = 8) -> list[SearchResult]:
        r = requests.get("https://m.so.com/s", params={"q": query},
                         headers=self.MUA, timeout=12)
        r.raise_for_status()
        if _blocked(r):
            raise BlockedError("360 返回验证码页")
        html = r.text
        out: list[SearchResult] = []
        hs = list(re.finditer(r'<h3[^>]*class="res-title[^"]*"[^>]*>(.*?)</h3>', html, re.S))
        for i, m in enumerate(hs):
            title = re.sub(r"\s+", " ", _strip(m.group(1))).strip()
            if not title or any(w in title for w in self._NOISE_TITLE):
                continue
            pre = html[max(0, m.start() - 600):m.start()]
            um = list(re.finditer(r'(?:href|data-mdurl)="(https?://[^"]+)"', pre))
            if not um:
                continue
            url = self._real_url(um[-1].group(1))
            nxt = hs[i + 1].start() if i + 1 < len(hs) else m.end() + 1500
            aft = html[m.end():min(nxt, m.end() + 2500)]
            sm = re.search(r'<(?:div|p)[^>]*class="[^"]*summary[^"]*"[^>]*>(.*?)</(?:div|p)>', aft, re.S)
            snippet = re.sub(r"\s+", " ", _strip(sm.group(1))).strip() if sm else ""
            if _ok_url(url):
                out.append(SearchResult(title, url, snippet))
            if len(out) >= max_results:
                break
        return out


class BingSearch:
    """cn.bing.com（对无 cookie 请求常降级，仅作兜底）。

    实测本机出口 IP：一页只回 5~6 条，而且 `site:`、引号这类算子会被直接忽略
    （换关键词、换算子都回同一份结果）。所以想多要候选只能翻页——第二页用
    `first=11`，两条结果按 URL 去重。
    """

    name = "bing"
    PAGES = (1, 11)

    def _page(self, query: str, first: int):
        r = requests.get("https://cn.bing.com/search",
                         params={"q": query, "mkt": "zh-CN", "first": first},
                         headers=UA, timeout=12)
        r.raise_for_status()
        if _blocked(r):
            raise BlockedError("bing 返回验证页")
        for blk in re.split(r'<li class="b_algo', r.text)[1:]:
            m = re.search(r'<h2[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', blk, re.S)
            if not m:
                continue
            sm = re.search(r"<p[^>]*>(.*?)</p>", blk, re.S)
            title = _strip(m.group(2))
            url = html_lib.unescape(m.group(1))
            if title and _ok_url(url):
                yield SearchResult(title, url, _strip(sm.group(1)) if sm else "")

    def search(self, query: str, max_results: int = 8) -> list[SearchResult]:
        out: list[SearchResult] = []
        seen: set[str] = set()
        # 只要五六条的场景（美食）翻第二页不值：多一次请求、多一秒，结果还是同一批
        pages = self.PAGES if max_results > 6 else self.PAGES[:1]
        for first in pages:
            try:
                page = list(self._page(query, first))
            except BlockedError:
                raise
            except Exception:
                if out:
                    break          # 第二页挂了不影响第一页的成绩
                raise
            for r in page:
                key = r.url.split("?")[0]
                if key in seen:
                    continue
                seen.add(key)
                out.append(r)
                if len(out) >= max_results:
                    return out
        return out


# 百度 2026 版结果卡片把摘要放进了带哈希后缀的 class（summary-gap_ / summary-text_），
# 旧版是 <span class="content-right_...">；只认旧 class 时每条结果的摘要都是空串，
# 搜索层等于没给摘要，票价这类"标题+摘要就带答案"的查询只能干抓正文。
_BAIDU_SNIP_PATS = (
    r'<span class="content-right_[^"]*">(.*?)</span>',
    r'<div[^>]*class=["\'][^"\']*summary-(?:gap|text)_[^"\']*["\'][^>]*>(.*?)</div>',
    r'<div[^>]*class=["\'][^"\']*\bc-abstract\b[^"\']*["\'][^>]*>(.*?)</div>',
)


def _baidu_snippet(blk: str) -> str:
    for pat in _BAIDU_SNIP_PATS:
        m = re.search(pat, blk, re.S)
        if m:
            t = re.sub(r"\s+", " ", _strip(m.group(1))).strip()
            if t:
                return t
    return ""


class BaiduSearch:
    """百度网页搜索：先拿首页 cookie 再搜，否则机房 IP 直接甩安全验证页。

    实测：直接 GET /s 会被甩到 ds_svcp 验证页（HTTP 200、三千字、零结果）；
    先 GET 首页种 BAIDUID cookie、带完整浏览器头（Referer/Accept）、隔约 0.5s
    再搜，稳定回 8~9 条相关结果。结果是 baidu.com/link?url= 跳转链接，交给
    rag_kb.resolve_link 解析成真实 URL 再抓正文。
    """

    name = "baidu"
    _FULL = dict(UA, Accept="text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                 Referer="https://www.baidu.com/", Connection="keep-alive")

    def search(self, query: str, max_results: int = 8) -> list[SearchResult]:
        s = requests.Session()
        s.get("https://www.baidu.com/", headers=self._FULL, timeout=12)
        time.sleep(0.5)
        r = s.get("https://www.baidu.com/s", params={"wd": query, "ie": "utf-8"},
                  headers=self._FULL, timeout=12)
        r.raise_for_status()
        if _blocked(r):
            raise BlockedError("baidu 返回安全验证页")
        out: list[SearchResult] = []
        # 百度结果标题都在 <h3 ...><a href> 里；按 <h3 切块逐块取链接和摘要。
        for blk in re.split(r"<h3", r.text)[1:]:
            m = re.search(r'[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', blk, re.S)
            if not m:
                continue
            url = html_lib.unescape(m.group(1))
            title = _strip(m.group(2))
            snippet = _baidu_snippet(blk)
            if title and _ok_url(url):
                out.append(SearchResult(title, url, snippet))
            if len(out) >= max_results:
                break
        return out


class TavilySearch:
    name = "tavily"

    def __init__(self, api_key: str):
        self.api_key = api_key

    def search(self, query: str, max_results: int = 8, *,
               depth: str = "basic", include_raw_content: bool = False) -> list[SearchResult]:
        payload = {"api_key": self.api_key, "query": query,
                   "max_results": max_results, "search_depth": depth}
        if include_raw_content:
            payload["include_raw_content"] = True
        resp = requests.post("https://api.tavily.com/search", json=payload, timeout=30)
        resp.raise_for_status()
        return [SearchResult(r.get("title", ""), r.get("url", ""), r.get("content", ""),
                             channel="tavily", raw=(r.get("raw_content") or ""))
                for r in resp.json().get("results", [])]


_CHAIN: list | None = None

# 全局并发闸门：导出比价会同时发十几条搜索（4 景点 × 查价+携程+点评），
# 不限流时百度单条从 ~1s 拖到 5~6s 甚至触发验证码，总耗时反而更长。
# 限成 4 路后总时间只取决于 查询数/4，单条稳定在 1s 上下。
_SEARCH_GATE = threading.BoundedSemaphore(max(1, int(get("GDT_SEARCH_CONCURRENCY") or 4)))


def _build_chain() -> list:
    chain: list = []
    if get("TAVILY_API_KEY"):
        chain.append(TavilySearch(get("TAVILY_API_KEY")))
    chain += [BaiduSearch(), SogouSearch(), So360Search(), BingSearch()]
    return chain


def _chain() -> list:
    """按优先级排好的搜索通道，第一次用到时才建。"""
    global _CHAIN
    if _CHAIN is None:
        _CHAIN = _build_chain()
    return _CHAIN


def online_search(query: str, max_results: int = 8) -> list[SearchResult]:
    """依优先级尝试各通道，任一成功即返回。

    被验证码拦下的通道、以及连续空手而归的通道会进冷却，冷却期内直接跳过——
    搜狗和 360 对本机 IP 全是验证码页，不跳过的话每搜一次白等三秒。
    """
    for p in _chain():
        if _cooling(p.name):
            continue
        try:
            with _SEARCH_GATE:
                results = p.search(query, max_results)
        except BlockedError:
            _note_failure(p.name, immediate=True)   # 验证码页：本轮别再浪费第二次
            continue
        except Exception:
            _note_failure(p.name)
            continue
        if results:
            _note_success(p.name)
            return results
        _note_failure(p.name)      # 200 但一条都解析不出来，同样算这个通道不行
    return []


def _reset_breakers() -> None:
    """测试用：清空熔断状态。"""
    with _BREAK_LOCK:
        _BREAKER.clear()


def multi_search(query: str, max_results: int = 8, *, use_tavily: bool = True,
                 tavily_depth: str = "basic", tavily_raw: bool = False,
                 channels: tuple[str, ...] = ("baidu", "sogou", "so360", "bing"),
                 ) -> tuple[list[SearchResult], dict]:
    """查询词同时打多个通道，合并去重后返回 (结果, 各通道条数统计)。

    和 online_search 的"任一通道成功就返回"不同：补库要多来源，这里各通道
    并行发一次，结果按 URL 去重合并（重复的保留更长摘要/正文）。
    每个通道调用都过全局搜索闸门，避免页面抓取线程一多把百度/360 打到验证码。
    """
    chans: list = []
    if use_tavily and get("TAVILY_API_KEY") and not _cooling("tavily"):
        chans.append((TavilySearch(get("TAVILY_API_KEY")),
                      {"depth": tavily_depth, "include_raw_content": tavily_raw}))
    table = {"baidu": BaiduSearch, "sogou": SogouSearch,
             "so360": So360Search, "bing": BingSearch}
    for nm in channels:
        if nm in table and not _cooling(nm):
            chans.append((table[nm](), {}))
    stats: dict = {}
    if not chans:
        return [], stats
    stats_lock = threading.Lock()

    def _one(item):
        p, kw = item
        try:
            with _SEARCH_GATE:
                rs = p.search(query, max_results, **kw)
        except BlockedError:
            _note_failure(p.name, immediate=True)
            with stats_lock:
                stats[p.name] = "blocked"
            return []
        except Exception as e:
            _note_failure(p.name)
            with stats_lock:
                stats[p.name] = f"err:{type(e).__name__}"
            return []
        if rs:
            _note_success(p.name)
        else:
            _note_failure(p.name)
        for r in rs:
            r.channel = p.name
        with stats_lock:
            stats[p.name] = len(rs)
        return rs

    with ThreadPoolExecutor(max_workers=len(chans)) as ex:
        batches = list(ex.map(_one, chans))
    merged: list[SearchResult] = []
    index: dict[str, int] = {}
    for batch in batches:
        for r in batch:
            key = (r.url or "").split("?")[0].rstrip("/").lower()
            if not key:
                continue
            if key in index:
                old = merged[index[key]]
                if len(r.snippet) > len(old.snippet):
                    old.snippet = r.snippet
                if len(r.raw) > len(old.raw):
                    old.raw = r.raw
                continue
            index[key] = len(merged)
            merged.append(r)
    return merged, stats


# ---------------------------------------------------------------- 场景封装
GUIDE_SITES = [("小红书", "xiaohongshu.com"), ("马蜂窝", "mafengwo.cn"),
               ("携程社区", "you.ctrip.com"), ("知乎", "zhihu.com")]

FOOD_WORDS = ("美食", "吃", "菜", "餐厅", "小吃", "老字号", "味道", "必吃", "推荐")


def search_food_online(city: str, max_results: int = 6) -> list[SearchResult]:
    """联网搜索城市美食（多查询合并去重 + 相关性过滤）。"""
    merged: list[SearchResult] = []
    seen: set[str] = set()
    for qi, q in enumerate((f"{city}必吃美食 本地人推荐", f"{city}美食攻略 小吃")):
        for r in online_search(q, max_results):
            key = r.url.split("?")[0]
            text = r.title + r.snippet
            if key in seen or not any(w in text for w in FOOD_WORDS):
                continue
            seen.add(key)
            merged.append(r)
        if len(merged) >= max_results or (qi == 0 and len(merged) >= 3):
            break
    return merged[:max_results]


def search_guides_online(spot_name: str, max_results: int = 8) -> tuple[list[SearchResult], list[tuple[str, str]]]:
    """联网搜索景点攻略（多查询 + 站内定向 + 相关性过滤）。

    返回 (结果列表, [(平台名, 站内搜索链接)])。
    """
    merged: list[SearchResult] = []
    seen: set[str] = set()

    def _relevant(r: SearchResult) -> bool:
        text = r.title + r.snippet
        core = spot_name[:2] if len(spot_name) > 3 else spot_name
        # 关键词放宽：除原有词外，也接受十大必玩、必去等攻略类表述。
        return (spot_name in text) or (core in text and any(
            w in text for w in ("攻略", "门票", "游玩", "开放", "交通", "怎么",
                                "景点", "必去", "路线", "一日游", "住宿", "打卡")))

    # 站点定向查询只在通用查询几乎无结果时发一条，避免重复请求。
    queries = [f"{spot_name} 旅游攻略 门票 避坑", f"{spot_name} 景点 路线 一日游"]
    for qi, q in enumerate(queries):
        for r in online_search(q, 8):
            key = r.url.split("?")[0]
            if key not in seen and _relevant(r):
                seen.add(key)
                merged.append(r)
        if len(merged) >= max_results or (qi == 0 and len(merged) >= 3):
            break          # 第一条查询就够用了，别为同一份结果再等一遍
    if len(merged) < 2:
        for r in online_search(f"site:mafengwo.cn {spot_name} 攻略", 5):
            key = r.url.split("?")[0]
            if key not in seen and _relevant(r):
                seen.add(key)
                merged.append(r)
    site_links = [
        ("小红书", f"https://www.xiaohongshu.com/search_result?keyword={quote_plus(spot_name + ' 攻略')}"),
        ("马蜂窝", f"https://www.mafengwo.cn/search/q.php?q={quote_plus(spot_name)}"),
        ("携程攻略", f"https://you.ctrip.com/place/{quote_plus(spot_name)}.html"),
    ]
    return merged[:max_results], site_links


def format_food(city: str, online: list[SearchResult], summary: str, offline_line: str) -> str:
    from .data_food import CITY_FOOD
    parts = [f"🍜 {city} 美食推荐\n"]
    if summary:
        parts.append("**要点总结**")
        parts.append(summary)
    if online:
        parts.append("\n**联网攻略精选**")
        parts.extend(f"  {i}. {r.title}\n     {r.brief()}\n     {r.url}"
                     for i, r in enumerate(online[:4], 1))
    parts.append(f"\n**本地食库** {offline_line}")
    if city in CITY_FOOD and CITY_FOOD[city]["streets"]:
        parts.append(f"**觅食街区** {'、'.join(CITY_FOOD[city]['streets'][:3])}")
    parts.append(f"**到店觅食** 美团美食：https://cn.bing.com/search?q={quote_plus(city + ' 美食')}%20site%3Ameituan.com")
    if not online:
        parts.append("\n（当前未能联网，仅展示内置数据）")
    return "\n".join(parts)

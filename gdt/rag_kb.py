# RAG 知识库：攻略抓取入库、分块、BM25 + 向量混合检索与带引用问答
"""RAG 知识库：把社交平台攻略文章抓取入库 → 分块 → BM25 检索 → 带引用问答。

流程：
1) build: 对每个景点跑攻略搜索 → 解析搜狗/360 跳转链接拿到真实文章 URL
   → 抓正文（平台风控的自动跳过）→ 300字/块 切分 → 追加写入 kb/docs.jsonl；
2) query: BM25（中文字符二元组 + 英文词）检索相关块；
3) answer: 把检索块作为上下文交给 LLM 生成带 [来源] 引用的回答；
   无 LLM 时直接返回最相关的原文块（高亮来源）。

平台可达性（实测网络）：微信公众号文章/B站专栏/本地宝/今日头条 可抓；
小红书/知乎 有登录墙，入库时自动跳过，但仍保留其搜索页直达链接。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass
from urllib.parse import urlparse

import requests

from .config import PROJECT_ROOT, get
from .data_spots import BY_CITY, match_spot, match_spots_in_text
from .search import online_search, _ok_url
from .summarizer import get_llm

KB_DIR = PROJECT_ROOT / "kb"
DOCS_PATH = KB_DIR / "docs.jsonl"

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
      "Accept-Language": "zh-CN,zh;q=0.9"}

PLATFORM_CN = {
    "xiaohongshu.com": "小红书", "mafengwo.cn": "马蜂窝", "you.ctrip.com": "携程攻略",
    "ctrip.com": "携程", "zhihu.com": "知乎", "bilibili.com": "哔哩哔哩",
    "mp.weixin.qq.com": "微信公众号", "163.com": "网易", "sohu.com": "搜狐",
    "qq.com": "腾讯", "头条": "今日头条", "douyin.com": "抖音", "dianping.com": "大众点评",
    "gz-cmc.com": "花城+", "visitgd.com": "广东文旅", "bendibao.com": "本地宝",
}
# JS 壳/登录墙站点：默认不抓正文（结果里仍保留链接）。
# 配置对应 .env Cookie（浏览器 F12 复制）后可解锁抓取。
COOKIE_ENV = {"xiaohongshu.com": "XHS_COOKIE", "mafengwo.cn": "MFW_COOKIE",
              "zhihu.com": "ZHIHU_COOKIE"}
# 站点级屏蔽（按 host 后缀判断）：搜索引擎自己、图片搜索、视频聚合都是 JS 壳，
# 图片搜索结果页等只有导航和图注，不能只靠字数过滤。
JS_SHELL_HOSTS = ("toutiao.com", "ai.so.com", "image.so.com", "so.com",
                  "360kan.com", "sogou.com", "bing.com", "ctrip.com", "trip.com",
                  "weibo.com", "douyin.com", "360.cn")


def _host_skip(url: str) -> bool:
    """是否跳过正文抓取：JS 壳站一律跳；登录墙站无 Cookie 也跳。"""
    from .config import get
    host = urlparse(url).netloc.lower()
    for h in JS_SHELL_HOSTS:
        if host == h or host.endswith("." + h):
            return True
    for dom, env in COOKIE_ENV.items():
        if dom in host:
            return not get(env)
    return False


def _headers_for(url: str) -> dict:
    from .config import get
    h = dict(UA)
    host = urlparse(url).netloc.lower()
    for dom, env in COOKIE_ENV.items():
        if dom in host and get(env):
            h["Cookie"] = get(env)
            h["Referer"] = f"https://www.{dom.split('.')[0] if '.' in dom else dom}.com/"
    return h


def platform_of(url: str) -> str:
    host = urlparse(url).netloc.lower()
    for key, name in PLATFORM_CN.items():
        if key in host:
            return name
    # 本地宝等二级域名
    if "bendibao" in host:
        return "本地宝"
    return host.split(".")[-2] if host.count(".") >= 1 else host


# ------------------------------------------------------------------ 抓取
def resolve_link(url: str) -> str | None:
    """解析搜狗/360/百度的跳转链接 → 真实文章 URL。"""
    try:
        r = requests.get(url, headers=UA, timeout=10, allow_redirects=True)
        final = r.url
        if final and not any(e in final for e in ("sogou.com", "so.com/link", "bing.com",
                                                "baidu.com/link", "image.baidu.com",
                                                "wappass.baidu.com")):
            return final
        m = (re.search(r'window\.location\.replace\("([^"]+)"\)', r.text)
             or re.search(r'location\.href\s*=\s*"([^"]+)"', r.text)
             or re.search(r'http-equiv="refresh"\s+content="\d+;\s*url=([^"]+)"', r.text))
        if m:
            real = m.group(1)
            if not any(e in real for e in ("sogou.com", "so.com/link", "baidu.com/link")):
                return real
    except Exception:
        pass
    return None


def _decode_html(raw: bytes, ctype: str) -> str:
    """按页面自己声明的 charset 解码。

    requests 只看响应头，站点常把 charset 写在 <meta> 里、响应头只给
    `text/html`，于是被当成 ISO-8859-1，中文全成乱码——本地宝移动版就是这样，
    "免费预约"抓到了却过不了标题关。这里先读 <meta charset>，再回退到
    GB18030 / UTF-8；声明 GBK 实际发 UTF-8 的站也认得出（解不出中文就换一种）。
    """
    head = raw[:2048].decode("latin-1", "ignore").lower()
    m = re.search(r'charset=["\']?([a-z0-9_-]+)', ctype.lower() + " " + head)
    enc = (m.group(1) if m else "utf-8").replace("gb2312", "gb18030").replace("gbk", "gb18030")
    if enc not in ("utf-8", "utf8", "gb18030"):
        enc = "utf-8"
    text = raw.decode(enc, errors="ignore")
    # 声明 GBK 实际发 UTF-8（或反之）：中文数量明显不对就换另一种再试
    cjk = len(re.findall(r"[\u4e00-\u9fa5]", text[:4000]))
    if cjk < 20:
        other = "utf-8" if enc == "gb18030" else "gb18030"
        alt = raw.decode(other, errors="ignore")
        if len(re.findall(r"[\u4e00-\u9fa5]", alt[:4000])) > cjk:
            text = alt
    return text[:600_000]


# 本地宝：桌面版一律回 HTTP 202 + JS 挑战（反爬），同路径移动版（m.*）才给正文；
# 移动版有 IP 限速，连发会被 302 到 /challenge?reason=rate，请求间隔需至少 60 秒。
_BDB_GAP = 60.0
_BDB_LAST = [0.0]


def _bdb_mobile_url(url: str) -> str | None:
    """本地宝桌面版 URL → 同路径移动版；不是本地宝桌面版返回 None。"""
    from urllib.parse import urlparse as _up
    p = _up(url)
    host = p.netloc.lower()
    if "bendibao.com" in host and not host.startswith("m."):
        return p._replace(netloc="m." + host).geturl()
    return None


def _bdb_pace() -> None:
    wait = _BDB_LAST[0] + _BDB_GAP - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _BDB_LAST[0] = time.monotonic()


def extract_article_detail(url: str, *, pace: bool = True) -> tuple[dict | None, str]:
    """抓正文，顺带给出失败原因（给构建报告用，别笼统写"跳过"）。

    返回 (文章, "") 或 (None, 原因)。原因分三种：站点风控/JS 壳、请求层失败、
    抽出来不足 250 字——这三种在报告里要能分开看，才知道该换站点还是换查询。
    pace=False 时不等待本地宝的 60s 间隔（交互式实时查价不能让用户干等一分钟；
    撞上限速会返回"请求失败（本地宝限速）"，由调用方换下一个候选）。
    """
    if _host_skip(url):
        return None, "站点风控/JS 壳，未抓正文"
    bdb = "bendibao.com" in urlparse(url).netloc.lower()
    if bdb:
        url = _bdb_mobile_url(url) or url
    try:
        if bdb and pace:
            _bdb_pace()
        r = requests.get(url, headers=_headers_for(url), timeout=12)
        ctype = r.headers.get("Content-Type", "")
        if r.status_code != 200:
            if "/challenge" in r.url:
                return None, "请求失败（本地宝限速）"
            return None, f"HTTP {r.status_code}"
        if "text/html" not in ctype:
            return None, "返回的不是 HTML"
        # 本地宝的移动版（m.bendibao.com/mip/...）声明 GBK、实际常是 UTF-8，
        # requests 猜错编码后标题全是乱码，标题关一过就被拒，正文也白抓。
        html = _decode_html(r.content, ctype)
    except Exception as e:                  # 超时/连接重置都算这一站失败
        return None, f"请求失败（{type(e).__name__}）"
    body = re.sub(r"<(script|style|noscript|svg|iframe)[^>]*>.*?</\1>", " ", html, flags=re.S | re.I)
    body = re.sub(r"<(nav|header|footer|aside)[^>]*>.*?</\1>", " ", body, flags=re.S | re.I)
    tm = re.search(r"<title[^>]*>(.*?)</title>", body, re.S | re.I) or \
        re.search(r'property="og:title"\s+content="([^"]+)"', body)
    title = re.sub(r"<[^>]+>", "", tm.group(1)).strip()[:80] if tm else ""
    paras: list[str] = []
    # 优先在 <article> 容器内抽取（避开站点导航/推荐位噪声）
    am = re.search(r"<article[^>]*>(.*?)</article>", body, re.S | re.I)
    scope = am.group(1) if am else body
    for p in re.findall(r"<p[^>]*>(.*?)</p>", scope, flags=re.S | re.I):
        text = re.sub(r"<[^>]+>", "", p)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) >= 40 and not any(j in text for j in _NAV_JUNK):
            paras.append(text)
    text = "\n".join(paras)
    if len(text) < 250:  # p 标签太少，退化为全文密度抽取
        whole = re.sub(r"<[^>]+>", " ", body)
        whole = re.sub(r"\s+", " ", whole)
        lines = [ln.strip() for ln in whole.split("。") if len(ln.strip()) > 30]
        text = "。".join(ln for ln in lines if not any(j in ln for j in _NAV_JUNK))[:6000]
    if len(text) < 250:
        return None, f"正文抽不出（仅 {len(text)} 字）"
    return {"title": title or urlparse(url).path[-40:], "text": text[:20000]}, ""


_NAV_JUNK = ("用户协议", "个人信息保护", "查看更多", "热门文章", "最新文章", "登录",
             "注册", "下载App", "客户端", "版权声明", "联系我们", "网站地图",
             "相关推荐", "猜你喜欢", "点击查看", "展开全文")


def _chunk(text: str, size: int = 300, overlap: int = 60) -> list[str]:
    chunks, i = [], 0
    while i < len(text):
        ch = text[i:i + size]
        # 分块级噪声过滤：导航/列表块（多个噪声词或超短词密集）不入库
        junk_hits = sum(ch.count(j) for j in _NAV_JUNK)
        cn_chars = len(re.findall(r"[\u4e00-\u9fa5]", ch))
        short_tokens = len(re.findall(r"[\u4e00-\u9fa5]{2,4}\s{1,3}[\u4e00-\u9fa5]{2,4}\s{1,3}", ch))
        if junk_hits <= 1 and cn_chars >= 60 and short_tokens <= 4:
            chunks.append(ch)
        i += size - overlap
    return chunks[:24]


# 词典/读音/翻译类页面标题里也有景点名，但正文是释义词条，进了库只会污染检索
_JUNK_TITLE = ("词典", "字典", "读音", "拼音", "造句", "翻译", "字义", "意思",
               "解释", "英文", "作文", "怎么读", "笔顺")


def _norm(s: str) -> str:
    return re.sub(r"[\s，。、,.;；:：!！?？·\-—_（）()【】\[\]“”\"'’]+", "", s or "")


def title_matches_spot(title: str, spot_name: str) -> bool:
    """标题必须点得出这个景点，且不是词典/读音那类词条。

    以前只按查询词收文章，搜索给什么就入什么：库里混进了 zdic、hanyuguoxue
    这类词典站（标题是"丹霞山的意思_丹霞山的解释"），问门票也会被召回来。
    """
    title = title or ""
    if any(j in title for j in _JUNK_TITLE):
        return False
    t, n = _norm(title), _norm(spot_name)
    if not t or not n:
        return False
    if n in t:
        return True
    # 标题写的是简称/别名也算点名：琶醍、日月贝这类全称很长的点，攻略标题
    # 大多只用简称。2 字别名只对超长全名（≥10 字）生效，避免"长隆""东门"
    # "祖庙"这类短全名配短别名的通用词把无关文章收进来。
    spot, _ = match_spot(spot_name)
    if spot:
        for alias in (spot.name, *spot.aliases):
            a = _norm(alias)
            if a == n or len(a) < 2:
                continue
            if a in t and (len(a) >= 3 or len(n) >= 10):
                return True
    # 全称太长时退一步看模糊匹配：如"广州长隆野生动物园全攻略"对"长隆野生动物世界"
    m, _ = match_spot(title)
    return bool(m and m.name == spot_name)


def _extract_retry(url: str) -> tuple[dict | None, str]:
    """单站失败只重试一次：第一次多半是抖动，第二次还不行就是这站抓不了。"""
    art, reason = extract_article_detail(url)
    if art or reason.startswith("站点风控") or "限速" in reason:
        return art, reason
    art2, reason2 = extract_article_detail(url)
    return art2, reason2 or reason


# ------------------------------------------------------------ 地域归属与去重
# 收录景点全在广东，但同名景点外地也有：洛阳白云山、张掖丹霞、桂林七星岩。
# 只靠标题里的景点名，外地的照样能过标题关，问"白云山看日出"top3 全是洛阳住宿。
PROVINCES = ("北京", "天津", "河北", "山西", "内蒙古", "辽宁", "吉林", "黑龙江",
             "上海", "江苏", "浙江", "安徽", "福建", "江西", "山东", "河南", "湖北",
             "湖南", "广西", "海南", "重庆", "四川", "贵州", "云南", "西藏", "陕西",
             "甘肃", "青海", "宁夏", "新疆", "香港", "澳门", "台湾")
# 不写省也会出现的外地同名城市（标题里带上就判为串坑）
FOREIGN_CITY_HINTS = {"白云山": ("洛阳",), "丹霞山": ("张掖",), "七星岩": ("桂林",)}
# 外地同名景点独有的地标：广州白云山的主峰是摩星岭，玉皇顶/九龙瀑布/驼峰瀑布
# 都在洛阳白云山；只靠省名挡不住这种通篇不提"河南"的游记。
FOREIGN_ANCHORS = {"白云山": ("玉皇顶", "九龙瀑布", "驼峰瀑布", "嵩县",
                              "中原第一峰", "洛阳白云山", "玉皇阁", "玉皇殿")}
# 同名景点的"自家地标"：白云山必须出现广州/摩星岭这类线索才算广州那座。
# 只判"没有外地线索"不够——洛阳攻略被切块后，剩下的块可能一句外地地名都不提。
POSITIVE_ANCHORS = {"白云山": ("广州", "摩星岭", "白云区", "云台花园", "珠江")}
GD_CITIES = tuple(BY_CITY)


def norm_url(url: str) -> str:
    """URL 归一：去掉协议、www./m.、尾斜杠和 utm 参数，http/https 视为同一篇。"""
    url = (url or "").strip()
    if not url:
        return ""
    p = urlparse(url if "://" in url else "http://" + url)
    host = p.netloc.lower()
    for pre in ("www.", "m."):
        if host.startswith(pre):
            host = host[len(pre):]
    query = "&".join(sorted(x for x in p.query.split("&")
                            if x and not x.lower().startswith(("utm_", "from=", "spm="))))
    return f"{host}{p.path.rstrip('/')}" + (f"?{query}" if query else "")


def _own_hints(spot_name: str) -> set[str]:
    """这个景点所在的省/市，用来判断文章是不是同名的外地景点。

    区县不进这份线索：白云山在"白云区"，而"洛阳白云山"标题里也有"白云"，
    拿区名当线索会把外地同名景点当成自己人。
    """
    hints = {"广东"}
    spot, _ = match_spot(spot_name)
    if spot:
        hints.add(spot.city)
    return hints


def region_ok(spot_name: str, title: str, text: str = "") -> bool:
    """按省市归属挡掉同名的外地景点：标题写了别的省/同名外地城市，直接拒。

    正文里出现外地省份、且通篇没有本省本市线索的也拒（外地的旅游攻略常整篇
    不提"广东/广州"）。本地文章顺带提一句外省对比不受影响——只要有本市线索。
    """
    own = _own_hints(spot_name)
    title = title or ""
    own_anchors = POSITIVE_ANCHORS.get(spot_name) or ()
    own_signal = any(h in title or h in text for h in own) or \
        any(a in title or a in text for a in own_anchors)
    foreign_anchors = FOREIGN_ANCHORS.get(spot_name, ())
    if any(a in title for a in foreign_anchors):
        return False
    # 正文提到外地地标、但全篇没有本地线索，基本就是外地那篇；本地攻略顺带
    # 对比一句"比洛阳白云山矮"不算（有广州/摩星岭就放行）。
    if any(a in text for a in foreign_anchors) and not own_signal:
        return False
    if own_anchors and not own_signal:
        return False
    head = f"{title} {text[:400]}"
    own_in_head = any(h in head for h in own)
    # 景点名本身带外省字样不算外地线索：广州"北京路"里的"北京"是自己名字的一部分，
    # 先把景点名和别名从待扫文本里抠掉再查省名/外地城市，不然广州北京路全被误拒。
    spot, _ = match_spot(spot_name)
    names = sorted({spot_name, *( [spot.name, *spot.aliases] if spot else [] )},
                   key=len, reverse=True)

    def _blind(s: str) -> str:
        for n in names:
            if n:
                s = s.replace(n, "")
        return s

    title_scan = _blind(title)
    for city in FOREIGN_CITY_HINTS.get(spot_name, ()):
        if city in title_scan and not any(h in title for h in own):
            return False
    if any(p in title_scan and p not in own for p in PROVINCES):
        return False
    if not own_in_head and any(p in _blind(text[:600]) and p not in own for p in PROVINCES):
        return False
    return True


def _text_key(spot: str, text: str) -> str:
    return spot + "|" + hashlib.md5((text or "").strip().encode("utf-8")).hexdigest()


def clean_kb(verbose: bool = True) -> str:
    """清掉库里已有的脏数据：外地同名景点、词典页、同一 URL/同一块的重复。

    重复有两种：同一篇被换个协议（http/https）又收一次（西樵山 6 块变 12 块），
    以及整篇被重复抓取。按（归一 URL + 块正文）判重，保留首份，ID 不动——向量
    里已算过的不用重算，重算由 rebuild_embeddings() 单独做。
    """
    started = time.monotonic()
    if not DOCS_PATH.exists():
        return "知识库为空，没有可清理的内容"
    rows = [json.loads(l) for l in DOCS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    before, before_art = len(rows), len({norm_url(r.get("url", "")) for r in rows})
    keep: list[dict] = []
    seen: set[tuple[str, str, str]] = set()
    reasons: Counter[str] = Counter()
    # 先按文章归组再判地域：正文切成多块后，外地锚点可能只落在其中一两块，
    # 逐块判会把同一篇洛阳攻略的其余块留在库里。整篇看过再决定丢不丢。
    groups: OrderedDict = OrderedDict()
    for r in rows:
        gkey = (r.get("spot", ""), norm_url(r.get("url", "")) or r.get("id", ""))
        groups.setdefault(gkey, []).append(r)
    for (_spot, _u), items in groups.items():
        title = items[0].get("title", "") or ""
        full_text = " ".join(x.get("text", "") or "" for x in items)
        # 只管词典页：标题里带"意思/读音/造句"的整篇删；景点名写法差异
        # （"长隆野生动物园"对"长隆野生动物世界"）不在清理范围，别误伤正文。
        if any(j in title for j in _JUNK_TITLE):
            reasons["词典/读音页"] += len(items)
            continue
        if not region_ok(_spot, title, full_text):
            reasons["非广东同名景点"] += len(items)
            continue
        for r in items:
            key = (r.get("spot", ""), norm_url(r.get("url", "")),
                   _text_key(r.get("spot", ""), r.get("text", "")))
            if key in seen:
                reasons["同一 URL/同一块重复"] += 1
                continue
            seen.add(key)
            keep.append(r)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup = DOCS_PATH.with_name(f"docs.jsonl.bak_clean_{stamp}")
    shutil.copy2(DOCS_PATH, backup)
    tmp = DOCS_PATH.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8")
    tmp.replace(DOCS_PATH)
    global _INDEX, _INDEX_MTIME
    _INDEX, _INDEX_MTIME = None, None
    after_art = len({norm_url(r.get("url", "")) for r in keep})
    out = (f"🧹 知识库清理：{before} 块 / {before_art} 篇 → {len(keep)} 块 / {after_art} 篇，"
           f"耗时 {time.monotonic() - started:.1f}s\n备份：{backup}")
    if reasons:
        out += "\n删除原因：\n" + "\n".join(f"  {k}：{v} 块" for k, v in reasons.most_common())
    if verbose:
        print(out)
    return out


def build_kb(spot_names: list[str], per_spot: int = 6,
             budget_s: float | None = None,
             queries_map: dict[str, list[str]] | None = None,
             require_words: dict[str, list[list[str]]] | None = None,
             require_title_words: dict[str, list[list[str]]] | None = None) -> str:
    """为一批景点抓取攻略文章入库。返回构建报告文本。

    增量：库里已有 ≥per_spot 篇的景点直接跳过，只补差额。
    收稿口径：标题必须点得出该景点（且不是词典词条）、正文 ≥250 字；抓不下来
    的按站点记原因，不在报告里含糊成"跳过"。
    budget_s：整轮软截止（秒），到点不再开新景点，剩下的照实写进报告。
    queries_map：按景点换问法（补"怎么去/最佳季节"这类缺口时用），没给就走默认三条。
    require_words：按景点给词组（list[list[str]]），每组至少一个词要出现在
    标题+正文里，否则不收——补"看日出"这类题时挡掉只提一句的泛攻略。
    require_title_words：同上，但只查标题，用来强制标题本身也点出主题。
    """
    started = time.monotonic()
    KB_DIR.mkdir(exist_ok=True)
    existing_urls: set[str] = set()
    covered: dict[str, set[str]] = {}
    seen_chunks: set[str] = set()
    if DOCS_PATH.exists():
        for line in DOCS_PATH.read_text(encoding="utf-8").splitlines():
            try:
                doc = json.loads(line)
                u = norm_url(doc["url"])
                existing_urls.add(u)
                covered.setdefault(doc.get("spot") or "", set()).add(u)
                seen_chunks.add(_text_key(doc.get("spot") or "", doc.get("text") or ""))
            except Exception:
                pass
    report: list[str] = []
    skipped: list[str] = []
    domains: Counter[str] = Counter()
    total_new = 0
    touched = 0
    for name in spot_names:
        if budget_s is not None and time.monotonic() - started > budget_s:
            report.append(f"  {name}：本轮时间到，未抓（下轮接着来）")
            continue
        spot, _ = match_spot(name)
        spot_name = spot.name if spot else name
        # 已够篇数则跳过搜索；差几篇只补几篇。
        have = len(covered.get(spot_name, ()))
        if have >= per_spot:
            report.append(f"  {spot_name}：库里已有 {have} 篇，跳过")
            continue
        need = per_spot - have
        # 三条查询：360 一路每次只回 3~4 条，换措辞能多捞几条；Bing 对这个 IP
        # 基本无视 site:/引号，再多发就是重复结果 + 多等时间。
        queries = (queries_map or {}).get(spot_name) or [
            f"{spot_name} 攻略 门票 交通 游玩",
            f"{spot_name} 旅游攻略 住宿 美食 避坑",
            f"{spot_name} 一日游 怎么玩 值得去吗"]
        candidates: list = []
        seen_t: set[str] = set()
        for q in queries:
            for r in online_search(q, 8):
                key = r.title[:24]
                if key not in seen_t:
                    seen_t.add(key)
                    candidates.append(r)
            # 候选够挑就别把查询全发完：30 个景点很吃时间
            if len(candidates) >= need + 6:
                break
        got = 0
        attempts = 0
        for r in candidates:
            if got >= need or attempts >= need * 4 + 6:
                break
            real = resolve_link(r.url) if ("/link" in r.url) else r.url
            if not real:
                skipped.append(f"{spot_name}｜跳转解析失败｜{r.url[:60]}")
                continue
            if not _ok_url(real):
                # 跳转解析后落到百科/图片等噪声站（百度链接常指向百度百科），照样拒
                skipped.append(f"{spot_name}｜{platform_of(real)}：噪声站点｜{real[:80]}")
                continue
            nu = norm_url(real)
            if nu in existing_urls:
                continue
            if _host_skip(real):
                skipped.append(f"{spot_name}｜{platform_of(real)}：站点风控/JS 壳｜{real[:80]}")
                continue
            attempts += 1
            art, reason = _extract_retry(real)
            if not art:
                skipped.append(f"{spot_name}｜{platform_of(real)}：{reason}｜{real[:80]}")
                continue
            if not title_matches_spot(art["title"], spot_name):
                skipped.append(f"{spot_name}｜标题对不上：{art['title'][:44]}｜{real[:60]}")
                continue
            if not region_ok(spot_name, art["title"], art["text"]):
                # 同名不同地：标题点得出景点也算串坑，按省市归属挡掉
                skipped.append(f"{spot_name}｜非广东同名景点：{art['title'][:40]}｜{real[:60]}")
                continue
            req = (require_words or {}).get(spot_name) or []
            title_req = (require_title_words or {}).get(spot_name) or []
            if any(not any(w in (art["title"] + art["text"]) for w in group) for group in req) or \
                    any(not any(w in art["title"] for w in group) for group in title_req):
                skipped.append(f"{spot_name}｜正文/标题缺必需内容：{art['title'][:40]}｜{real[:60]}")
                continue
            platform = platform_of(real)
            written = 0
            for ci, ch in enumerate(_chunk(art["text"])):
                ck = _text_key(spot_name, ch)
                if ck in seen_chunks:       # 整篇重复 / 同块重复，只留一份
                    continue
                seen_chunks.add(ck)
                doc = {"id": f"{spot_name}#{len(existing_urls)}-{ci}",
                       "spot": spot_name, "platform": platform,
                       "title": art["title"], "url": real, "text": ch}
                DOCS_PATH.open("a", encoding="utf-8").write(
                    json.dumps(doc, ensure_ascii=False) + "\n")
                written += 1
            if not written:
                skipped.append(f"{spot_name}｜与库内重复：{art['title'][:40]}｜{real[:60]}")
                continue
            existing_urls.add(nu)
            domains[urlparse(real).netloc.lower() or platform] += 1
            got += 1
            total_new += 1
        touched += 1
        report.append(f"  {spot_name}：新增 {got} 篇 / 需要 {need} 篇")
    n_chunks = sum(1 for _ in DOCS_PATH.open(encoding="utf-8")) if DOCS_PATH.exists() else 0
    elapsed = time.monotonic() - started
    head = (f"📚 知识库构建完成：新增 {total_new} 篇文章，库内共 {n_chunks} 个文本块，"
            f"耗时 {elapsed:.1f}s（本轮处理 {touched} 个景点）")
    src = "\n".join(f"  {dom}：{n} 篇" for dom, n in domains.most_common()) or "  （本轮没有新增来源）"
    out = head + "\n按景点：\n" + "\n".join(report) + "\n按来源域名：\n" + src
    if skipped:
        out += f"\n跳过 {len(skipped)} 条（按景点记原因，最多列 40 条）：\n" + \
               "\n".join(f"  - {s}" for s in skipped[:40])
    return out


# ------------------------------------------------------------------ 检索
@dataclass
class Chunk:
    id: str
    spot: str
    platform: str
    title: str
    url: str
    text: str
    score: float = 0.0


class BM25:
    def __init__(self, docs: list[dict]):
        self.docs = docs
        self.doc_tokens = [self._tok(d["text"] + " " + d["spot"] + " " + d["title"]) for d in docs]
        self.df: dict[str, int] = {}
        for toks in self.doc_tokens:
            for t in set(toks):
                self.df[t] = self.df.get(t, 0) + 1
        self.n = len(docs) or 1
        self.avgdl = sum(len(t) for t in self.doc_tokens) / self.n or 1

    @staticmethod
    def _tok(text: str) -> list[str]:
        toks = []
        for w in re.findall(r"[\u4e00-\u9fa5]+|[a-zA-Z0-9]+", text.lower()):
            if re.match(r"[\u4e00-\u9fa5]", w):
                toks += [w[i:i + 2] for i in range(len(w) - 1)] or [w]
            else:
                toks.append(w)
        return toks

    def search(self, query: str, top_k: int = 6, spot: str | None = None) -> list[Chunk]:
        q = self._tok(query)
        scores = []
        for i, toks in enumerate(self.doc_tokens):
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            s = 0.0
            for t in q:
                if t in tf:
                    idf = math.log(1 + (self.n - self.df.get(t, 0) + 0.5) / (self.df.get(t, 0) + 0.5))
                    s += idf * tf[t] * 2.5 / (tf[t] + 1.5 * (0.25 + 0.75 * len(toks) / self.avgdl))
            if spot:
                # 目标景点的块加权 1.6 倍，其他景点的块降权 0.5 倍。
                s *= 1.6 if self.docs[i]["spot"] == spot else 0.5
            scores.append(s)
        ranked = sorted(range(self.n), key=lambda i: -scores[i])[:top_k * 2]
        out = [Chunk(**self.docs[i], score=round(scores[i], 3))
               for i in ranked if scores[i] > 0][:top_k]
        return out


_INDEX: BM25 | None = None
_INDEX_MTIME: float | None = None

# ------------------------------------------------------------- 向量检索（混合RAG）
EMB_PATH = KB_DIR / "embeddings.json"
# 向量服务独立配置：可与对话服务不同家。EMB_BASE_URL/EMB_API_KEY 留空时回退到
# 未单独配置时回退到 LLM 服务。更换模型后向量维度可能变化，需要整库
# reembed；ensure_embeddings 会按 model 名丢弃不匹配的旧向量。
EMB_MODEL = get("EMB_MODEL") or "embedding-3"
EMB_BASE_URL = (get("EMB_BASE_URL") or get("LLM_BASE_URL")).rstrip("/")
EMB_API_KEY = get("EMB_API_KEY") or get("LLM_API_KEY")
EMB_DIM_INPUT = 500   # 每块参与向量化的文本长度上限（控制成本）

# 喂给对话模型的每块正文长度。600 字可完整容纳多数分块，同时保持上下文长度可控。
# 修改这里不影响引用编号与来源列表的对应。
CTX_CHARS = 600

# ------------------------------------------------------ 重排序（可选，失败降级）
# 混合检索取回候选池后，用硅基流动免费的 BAAI/bge-reranker-v2-m3 精排再取 top_k。
# RERANK_BASE_URL / RERANK_API_KEY 留空时复用向量服务（EMB_*）的地址和 key；
# GDT_RERANK=0 关闭（单测里用，避免联网）。接口超时或报错就退回原来的检索顺序。
RERANK_MODEL = get("RERANK_MODEL") or "BAAI/bge-reranker-v2-m3"
RERANK_BASE_URL = (get("RERANK_BASE_URL") or EMB_BASE_URL).rstrip("/")
RERANK_API_KEY = get("RERANK_API_KEY") or EMB_API_KEY
RERANK_DOC_CHARS = 600     # 每块送给 rerank 的正文字符上限
RERANK_TIMEOUT = 6.0
_RERANK_W = 0.25           # 精排分在融合里的权重（对数空间），其余 0.75 归检索分

# embeddings.json 的进程内镜像（6MB JSON，不能每次问答都重新解码）
_EMB_CACHE: dict = {}
_EMB_STAMP: tuple[int, int] | None = None

# 问题向量缓存（问题原文 → 向量）。每次问答单送一次 embedding 接口约 1.2 秒，
# 同一句话反复问很常见，缓存住省掉重复开销。
_QVEC_CACHE: "OrderedDict[str, list[float]]" = OrderedDict()
_QVEC_MAX = 64


def _embed_inputs(texts: list[str]) -> list[list[float]] | None:
    """调用 OpenAI 兼容 embeddings 接口（批量≤16），失败返回 None。"""
    if not texts:
        return []
    import requests as _rq
    if not EMB_API_KEY:
        return None
    out: list[list[float]] = []
    try:
        for i in range(0, len(texts), 16):
            r = _rq.post(
                f"{EMB_BASE_URL}/embeddings",
                headers={"Authorization": f"Bearer {EMB_API_KEY}"},
                json={"model": EMB_MODEL, "input": [t[:EMB_DIM_INPUT] for t in texts[i:i + 16]]},
                timeout=30)
            r.raise_for_status()
            data = sorted(r.json()["data"], key=lambda x: x["index"])
            out.extend(d["embedding"] for d in data)
        return out
    except Exception:
        return None


def ensure_embeddings() -> dict[str, list[float]]:
    """为库内缺向量的块补向量，缓存到 kb/embeddings.json（id→vector）。

    这个文件现在 6 MB 左右，每次问答都重新读盘解码要几十毫秒，而且解析出来的
    是几十万个浮点。按 (mtime, size) 在进程内留一份，文件没变就直接复用。
    """
    global _EMB_CACHE, _EMB_STAMP
    idx = get_index()
    if not idx:
        return {}
    try:
        stamp = (EMB_PATH.stat().st_mtime_ns, EMB_PATH.stat().st_size)
    except OSError:
        stamp = None
    if stamp and _EMB_STAMP == stamp and _EMB_CACHE:
        cache = _EMB_CACHE
    else:
        cache: dict = {}
        if stamp:
            try:
                loaded = json.loads(EMB_PATH.read_text(encoding="utf-8"))
                if loaded.get("model") == EMB_MODEL:
                    cache = loaded["vectors"]
            except Exception:
                cache = {}
    missing = [d["id"] for d in idx.docs if d["id"] not in cache]
    if missing:
        id_by_pos = {d["id"]: i for i, d in enumerate(idx.docs)}
        texts = [idx.docs[id_by_pos[mid]]["text"][:EMB_DIM_INPUT] for mid in missing]
        vecs = _embed_inputs(texts)
        if vecs:
            for mid, v in zip(missing, vecs):
                cache[mid] = v
            KB_DIR.mkdir(exist_ok=True)
            EMB_PATH.write_text(
                json.dumps({"model": EMB_MODEL, "vectors": cache}, ensure_ascii=False),
                encoding="utf-8")
            _EMB_CACHE, _EMB_STAMP = cache, None   # 下次按新文件的 mtime 重新对齐
    return cache


def rebuild_embeddings() -> tuple[int, float]:
    """清掉脏数据后整库重算向量：只留当前块的向量，别让旧块占着文件。

    返回 (向量条数, 耗时秒)。接口不可用时抛 RuntimeError，别写半份文件把库弄坏。
    """
    global _EMB_CACHE, _EMB_STAMP
    idx = get_index()
    if not idx:
        return 0, 0.0
    started = time.monotonic()
    texts = [d["text"][:EMB_DIM_INPUT] for d in idx.docs]
    vecs = _embed_inputs(texts)
    if not vecs or len(vecs) != len(texts):
        raise RuntimeError("向量接口不可用，未改动 kb/embeddings.json")
    data = {"model": EMB_MODEL, "vectors": {d["id"]: v for d, v in zip(idx.docs, vecs)}}
    tmp = EMB_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(EMB_PATH)
    _EMB_CACHE, _EMB_STAMP = {}, None
    _QVEC_CACHE.clear()   # 换模型后旧问题向量维度可能不同，不能留
    return len(vecs), time.monotonic() - started


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


def get_index() -> BM25 | None:
    global _INDEX, _INDEX_MTIME
    if not DOCS_PATH.exists():
        return None
    mtime = DOCS_PATH.stat().st_mtime
    if _INDEX is None or mtime != _INDEX_MTIME:
        docs = [json.loads(l) for l in DOCS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        _INDEX = BM25(docs)
        _INDEX_MTIME = mtime
    return _INDEX


def _city_in(text: str) -> str:
    """问句里出现的城市（长名优先，避免"广州"被"广州塔"这类景点名干扰）。"""
    for city in sorted(GD_CITIES, key=len, reverse=True):
        if city in text:
            return city
    return ""


def _pool_for_spots(idx: BM25, question: str, spot_names: list[str], top_k: int) -> list[Chunk]:
    """逐景点各检一遍再合并：全局 top-k 被一个景点占满时，另一个景点一条都进不来。"""
    pool: list[Chunk] = []
    seen_id: set[str] = set()
    for name in spot_names:
        for c in idx.search(question, max(top_k, 3), spot=name):
            if c.spot == name and c.id not in seen_id:
                seen_id.add(c.id)
                pool.append(c)
    if not pool:                     # 这些景点库里都没内容，退回全库
        pool = idx.search(question, top_k * 3)
    return pool


def _select_diverse(pool: list[Chunk], top_k: int, focus: list[str],
                    one_per_spot: bool = False) -> list[Chunk]:
    """按景点挑：先保证每个点名景点各一条，再按分数补；城市聚合题一景一条优先。"""
    picked: list[Chunk] = []
    seen_url: set[str] = set()
    per: Counter[str] = Counter()

    def take(c: Chunk) -> bool:
        key = (c.url or "").strip().rstrip("/").lower()
        if key and key in seen_url:
            return False
        if key:
            seen_url.add(key)
        picked.append(c)
        per[c.spot] += 1
        return True

    for name in focus:
        if len(picked) >= top_k:
            break
        for c in pool:
            if c.spot == name and take(c):
                break
    if one_per_spot:
        for c in pool:
            if len(picked) >= top_k:
                break
            if not per[c.spot]:
                take(c)
    for c in pool:
        if len(picked) >= top_k:
            break
        if one_per_spot and per[c.spot] >= 2:
            continue
        take(c)
    return picked


# 题型 → 正文关键词：问"怎么去"就找公交地铁，问开放时间就找几点，问票价就找元。
# 正文真写到这些词的块才是能答题的块；标题带词但正文没答案的泛攻略靠这个压下去。
# 只看问句措辞触发，不读评测 gold；一行都没匹配上就不加权，保持原排序。
_INTENT_WORDS: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
    (("日出",), ("日出", "凌晨", "清晨", "几点")),
    (("怎么去", "怎么走", "怎么到", "交通"), ("公交", "地铁", "高铁", "大巴", "自驾", "步行", "交通", "码头")),
    (("开放时间", "几点开", "开门", "营业"), ("开放时间", "几点", "营业", "闭园", "周一")),
    (("门票", "票价", "船票", "多少钱", "价格"), ("元", "票价", "门票", "船票", "免费")),
    (("徒步", "登山", "骑行", "路线"), ("徒步", "登山", "骑行", "绿道", "自行车", "步道", "路线")),
    (("注意", "避坑"), ("预约", "限流", "免费", "旺季", "注意", "避坑")),
    (("小吃", "美食"), ("小吃", "美食", "牛肉丸", "粿条", "蚝烙")),
    (("住哪", "住宿", "住在"), ("酒店", "民宿", "住宿")),
    (("季节", "什么时候去"), ("春", "秋", "季节", "避暑", "淡季", "旺季")),
]


def _intent_words(question: str) -> tuple[str, ...]:
    """按题型抽正文关键词，抽不出题型返回空。"""
    for triggers, words in _INTENT_WORDS:
        if any(t in question for t in triggers):
            return words
    return ()


# 答案形态加权：正文光出现"开放时间"字样不算答上——得是时刻贴着开放/闭馆/营业。
# 同一篇长文拆成十几块时，页头那块常因标题带词排第一，真写时间的块排在其后，又被
# URL 去重当重复丢掉（清晖园 17 块全在一篇里，页头排第一 → 返回只剩那 1 块）。
# 给正文里真有答案形态的块乘一档，让它顶到该篇的代表位。
# 只用于攻略类里的"开放时间"题型；门票价格是时效信息，归实时联网链路，RAG 侧不再
# 为票价做任何特判（价格正则已撤回）。
_SHAPE_BOOST = 1.25
_CLOCK_SHAPE_RE = re.compile(
    r"(?:\d{1,2}\s*[:：]\s*\d{2}|\d{1,2}\s*点|\d{1,2}时\d{1,2}分)"
    r"[^。；\n]{0,12}(?:开放|开馆|开桥|闭馆|闭桥|营业|售票)"
    r"|(?:开放|开馆|开桥|闭馆|闭桥|营业|售票)"
    r"[^。；\n]{0,12}(?:\d{1,2}\s*[:：]\s*\d{2}|\d{1,2}\s*点|\d{1,2}时\d{1,2}分)")
_CLOCK_Q_TRIGGERS = ("开放时间", "几点开", "开门", "营业")


def _answer_shape_weight(question: str, text: str) -> float:
    """块正文里有没有"开放时间"的答案形态（时刻贴着开放/闭馆）。"""
    if any(t in question for t in _CLOCK_Q_TRIGGERS):
        return _SHAPE_BOOST if _CLOCK_SHAPE_RE.search(text or "") else 1.0
    return 1.0


def _rerank_enabled(flag: bool | None = None) -> bool:
    """是否对检索结果精排：没配 key 或 GDT_RERANK=0 时关闭。"""
    if flag is False:
        return False
    if flag is True:
        return bool(RERANK_API_KEY)
    return bool(RERANK_API_KEY) and get("GDT_RERANK") != "0"


def _rerank_fuse(question: str, chunks: list[Chunk], top_k: int) -> list[Chunk] | None:
    """cross-encoder 精排并与检索分融合，返回 top_k；接口失败返回 None 交回原顺序。

    用硅基流动免费重排序接口（BAAI/bge-reranker-v2-m3）给候选块打相关性分。
    直接按精排分重排会把"综合攻略"顶到第一、把直接写答案的块压下去（36 题检索
    评测 top1 从 24/25 掉到 21/25），所以用对数线性融合：精排分权重 0.25，
    检索归一化分权重 0.75，精排只做温和修正。超时或报错不抛给调用方。
    """
    if len(chunks) <= 1 or not RERANK_API_KEY or not RERANK_BASE_URL:
        return None
    payload = {
        "model": RERANK_MODEL,
        "query": question,
        "documents": [(c.text or "")[:RERANK_DOC_CHARS] for c in chunks],
        "top_n": len(chunks),
    }
    try:
        resp = requests.post(
            f"{RERANK_BASE_URL}/rerank",
            headers={"Authorization": f"Bearer {RERANK_API_KEY}"},
            json=payload, timeout=RERANK_TIMEOUT)
        if resp.status_code != 200:
            print(f"[rerank] HTTP {resp.status_code}，退回混合检索顺序", flush=True)
            return None
        results = resp.json().get("results") or []
    except Exception as e:
        print(f"[rerank] {type(e).__name__}: {e}，退回混合检索顺序", flush=True)
        return None
    rr: dict[int, float] = {}
    for item in results:
        idx = item.get("index")
        if isinstance(idx, int) and 0 <= idx < len(chunks):
            rr[idx] = max(0.0, float(item.get("relevance_score") or 0.0))
    if not rr:
        return None
    max_orig = max((c.score for c in chunks), default=1.0) or 1.0
    for i, c in enumerate(chunks):
        on = max(0.0, c.score / max_orig)
        c.score = round(((rr.get(i, 0.0) + 1e-3) ** _RERANK_W) * (on ** (1 - _RERANK_W)), 5)
    return sorted(chunks, key=lambda c: -c.score)[:top_k]


# 候选池倍数：raw BM25 只取前 top_k 块时常被同一篇长文占满，按 URL 去重后只剩 1 块
# （清晖园 17 块、七星岩 14 块都在同一篇里）。池子先按倍数放大再重排、去重，保证
# 去重后真能凑出 top_k 篇不同来源。只动"点名一个景点"的两条路径，比较/城市聚合
# 走 _pool_for_spots 不动。
_POOL_MULT_SPOT = 4
_POOL_MULT_NAMED = 8


def kb_query(question: str, spot: str | None = None, top_k: int = 6,
             rerank: bool | None = None) -> list[Chunk]:
    idx = get_index()
    if not idx:
        return []
    named = match_spots_in_text(question)
    focus: list[str] = []
    one_per_spot = False
    if spot:
        m, _ = match_spot(spot)
        spot_name = m.name if m else spot
        scoped = idx.search(question, max(top_k * _POOL_MULT_SPOT, 24), spot=spot_name)
        own = [c for c in scoped if c.spot == spot_name]
        if len(own) >= 2:
            # 目标景点自己有足够多的块，就用它，别再掺别的景点
            pool = own
        else:
            extra = [c for c in idx.search(question, top_k * 2) if c.spot != spot_name]
            pool = scoped + extra
    elif len(named) >= 2:
        # "长隆和广州塔哪个先去"：两个景点都要有，不能 top3 全是广州塔
        focus = [s.name for s in named]
        pool = _pool_for_spots(idx, question, focus, top_k)
    elif len(named) == 1:
        pool = idx.search(question, max(top_k * _POOL_MULT_NAMED, 32))
        # 问题里点名了景点，就先按景点筛一道再排序。同名不同地（问白云山召回
        # 洛阳白云山）、邻近景点（问情侣路串到丹霞山）靠打分压不下去，先筛后排。
        # 该景点一篇都没有时保持原池，不至于直接空手。
        own = [c for c in pool if c.spot == named[0].name]
        if own:
            pool = own
    else:
        city = _city_in(question)
        if city:
            # "带小孩去广州玩哪几个地方"：城市级问题按城市召回，别把珠海圆明新园端上来
            city_spots = [s.name for s in BY_CITY.get(city, [])]
            pool = _pool_for_spots(idx, question, city_spots, top_k)
            focus = city_spots
            one_per_spot = len(city_spots) >= 3
        else:
            pool = idx.search(question, top_k * 3)
    # 混合检索：BM25(词面) + 向量(语义) 加权重排
    vecs = ensure_embeddings()
    qvec = None
    if vecs and pool:
        qvec = _query_vector(question)
    if qvec:
        max_bm25 = max((c.score for c in pool), default=1.0) or 1.0
        q_toks = set(BM25._tok(question))
        for c in pool:
            v = vecs.get(c.id)
            cos = _cosine(qvec, v) if v else 0.0
            base = 0.55 * (c.score / max_bm25) + 0.45 * cos
            # 标题命中加权：标题里就带问题里的词（"预约""开放时间""路线"）的块，
            # 更像正文而不是泛泛游记，给一点加成，不改检索池。
            t_toks = set(BM25._tok(c.title))
            cover = len(q_toks & t_toks) / len(q_toks) if q_toks else 0.0
            c.score = round(base * (1 + 0.3 * cover), 4)
        pool = sorted(pool, key=lambda c: -c.score)
    # 正文命中题型关键词加权：标题命中只说明"像攻略"，正文写到公交/几点/住宿
    # 才说明"能答这道题"。命中越多越靠前，2 个封顶：写清一个具体答案词
    # 就该有明显加成（1.25 倍），两个词拿满 1.5 倍，长文靠词多也刷不出更多分。
    # 开放时间题再叠一档"答案形态"加成（时刻贴着开放/闭馆）。
    intent = _intent_words(question)
    if intent:
        for c in pool:
            hits = sum(1 for w in intent if w in c.text)
            shape = _answer_shape_weight(question, c.text)
            if hits or shape != 1.0:
                c.score = round(c.score * (1 + 0.5 * min(hits, 2) / 2) * shape, 4)
        pool = sorted(pool, key=lambda c: -c.score)
    if focus:
        # 城市聚合按库里最好的那条排，点名题按问题里出现的顺序
        if one_per_spot:
            first: dict[str, float] = {}
            for c in pool:
                first.setdefault(c.spot, c.score)
            focus = sorted(focus, key=lambda s: -first.get(s, -1))
        return _select_diverse(pool, top_k, focus, one_per_spot)
    # 同一篇文章常被切成好几块，排在前面的往往都来自同一篇。去重放在检索这层
    # （而不是拼上下文的地方），这样"引用了 [1] 但来源里没有 [1]"这类错位不会
    # 发生。url 里常带尾部空白（入库时抓正文留下的），比较前先剥干净。
    uniq: list = []
    seen_url: set[str] = set()
    for c in pool:
        key = (c.url or "").strip().rstrip("/").lower()
        if key and key in seen_url:
            continue
        seen_url.add(key)
        uniq.append(c)
    # 候选多于 top_k 时用 rerank 精排后再截断；rerank 失败自动退回原顺序。
    if _rerank_enabled(rerank) and len(uniq) > top_k:
        ranked = _rerank_fuse(question, uniq, top_k)
        if ranked:
            return ranked
    return uniq[:top_k]


def _query_vector(question: str) -> list[float] | None:
    """问题向量，带 LRU。

    每次问答都要把问题单独送一遍 embedding 接口（实测 1.2 秒，占了检索耗时
    的九成）。同一句话在对话里被反复问很正常（"广州塔门票"问两遍、"改成
    2 人"再来一次），缓存住就别重复花这 1 秒和那点额度。
    """
    global _QVEC_CACHE
    key = question.strip()
    hit = _QVEC_CACHE.get(key)
    if hit:
        _QVEC_CACHE.move_to_end(key)
        return hit
    vec = (_embed_inputs([question]) or [None])[0]
    if vec:
        _QVEC_CACHE[key] = vec
        while len(_QVEC_CACHE) > _QVEC_MAX:
            _QVEC_CACHE.popitem(last=False)
    return vec


KB_SYSTEM_PROMPT = ("你是旅游攻略助手，只依据给定资料回答，用中文，答案末尾列出引用编号如 [1][3]。"
                    "第一句就直接回答（给出结论、建议或具体信息），不要用“资料没有给出”“资料未直接给出”"
                    "“无法给出结论”之类的话开头；资料只能支撑部分结论时，先给能确定的部分，再补充边界和缺什么；"
                    "比较、行程类问题要给出先后顺序或具体方案；资料确实没写到的事实放在后面直说缺什么。")


def kb_answer(question: str, spot: str | None = None) -> str:
    """RAG 问答：检索 + LLM 生成带引用回答；无 LLM 返回原文块。"""
    if not DOCS_PATH.exists():
        return ("知识库还是空的。先对我说“入库 广州塔 长隆野生动物世界”，"
                "我会抓取社交平台攻略文章建库后再回答。")
    # 聚合统计问题（哪些 / 列举 / 名单 / 多少个 / 哪个城市最多）走独立的全库
    # 盘点通道：先按结构化台账筛，再扫全库块补证据。判断不了、点了单个景点、
    # 行程规划类一律返回 None，回退下面的检索生成链路。
    if not spot:
        try:
            from .aggregate import aggregate_answer
            agg = aggregate_answer(question)
            if agg:
                return agg
        except Exception:
            pass
    # 调用方没指定景点、但问题里自己点了名（“广州塔门票多少钱”）时，按这个
    # 景点收窄检索。不收窄的话，同一篇攻略的其他景点块会混进来，答案里
    # 出现一堆与问题无关的来源。点了两个以上景点（比较题）就不收窄，交给
    # kb_query 保证每个景点都有份。
    if not spot:
        named = match_spots_in_text(question)
        spot = named[0].name if len(named) == 1 else None
    chunks = kb_query(question, spot)
    if not chunks:
        return f"知识库里没找到与“{question}”相关的内容，试试先“入库 {spot or '景点名'}”。"
    # 来源已由 kb_query 去重，这里直接拼，编号与来源列表一一对应
    ctx = "\n\n".join(
        f"[{i+1}] 《{c.title}》({c.platform}·{c.spot})\n{c.text[:CTX_CHARS]}"
        for i, c in enumerate(chunks))
    llm = get_llm()
    if llm.available:
        try:
            msg = llm.chat([
                {"role": "system", "content": KB_SYSTEM_PROMPT},
                {"role": "user", "content": f"问题：{question}\n\n资料：\n{ctx}"}],
                temperature=0.2, timeout=20, retries=0)
            ans = (msg.get("content") or "").strip()
            if ans:
                src = "\n\n来源：\n" + "\n".join(
                    f"[{i+1}] {c.title}（{c.platform}）{c.url}" for i, c in enumerate(chunks))
                return ans + src
        except Exception as e:
            # 超时或异常时记录日志并回退到攻略原文摘录，不重试，避免等待时间翻倍。
            print(f"[kb_answer] LLM 生成失败，回退原文摘录：{type(e).__name__}: {e}",
                  flush=True)
    lines = [f"🔎 “{question}”最相关的攻略原文（知识库检索）："]
    for i, c in enumerate(chunks[:5], 1):
        lines.append(f"\n[{i}] 《{c.title}》·{c.platform}·相关度{c.score}\n  {c.text[:200]}…\n  {c.url}")
    return "\n".join(lines)


def kb_stats() -> str:
    if not DOCS_PATH.exists():
        return "知识库为空（kb/docs.jsonl 不存在）"
    docs = [json.loads(l) for l in DOCS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    spots = {}
    platforms = {}
    for d in docs:
        spots[d["spot"]] = spots.get(d["spot"], 0) + 1
        platforms[d["platform"]] = platforms.get(d["platform"], 0) + 1
    top_plat = "、".join(f"{k}({v})" for k, v in sorted(platforms.items(), key=lambda x: -x[1])[:6])
    return (f"📚 知识库：{len(docs)} 个文本块 · {len(spots)} 个景点\n"
            f"景点：{ '、'.join(f'{k}({v})' for k, v in sorted(spots.items(), key=lambda x: -x[1])[:10]) }\n"
            f"平台分布：{top_plat}")

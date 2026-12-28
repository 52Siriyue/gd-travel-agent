# 测试：知识库构建、混合检索、问答与离线评测
"""知识库构建、检索问答、比价抓取与离线评测测试。"""
from __future__ import annotations

from helpers import _FakeChunk, _FakeLLM, _load_e2e, _load_kb_eval

def test_bm25_rag():
    from gdt.rag_kb import BM25
    docs = [
        {"id": "1", "spot": "广州塔", "platform": "t", "title": "广州塔门票攻略", "url": "u1",
         "text": "广州塔门票分为白云星空观光票150元和塔顶户外观景票，建议提前一天在官方渠道购买，傍晚时段人最少。"},
        {"id": "2", "spot": "丹霞山", "platform": "t", "title": "丹霞山攻略", "url": "u2",
         "text": "丹霞山门票100元两天有效，长老峰看日出需要凌晨四点出发，夏季注意防晒带水。"},
    ]
    idx = BM25(docs)
    hits = idx.search("广州塔 门票 几点人少", top_k=2, spot="广州塔")
    assert hits and hits[0].spot == "广州塔"
    hits2 = idx.search("丹霞山 日出", top_k=2)
    assert hits2 and hits2[0].spot == "丹霞山"


def test_kb_scoped_to_named_spot_and_sources_deduped():
    """问题里点名景点时，来源不该掺别的景点；同一篇文章只出现一次。"""
    import gdt.rag_kb as R
    if not R.DOCS_PATH.exists():
        return
    orig = (R._embed_inputs, dict(R._QVEC_CACHE))
    try:
        R._embed_inputs = lambda texts: None    # 不联网：只验 pure-Python 的检索与去重
        R._QVEC_CACHE.clear()
        chunks = R.kb_query("门票多少钱", "广州塔")
        assert chunks and all(c.spot == "广州塔" for c in chunks), \
            [(c.spot, c.score) for c in chunks]
        urls = [c.url.strip().rstrip("/").lower() for c in chunks]
        assert len(urls) == len(set(urls)), f"来源重复：{urls}"
        # 问题自带景点名时也要自动收窄
        a = R.kb_answer("广州塔门票多少钱")
        srcs = [l for l in a.splitlines() if l.startswith("[")]
        assert srcs and not any("长隆" in l for l in srcs), srcs
    finally:
        R._embed_inputs, cache = orig
        R._QVEC_CACHE.clear()
        R._QVEC_CACHE.update(cache)


def test_kb_query_vector_is_cached():
    """同一句话第二次问不该再打 embedding 接口（单次约 1.2 秒）。"""
    import gdt.rag_kb as R
    calls = []

    def fake_embed(texts):
        calls.append(list(texts))
        return [[0.1, 0.2, 0.3] for _ in texts]

    orig = (R._embed_inputs, dict(R._QVEC_CACHE))
    try:
        R._embed_inputs = fake_embed
        R._QVEC_CACHE.clear()
        assert R._query_vector("广州塔门票") is not None
        assert R._query_vector("广州塔门票") is not None
        assert len(calls) == 1, f"第二次应命中缓存，实际调了 {len(calls)} 次"
        R._query_vector("丹霞山门票")
        assert len(calls) == 2
    finally:
        R._embed_inputs, cache = orig
        R._QVEC_CACHE.clear()
        R._QVEC_CACHE.update(cache)


def test_search_breaker_skips_blocked_provider():
    """被验证码拦的通道立刻进冷却，别再让每次搜索白等两三秒。

    实测本机 IP 上搜狗、360 全返回验证码页：改造前每次搜索先白等 1.2s + 1.7s
    才轮到 Bing（0.6s）。冷却后除第一次外都只花 Bing 那一次。
    """
    import gdt.search as S
    from gdt.search import BlockedError, SearchResult
    hits = {"blocked": 0, "empty": 0, "good": 0}

    class Blocked:
        name = "blocked"

        def search(self, q, n):
            hits["blocked"] += 1
            raise BlockedError("验证码")

    class Empty:
        name = "empty"

        def search(self, q, n):
            hits["empty"] += 1
            return []

    class Good:
        name = "good"

        def search(self, q, n):
            hits["good"] += 1
            return [SearchResult("广州塔怎么玩", "https://example.com/a", "攻略")]

    orig = S._chain
    S._chain = lambda: [Blocked(), Empty(), Good()]
    try:
        S._reset_breakers()
        assert S.online_search("q")[0].url == "https://example.com/a"
        assert hits == {"blocked": 1, "empty": 1, "good": 1}, hits
        # 验证码是确定性封禁 → 第二次直接跳过；空手要连续三次才冷
        S.online_search("q")
        assert hits["blocked"] == 1, f"被拦的通道不该再被调用，实际 {hits['blocked']} 次"
        assert hits["empty"] == 2
        S.online_search("q")
        assert hits["empty"] == 3
        S.online_search("q")
        assert hits["empty"] == 3, "连续三次空手后应进冷却"
        # 冷却中的通道不挡正常通道
        assert hits["good"] == 4
    finally:
        S._chain = orig
        S._reset_breakers()


def test_search_detects_captcha_page():
    """404 之外的"假 200"：HTTP 200 但正文是验证码页，必须认出来。"""
    from gdt.search import _blocked

    class R:
        def __init__(self, url, text):
            self.url, self.text = url, text

    assert _blocked(R("https://www.sogou.com/captcha/?m=1", "<html>hi</html>"))
    assert _blocked(R("https://qcaptcha.so.com/?ret=x", "<html></html>"))
    assert _blocked(R("https://www.so.com/s", "<title>访问异常页面</title>"))
    assert _blocked(R("https://www.sogou.com/web", "<div>antispider detect</div>"))
    assert not _blocked(R("https://cn.bing.com/search", "<li class='b_algo'>正常结果</li>"))


def test_build_kb_skips_covered_spot():
    """库里已有的景点再点一次"构建知识库"，不该再把四个搜索跑一遍。"""
    import json
    import pathlib
    import tempfile

    from gdt import rag_kb

    d = pathlib.Path(tempfile.mkdtemp())
    docs = d / "docs.jsonl"
    docs.write_text("\n".join(json.dumps({"id": f"x#{i}", "spot": "广州塔", "platform": "p",
                                          "title": "t", "url": f"https://ex.com/{i}",
                                          "text": "t" * 40}, ensure_ascii=False) for i in range(6)) + "\n",
                    encoding="utf-8")
    old = (rag_kb.KB_DIR, rag_kb.DOCS_PATH, rag_kb.online_search)
    rag_kb.KB_DIR, rag_kb.DOCS_PATH = d, docs

    def boom(*a, **k):
        raise AssertionError("已覆盖的景点不该再发搜索请求")

    rag_kb.online_search = boom
    try:
        out = rag_kb.build_kb(["广州塔"])
    finally:
        rag_kb.KB_DIR, rag_kb.DOCS_PATH, rag_kb.online_search = old
    assert "跳过" in out and "已有 6 篇" in out, out


def test_guides_search_stops_after_first_good_query():
    """第一条查询就攒够 3 条时，别再把后面的查询（同一份结果）跑一遍。"""
    import gdt.search as S

    calls: list[str] = []

    def fake_online(q, n=8):
        calls.append(q)
        if len(calls) > 1:
            return []
        # "潮州十大必玩景点" 这类以前被关键词表卡掉，现在必须能进来
        return [S.SearchResult(f"潮州古城 攻略 {i}", f"https://x.com/{i}", "门票 开放时间")
                for i in range(2)] + [
            S.SearchResult("潮州十大必玩景点，去过九处才算玩转潮州", "https://sohu.com/a/1", "")]

    orig = S.online_search
    S.online_search = fake_online
    try:
        merged, links = S.search_guides_online("潮州古城")
    finally:
        S.online_search = orig
    assert len(calls) == 1, f"首批已够，不该再搜：{calls}"
    assert len(merged) == 3, [r.title for r in merged]
    assert any("十大必玩景点" in r.title for r in merged), "放宽后的相关性判断没生效"
    assert links and links[0][0] == "小红书"


def test_kb_title_must_name_the_spot():
    """标题得点得出这个景点，词典/读音页不算；别的景点也不算。"""
    from gdt.rag_kb import _host_skip, title_matches_spot

    assert title_matches_spot("广东韶关丹霞山登山路线推荐- 广州本地宝", "丹霞山")
    assert title_matches_spot("肇庆七星岩一日游攻略 - 简书", "七星岩")
    assert not title_matches_spot("丹霞山的意思_丹霞山的解释_汉语词典", "丹霞山")
    assert not title_matches_spot("鼎湖山游玩攻略", "七星岩")
    assert not title_matches_spot("", "七星岩")
    # 长全名的点标题只写简称也算点名（琶醍、日月贝）
    assert title_matches_spot("广州夜生活｜海珠琶醍游玩攻略", "琶醍啤酒文化创意艺术区")
    assert title_matches_spot("珠海日月贝夜景打卡", "珠海大剧院")
    # 图片搜索/搜索引擎结果是 JS 壳，标题再像也不能收
    assert _host_skip("https://image.so.com/i?q=七星岩")
    assert not _host_skip("https://www.jianshu.com/p/c0eeb442f3b6")


def test_extract_retry_tries_once_more_then_gives_up():
    """单个站点失败只重试一次：第二次还不行就跳过，别一直磨。"""
    from gdt import rag_kb as R

    calls = []

    def ok_second(url):
        calls.append(url)
        if len(calls) == 1:
            return None, "请求失败（ConnectTimeout）"
        return {"title": "x", "text": "y"}, ""

    saved = R.extract_article_detail
    try:
        R.extract_article_detail = ok_second
        art, reason = R._extract_retry("https://a.example.com/1")
        assert art and len(calls) == 2, (art, calls)

        calls.clear()
        R.extract_article_detail = lambda u: (calls.append(u), (None, "HTTP 500"))[1]
        art2, reason2 = R._extract_retry("https://a.example.com/2")
        assert art2 is None and len(calls) == 2 and "500" in reason2, (art2, reason2, calls)
    finally:
        R.extract_article_detail = saved


def test_build_kb_keeps_only_matching_titles_and_reports_why():
    """构建报告要能看出：收了几篇、每篇来源、没抓下来的原因。"""
    import json
    import pathlib
    import tempfile

    from gdt import rag_kb as R
    from gdt.search import SearchResult

    d = pathlib.Path(tempfile.mkdtemp())
    docs = d / "docs.jsonl"
    good = "https://www.jianshu.com/p/aaa"
    wrong = "https://www.jianshu.com/p/bbb"
    empty = "https://www.cncn.com/xianlu/ccc"

    def fake_search(q, n=8):
        return [SearchResult("肇庆七星岩一日游攻略 - 简书", good, "七星岩很好玩"),
                SearchResult("鼎湖山游玩攻略 - 简书", wrong, "鼎湖山"),
                SearchResult("七星岩旅游线路 - 欣欣旅游", empty, "七星岩")]

    def fake_extract(url):
        if url == good:
            return {"title": "肇庆七星岩一日游攻略 - 简书",
                    "text": ("七星岩在肇庆市区，七座岩峰像北斗七星，湖面可以坐船。" * 8)}, ""
        if url == wrong:
            return {"title": "鼎湖山游玩攻略 - 简书",
                    "text": ("鼎湖山在肇庆东北，山里瀑布多，空气好。" * 8)}, ""
        return None, "正文抽不出（仅 30 字）"

    saved = (R.KB_DIR, R.DOCS_PATH, R.online_search, R.extract_article_detail)
    try:
        R.KB_DIR, R.DOCS_PATH = d, docs
        R.online_search = fake_search
        R.extract_article_detail = fake_extract
        out = R.build_kb(["七星岩"], per_spot=5)
        rows = [json.loads(x) for x in docs.read_text(encoding="utf-8").splitlines() if x.strip()]
        assert rows and all(r["spot"] == "七星岩" and r["url"] == good for r in rows), rows
        assert "新增 1 篇文章" in out and "耗时" in out, out
        assert "www.jianshu.com" in out, out
        assert "标题对不上" in out and "鼎湖山游玩攻略" in out, out
        assert "正文抽不出" in out, out

        # 增量：够篇数的景点第二次直接跳过，搜都不搜
        R.online_search = lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("已覆盖的景点不该再搜"))
        out2 = R.build_kb(["七星岩"], per_spot=1)
        assert "已有 1 篇，跳过" in out2, out2
    finally:
        (R.KB_DIR, R.DOCS_PATH, R.online_search, R.extract_article_detail) = saved


def test_kb_region_blocks_same_name_other_province():
    """同名不同地：洛阳白云山、张掖丹霞、桂林七星岩都不许进广东的库。"""
    from gdt.rag_kb import region_ok

    assert not region_ok("白云山", "河南洛阳白云山一日游攻略", "位于河南省洛阳市嵩县境内")
    assert not region_ok("白云山", "洛阳白云山住宿攻略 - 简书",
                         "洛阳白云山位于河南省洛阳市嵩县境内，住宿推荐山门附近")
    # 通篇不提"河南"的洛阳游记：靠玉皇阁/玉皇殿这类外地地标挡
    assert not region_ok("白云山", "超高性价比游玩白云山攻略",
                         "坐索道上山，12点出发，13:25 到达玉皇阁，玉皇殿才是终点")
    # 一句本地线索都没有的泛攻略也不收：广州白云山至少要提广州/摩星岭/白云区
    assert not region_ok("白云山", "白云山游玩攻略", "早上上山，中午下山，山路好走")
    assert region_ok("白云山", "夜爬白云山看日出", "摩星岭 5:40 日出，凌晨 3 点开始爬山")
    assert not region_ok("丹霞山", "张掖丹霞地貌一日游", "张掖丹霞在甘肃省")
    assert not region_ok("七星岩", "桂林七星岩游记", "桂林七星岩在漓江边")
    # 本地文章：标题或正文有本市/本省线索就收，顺带提一句外省也不误伤
    assert region_ok("白云山", "广州白云山怎么去？交通指引一览", "地铁到云台花园站")
    assert region_ok("白云山", "白云山看日出攻略", "广州白云山，清晨上山，比洛阳白云山矮")
    assert region_ok("丹霞山", "韶关丹霞山登山路线", "长老峰看日出")


def test_kb_norm_url_and_clean_remove_dirty_rows():
    """清理：外地同名、词典页、http/https 同一篇只留一份；备份与块数要报清楚。"""
    import json
    import pathlib
    import tempfile

    from gdt import rag_kb as R

    d = pathlib.Path(tempfile.mkdtemp())
    docs = d / "docs.jsonl"
    keep_text = "广州白云山门票 5 元，地铁云台花园站直达，索道单程 25 元。" * 6
    rows = [
        dict(id="a#0", spot="白云山", platform="简书", title="洛阳白云山住宿攻略",
             url="https://www.jianshu.com/p/luoyang", text="洛阳白云山位于河南省洛阳市嵩县。" * 6),
        dict(id="a#1", spot="白云山", platform="简书", title="洛阳白云山住宿攻略",
             url="https://www.jianshu.com/p/luoyang", text="上山走栈道，下山坐索道，山路好走。" * 6),
        dict(id="b#0", spot="白云山", platform="本地宝", title="广州白云山怎么去",
             url="http://m.gz.bendibao.com/tour/1.html", text=keep_text),
        dict(id="b#0", spot="白云山", platform="本地宝", title="广州白云山怎么去",
             url="https://m.gz.bendibao.com/tour/1.html", text=keep_text),
        dict(id="c#0", spot="白云山", platform="zdic", title="白云山的意思_白云山的解释",
             url="https://www.zdic.net/hans/白云山", text="白云山的意思：广州的一座山。" * 6),
    ]
    docs.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    assert R.norm_url("http://m.gz.bendibao.com/tour/1.html") == \
        R.norm_url("https://m.gz.bendibao.com/tour/1.html?utm_source=x")

    saved = (R.KB_DIR, R.DOCS_PATH, R._INDEX, R._INDEX_MTIME)
    try:
        R.KB_DIR, R.DOCS_PATH = d, docs
        R._INDEX, R._INDEX_MTIME = None, None
        out = R.clean_kb(verbose=False)
        left = [json.loads(x) for x in docs.read_text(encoding="utf-8").splitlines() if x.strip()]
        assert len(left) == 1 and left[0]["url"].startswith("http://"), left
        assert "5 块" in out and "1 块" in out, out
        assert "非广东同名景点" in out and "词典/读音页" in out, out
        assert list(d.glob("docs.jsonl.bak_clean_*")), "清理前要留备份"
    finally:
        R.KB_DIR, R.DOCS_PATH, R._INDEX, R._INDEX_MTIME = saved


def test_kb_multi_spot_and_city_queries_cover_multiple_spots():
    """比较题两个景点都要有；城市题只出该城市且 top3 不止一个景点。"""
    import json
    import pathlib
    import tempfile

    from gdt import rag_kb as R

    d = pathlib.Path(tempfile.mkdtemp())
    docs = d / "docs.jsonl"
    rows = [
        dict(id="塔#0", spot="广州塔", platform="p", title="广州塔门票",
             url="https://a.example.com/1", text="广州塔门票 150 元，开放时间 9:30 到 22:30。"),
        dict(id="长#0", spot="长隆野生动物世界", platform="p", title="广州长隆门票",
             url="https://b.example.com/1", text="广州长隆野生动物世界门票 300 元，适合亲子。"),
        dict(id="圆#0", spot="圆明新园", platform="p", title="珠海圆明新园",
             url="https://c.example.com/1", text="珠海圆明新园免费，适合带孩子逛。"),
    ]
    docs.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    saved = (R.DOCS_PATH, R._INDEX, R._INDEX_MTIME, R._embed_inputs)
    try:
        R.DOCS_PATH = docs
        R._INDEX, R._INDEX_MTIME = None, None
        R._embed_inputs = lambda texts: None      # 不联网，只验检索侧
        both = R.kb_query("长隆和广州塔哪个先去", top_k=3)
        assert {"广州塔", "长隆野生动物世界"} <= {c.spot for c in both}, \
            [(c.spot, c.score) for c in both]
        city = R.kb_query("带小孩去广州玩哪几个地方", top_k=3)
        assert city and all(c.spot in {"广州塔", "长隆野生动物世界"} for c in city), \
            [(c.spot, c.score) for c in city]
        assert len({c.spot for c in city}) >= 2, [(c.spot, c.score) for c in city]
    finally:
        R.DOCS_PATH, R._INDEX, R._INDEX_MTIME, R._embed_inputs = saved


def test_build_kb_rejects_same_name_other_province():
    """入库这一关就挡住外地同名景点，报告里写明原因，别等清理时才发现。"""
    import pathlib
    import tempfile

    from gdt import rag_kb as R
    from gdt.search import SearchResult

    d = pathlib.Path(tempfile.mkdtemp())
    docs = d / "docs.jsonl"

    def fake_search(q, n=8):
        return [SearchResult("洛阳白云山住宿攻略 - 简书",
                             "https://www.jianshu.com/p/luoyang", "")]

    def fake_extract(url):
        return {"title": "洛阳白云山住宿攻略 - 简书",
                "text": "洛阳白云山位于河南省洛阳市嵩县境内，住宿推荐山门附近。" * 8}, ""

    saved = (R.KB_DIR, R.DOCS_PATH, R.online_search, R.extract_article_detail)
    try:
        R.KB_DIR, R.DOCS_PATH = d, docs
        R.online_search = fake_search
        R.extract_article_detail = fake_extract
        out = R.build_kb(["白云山"], per_spot=2)
        assert not docs.exists() or not docs.read_text(encoding="utf-8").strip()
        assert "非广东同名景点" in out and "洛阳白云山" in out, out
    finally:
        (R.KB_DIR, R.DOCS_PATH, R.online_search, R.extract_article_detail) = saved


def test_build_kb_requires_theme_words():
    """补"看日出"这类题：标题和正文都要点出主题，只提一句的泛攻略不收。"""
    import json
    import pathlib
    import tempfile

    from gdt import rag_kb as R
    from gdt.search import SearchResult

    d = pathlib.Path(tempfile.mkdtemp())
    docs = d / "docs.jsonl"
    generic = "https://www.jianshu.com/p/generic"
    sunrise = "https://www.nfnews.com/content/sunrise.html"

    def fake_search(q, n=8):
        return [SearchResult("白云山游玩攻略 - 简书", generic, ""),
                SearchResult("凌晨的白云山，广州人为了看日出有多拼", sunrise, "")]

    def fake_extract(url):
        if url == generic:
            return {"title": "白云山游玩攻略 - 简书",
                    "text": ("白云山位于广州市白云区，山路好走，适合周末爬山。" * 8)}, ""
        return {"title": "凌晨的白云山，广州人为了看日出有多拼",
                "text": ("6月8日清晨5时40分29秒，广州迎来最早日出；摩星岭聚集了大批游客，"
                         "有人凌晨3点开始爬山。" * 6)}, ""

    saved = (R.KB_DIR, R.DOCS_PATH, R.online_search, R.extract_article_detail)
    try:
        R.KB_DIR, R.DOCS_PATH = d, docs
        R.online_search = fake_search
        R.extract_article_detail = fake_extract
        out = R.build_kb(["白云山"], per_spot=5,
                         require_words={"白云山": [["日出"], ["广州", "摩星岭"]]},
                         require_title_words={"白云山": [["日出"]]})
        rows = [json.loads(x) for x in docs.read_text(encoding="utf-8").splitlines() if x.strip()]
        assert rows and all(r["url"] == sunrise for r in rows), rows
        assert "缺必需内容" in out and "白云山游玩攻略" in out, out
        assert "5时40分29秒" in "".join(r["text"] for r in rows), rows
    finally:
        (R.KB_DIR, R.DOCS_PATH, R.online_search, R.extract_article_detail) = saved


def test_kb_eval_questions_cover_cities_types_and_groups():
    """36 道题：前 20 道点名题盖满 8 城 8 类；另四组难题各自成组、结构合法。"""
    from gdt.data_spots import BY_CITY, match_spot

    E = _load_kb_eval()
    qs = E.QUESTIONS
    assert len(qs) == 36, len(qs)
    assert len({q["id"] for q in qs}) == 36, "题号不能重复"
    assert {q.get("group", "点名") for q in qs} == set(E.GROUPS), "五组都要有题"
    named = [q for q in qs if q.get("group", "点名") == "点名"]
    assert len(named) == 20
    assert {q["city"] for q in named} == {"广州", "深圳", "珠海", "佛山",
                                          "潮州", "韶关", "惠州", "肇庆"}
    assert {q["type"] for q in named} == {"门票价格", "开放时间", "怎么去", "徒步路线",
                                          "特色小吃", "住哪儿", "避坑提醒", "最佳季节"}
    for q in qs:
        kind = q.get("kind", "spot")
        if kind == "city":
            assert q["city_scope"] in BY_CITY and not q.get("spot"), q
            assert q.get("min_spots", 2) >= 2, q
        elif kind == "compare":
            assert len(q["spots"]) >= 2, q
            for s in q["spots"]:
                m, _ = match_spot(s)
                assert m and m.name == s, s
        else:
            assert q["gold"] and all(isinstance(g, str) and g for g in q["gold"]), q
            m, _ = match_spot(q["spot"])
            assert m and m.name == q["spot"], q["spot"]
    # 题目默认都算"能答"；真遇到库里 0 篇时把 answerable 标 False 单列
    assert all(q.get("answerable", True) for q in qs)


def test_kb_eval_groups_and_compare_city_rules():
    """分组各算各的；比较题要两边都出现，城市题要同城且不止一个景点。"""
    E = _load_kb_eval()
    rows = [dict(id=1, group="点名", elapsed_s=1.0, top1_hit=True, top3_hit=True),
            dict(id=2, group="比较", elapsed_s=2.0, top1_hit=False, top3_hit=True),
            dict(id=3, group="不点名", elapsed_s=3.0, top1_hit=True, top3_hit=False)]
    s = E.summarize(rows)
    assert s["groups"]["点名"]["top1_hits"] == 1
    assert s["groups"]["比较"]["top1_hits"] == 0 and s["groups"]["比较"]["top3_hits"] == 1
    assert s["groups"]["不点名"]["top3_hits"] == 0
    assert set(s["groups"]) == {"点名", "比较", "不点名"}

    cmp_q = {"kind": "compare", "spots": ["长隆野生动物世界", "广州塔"]}
    both = [{"spot": "长隆野生动物世界"}, {"spot": "广州塔"}, {"spot": "广州塔"}]
    only_one = [{"spot": "广州塔"}, {"spot": "广州塔"}, {"spot": "广州塔"}]
    assert E._row_hits(cmp_q, both)[1] is True
    assert E._row_hits(cmp_q, only_one)[1] is False
    assert E._row_hits(cmp_q, only_one)[0] is True

    city_q = {"kind": "city", "city_scope": "广州", "min_spots": 2}
    same_city = [{"spot": "广州塔"}, {"spot": "陈家祠"}, {"spot": "沙面岛"}]
    mixed = [{"spot": "广州塔"}, {"spot": "圆明新园"}, {"spot": "情侣路"}]
    one_spot = [{"spot": "广州塔"}, {"spot": "广州塔"}]
    assert E._row_hits(city_q, same_city)[1] is True
    assert E._row_hits(city_q, mixed)[1] is False
    assert E._row_hits(city_q, one_spot)[1] is False


def test_kb_eval_hit_needs_spot_and_gold_word():
    """命中=景点对上且正文含 gold 词；只对一半都不算，不用模型判语义。"""
    E = _load_kb_eval()
    q = {"id": 1, "q": "广州塔门票多少钱", "spot": "广州塔",
         "gold": ["元", "票价", "门票"]}
    good = {"spot": "广州塔", "title": "广州塔攻略", "url": "https://gz.bendibao.com/a",
            "text": "广州塔门票 150 元起", "score": 1.0}
    wrong_spot = dict(good, spot="长隆野生动物世界")
    no_gold = dict(good, text="广州塔在广州城市新中轴线上")
    assert E.chunk_result(good, q)["hit"] is True
    assert E.chunk_result(wrong_spot, q)["hit"] is False
    assert E.chunk_result(no_gold, q)["hit"] is False

    rows = E.evaluate([q], query=lambda _q: [good, wrong_spot])
    assert rows[0]["top1_hit"] and rows[0]["top3_hit"]
    assert rows[0]["top3"][0]["domain"] == "gz.bendibao.com"

    # 汇总：3 题里 top1 中 1 题、top3 中 2 题
    fake = [dict(id=1, elapsed_s=1.0, top1_hit=True, top3_hit=True),
            dict(id=2, elapsed_s=2.0, top1_hit=False, top3_hit=True),
            dict(id=3, elapsed_s=3.0, top1_hit=False, top3_hit=False)]
    s = E.summarize(fake)
    assert (s["top1_hits"], s["top3_hits"], s["answerable"]) == (1, 2, 3)
    assert s["top1_rate"] == round(1 / 3, 4) and s["median_s"] == 2.0

    # 库里 0 篇的题不计入分母，单独列出来
    fake.append(dict(id=4, q="西樵山徒步路线", elapsed_s=9.0, top1_hit=False,
                     top3_hit=False, answerable=False, no_answer_reason="库里 0 篇"))
    s2 = E.summarize(fake)
    assert s2["total"] == 4 and s2["answerable"] == 3
    assert (s2["top1_hits"], s2["top3_hits"]) == (1, 2)
    assert s2["no_answer"][0]["id"] == 4 and "0 篇" in s2["no_answer"][0]["reason"]
    comp0 = E.compare({"questions": [{"id": 4, "top3_hit": False, "answerable": False}]},
                      [fake[3]])
    assert comp0["improved"] == [] and comp0["regressed"] == []


def test_kb_eval_baseline_diff_lists_improved_and_regressed():
    """重跑对比只比命中：变好的题号进 improved，变差的进 regressed。"""
    E = _load_kb_eval()
    baseline = {"generated_at": "2026-12-11 10:00:00",
                "questions": [{"id": 1, "top3_hit": False},
                              {"id": 2, "top3_hit": True},
                              {"id": 3, "top3_hit": True}]}
    rows = [dict(id=1, top3_hit=True), dict(id=2, top3_hit=False),
            dict(id=3, top3_hit=True)]
    comp = E.compare(baseline, rows)
    assert comp["compared"] is True
    assert comp["improved"] == [1] and comp["regressed"] == [2], comp
    assert E.compare(None, rows)["compared"] is False


def test_build_kb_uses_custom_queries_for_a_spot():
    """补抓交通/季节这类缺口要换问法；给了 queries_map 就按它搜。"""
    import pathlib
    import tempfile

    from gdt import rag_kb as R
    from gdt.search import SearchResult

    d = pathlib.Path(tempfile.mkdtemp())
    asked = []

    def fake_search(q, n=8):
        asked.append(q)
        return [SearchResult("罗浮山怎么去 - 简书", "https://www.jianshu.com/p/rfs",
                             "高铁到惠州北再转大巴")]

    saved = (R.KB_DIR, R.DOCS_PATH, R.online_search, R.extract_article_detail)
    try:
        R.KB_DIR, R.DOCS_PATH = d, d / "docs.jsonl"
        R.online_search = fake_search
        R.extract_article_detail = lambda u: ({"title": "罗浮山怎么去 - 简书",
                                               "text": "罗浮山怎么去：高铁到惠州北站，再转大巴。" * 10}, "")
        out = R.build_kb(["罗浮山"], per_spot=1, budget_s=30,
                         queries_map={"罗浮山": ["罗浮山 高铁 大巴 怎么去"]})
        assert asked == ["罗浮山 高铁 大巴 怎么去"], asked
        assert "新增 1 篇" in out, out
    finally:
        (R.KB_DIR, R.DOCS_PATH, R.online_search, R.extract_article_detail) = saved


def test_extract_article_decodes_gbk_page():
    """本地宝移动版是 GBK 却不带 charset：不按 GBK 解，标题全是乱码会被拒收。"""
    from gdt import rag_kb as R

    body = ("大梅沙海滨公园需要提前预约，免费开放，旺季限流。" * 20)
    html = (f'<html><head><meta charset="gbk"><title>大梅沙海滨公园免费预约</title>'
            f'</head><body><p>{body}</p></body></html>')

    class _Resp:
        status_code = 200
        headers = {"Content-Type": "text/html"}

        def __init__(self):
            self.content = html.encode("gbk")
            self.text = self.content.decode("latin-1")   # 模拟 requests 猜错编码

    saved = R.requests.get
    try:
        R.requests.get = lambda *a, **k: _Resp()
        art, reason = R.extract_article_detail("http://m.bendibao.com/mip/1.html")
        assert art, reason
        assert "大梅沙" in art["title"] and "预约" in art["text"], art
    finally:
        R.requests.get = saved


def test_intent_words_by_question_type():
    """题型关键词只看问句措辞：怎么去→公交，开放时间→几点，票价→元；无题型不加权。"""
    from gdt.rag_kb import _intent_words

    assert "公交" in _intent_words("韩文公祠怎么去")
    assert "开放时间" in _intent_words("广济桥开放时间")
    assert "元" in _intent_words("外伶仃岛船票多少钱")
    assert "骑行" in _intent_words("深圳湾公园骑行路线")
    assert "预约" in _intent_words("大梅沙海滨公园有什么要注意的")
    assert "日出" in _intent_words("白云山看日出要几点起")
    assert _intent_words("长隆和广州塔哪个先去") == ()


def test_kb_body_answer_boost_ranks_answer_chunk_first():
    """泛攻略词面再像问题，正文没答案也要让位给正文真写公交的块；2 词封顶。"""
    import json
    import pathlib
    import tempfile

    from gdt import rag_kb as R

    d = pathlib.Path(tempfile.mkdtemp())
    docs = d / "docs.jsonl"
    rows = [
        dict(id="泛#0", spot="情侣路", platform="p", title="情侣路怎么去最全攻略",
             url="https://a.example.com/1",
             text="情侣路怎么去？情侣路怎么去这篇全讲。海边风景很好，适合散步拍照，周边还有珠海渔女雕像，日落时分尤其漂亮。"),
        dict(id="答#0", spot="情侣路", platform="p", title="珠海观光巴士沿线站点",
             url="https://b.example.com/1",
             text="情侣路怎么去：坐公交9路到海滨泳场站下车，步行即到海边。"),
    ]
    docs.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    saved = (R.DOCS_PATH, R._INDEX, R._INDEX_MTIME, R._embed_inputs)
    try:
        R.DOCS_PATH = docs
        R._INDEX, R._INDEX_MTIME = None, None
        R._embed_inputs = lambda texts: None      # 不联网，只验检索侧
        raw = R.get_index().search("情侣路怎么去", 2)
        assert raw[0].id == "泛#0", [(c.id, c.score) for c in raw]   # 词面排序泛攻略在前
        out = R.kb_query("情侣路怎么去", top_k=2)
        assert out[0].id == "答#0", [(c.id, c.score) for c in out]   # 正文有公交+步行，加权后反超
        # 2 个命中封顶 1.5 倍：泛攻略一个答案词都没有，分数保持原样
        fan = next(c for c in out if c.id == "泛#0")
        raw_fan = next(c for c in raw if c.id == "泛#0")
        assert abs(fan.score - raw_fan.score) < 1e-6, (fan.score, raw_fan.score)
    finally:
        R.DOCS_PATH, R._INDEX, R._INDEX_MTIME, R._embed_inputs = saved


def test_region_ok_spot_name_containing_foreign_province():
    """广州"北京路"名字里带"北京"，不是外地线索；真写北京的照样拒。"""
    from gdt.rag_kb import region_ok, title_matches_spot

    assert region_ok("北京路步行街", "广州北京路步行街一日游攻略-百度经验",
                     "北京路千年古道遗址，位于广州越秀区，地铁公园前站直达。")
    assert region_ok("北京路步行街", "北京路步行街游玩美食攻略",
                     "广州北京路，两千年的老城轴线。")
    assert not region_ok("北京路步行街", "北京 北京路步行街 游玩",
                         "北京的路，跟广州没关系。")
    assert not region_ok("白云山", "洛阳白云山住宿攻略",
                         "河南洛阳嵩县，玉皇顶看日出。")
    # 渔女别名：标题写"渔女雕像"也点得出珠海渔女
    assert title_matches_spot("珠海十大美景渔女雕像游记", "珠海渔女")


def test_baidu_search_primes_cookie_parses_h3_and_blocks_captcha():
    """百度先种首页 cookie 再搜；h3 解析、图片噪声滤掉；验证码页抛 BlockedError。"""
    import gdt.search as S

    calls: list = []

    class FakeResp:
        status_code = 200
        url = "https://www.baidu.com/s?wd=x"

        def __init__(self, text):
            self.text = text

        def raise_for_status(self):
            pass

    class FakeSession:
        def get(self, url, params=None, headers=None, timeout=None):
            calls.append(url)
            if url == "https://www.baidu.com/":
                return FakeResp("<html>home</html>")
            return FakeResp(
                '<h3 class="c-title"><a href="http://www.baidu.com/link?url=abc">陈家祠开放时间攻略</a></h3>'
                '<span class="content-right_x">开放时间9:00</span>'
                '<h3><a href="https://image.baidu.com/search/index">百度图片</a></h3>'
                '<h3><a href="http://www.baidu.com/link?url=def">陈家祠门票</a></h3>')

    orig = S.requests.Session
    S.requests.Session = FakeSession
    try:
        rs = S.BaiduSearch().search("陈家祠 开放时间", 8)
    finally:
        S.requests.Session = orig
    assert calls[0] == "https://www.baidu.com/", calls          # 先种 cookie
    assert any(c.endswith("/s") for c in calls), calls
    assert len(rs) == 2, [r.title for r in rs]                  # 图片噪声被滤
    assert all("image.baidu.com" not in r.url for r in rs)
    assert rs[0].title == "陈家祠开放时间攻略"

    # 验证码页：抛 BlockedError，让熔断冷却这个通道
    class CaptchaSession:
        def get(self, url, params=None, headers=None, timeout=None):
            return FakeResp("<html>请输入验证码 安全验证</html>")

    S.requests.Session = CaptchaSession
    try:
        try:
            S.BaiduSearch().search("陈家祠", 8)
            assert False, "应抛 BlockedError"
        except S.BlockedError:
            pass
    finally:
        S.requests.Session = orig


def test_resolve_link_rejects_baidu_captcha_interstitial():
    """百度跳转落到 wappass 验证码页时返回 None，别把验证码页当文章抓。"""
    import gdt.rag_kb as R

    class FakeResp:
        url = "https://wappass.baidu.com/static/captcha/tuxing.html?ak=x"
        text = "<html>captcha</html>"

    orig = R.requests.get
    R.requests.get = lambda *a, **k: FakeResp()
    try:
        assert R.resolve_link("http://www.baidu.com/link?url=abc") is None
    finally:
        R.requests.get = orig


def test_e2e_three_categories_by_retrieval_and_answer():
    """六类：对 / 库缺 / 生成失误 / 真答错 / 未命中 / LLM 失败，各按证据落位。"""
    E = _load_e2e()
    q = {"id": 2, "city": "广州", "type": "开放时间", "q": "陈家祠开放时间",
         "spot": "陈家祠", "gold": ["开放时间", "9:00"]}
    chunks = [_FakeChunk("陈家祠开放时间 9:00-17:30，周一闭馆。")]

    ok = E.run_one(q, query=lambda s: chunks,
                   llm=_FakeLLM("陈家祠 9:00-17:30 开放，周一闭馆 [1]"))
    assert ok["category"] == E.CAT_CORRECT and ok["top3_hit"] is True, ok

    # 块里有值、回答却没写出来 → 生成失误（漏写）
    wrong = E.run_one(q, query=lambda s: chunks,
                      llm=_FakeLLM("陈家祠需要提前预约，建议早点去。"))
    assert wrong["category"] == E.CAT_GEN_ERROR and wrong["top3_hit"] is True, wrong
    assert wrong["diagnosis"] == E.DIAG_OMITTED, wrong["diagnosis"]
    assert wrong["diagnosis_auto"] is True

    # 块里提到"开放时间"但没有具体时刻、模型也不拒答，只是答了句泛话 → 库缺数据
    blank = [_FakeChunk("陈家祠的开放时间以景区现场公告为准。")]
    miss_value = E.run_one(q, query=lambda s: blank, llm=_FakeLLM("值得一去，建议早点到。"))
    assert miss_value["top3_hit"] is True, "景点对+gold 词仍算检索命中"
    assert miss_value["category"] == E.CAT_KB_MISSING, miss_value
    assert miss_value["diagnosis"] == E.DIAG_NO_VALUE

    miss = E.run_one(q, query=lambda s: [])
    assert miss["category"] == E.CAT_MISS and miss["top3_hit"] is False, miss


def test_kb_answer_feeds_chunks_up_to_ctx_chars_keeping_citation_order():
    """喂给模型的正文按 CTX_CHARS 截断、引用编号与来源列表一一对应，评测共用该常量。"""
    import pathlib
    import tempfile

    import gdt.rag_kb as R

    class _C:
        def __init__(self, title, text, url):
            self.title, self.text, self.url = title, text, url
            self.platform, self.spot, self.score = "测试站", "广州塔", 1.0

    class _L:
        available = True
        seen = None

        def chat(self, messages, **kw):
            _L.seen = messages
            return {"content": "答 [1][2]"}

    long_a = "甲" * (R.CTX_CHARS + 50)      # 超过上限，应在 CTX_CHARS 处被切
    long_b = "乙" * 40                      # 不足上限，应原样喂进去
    chunks = [_C("标题A", long_a, "https://a.example/1"),
              _C("标题B", long_b, "https://b.example/2")]
    tmp = pathlib.Path(tempfile.mkdtemp()) / "docs.jsonl"
    tmp.write_text("{}", encoding="utf-8")
    saved = (R.kb_query, R.get_llm, R.DOCS_PATH)
    try:
        R.kb_query = lambda q, s=None: chunks
        R.get_llm = lambda: _L()
        R.DOCS_PATH = tmp
        out = R.kb_answer("广州塔门票多少钱")
    finally:
        R.kb_query, R.get_llm, R.DOCS_PATH = saved

    prompt = _L.seen[1]["content"]
    assert "甲" * R.CTX_CHARS in prompt, "上限内的正文要完整喂进去"
    assert "甲" * (R.CTX_CHARS + 1) not in prompt, "不能超出 CTX_CHARS"
    assert long_b in prompt
    assert "[1] 《标题A》" in prompt and "[2] 《标题B》" in prompt, prompt[:200]
    # 来源列表的顺序必须与 [1][2] 对得上
    src = out.split("\n\n来源：\n")[1].splitlines()
    assert src[0].startswith("[1] 标题A") and src[1].startswith("[2] 标题B"), src
    assert R.CTX_CHARS >= 400, "截断长度不能比原来 280 还紧"


def test_e2e_uses_same_ctx_chars_as_kb_answer():
    """评测和线上不能各写一个截断长度（之前各 280，改一处忘另一处会得出假结论）。"""
    import gdt.rag_kb as R

    E = _load_e2e()
    assert E.CTX_CHARS == R.CTX_CHARS, (E.CTX_CHARS, R.CTX_CHARS)


def test_e2e_refusal_gate_catches_all_refusal_wordings():
    """拒答各种说法都要拦住：未能找到/未查到/无法得知/资料未提供/没有找到/无法给出。"""
    E = _load_e2e()
    for ans in ("根据所提供的资料，未能找到世界之窗的门票价格信息。",
                "根据现有资料，未查到广济桥的具体开放时间，无法给出准确时刻。",
                "所给资料中没有提供具体的住宿区域信息，无法得知。",
                "资料未提供门票价格。",
                "抱歉，没有找到丹霞山门票的具体价格。",
                "根据资料无法给出确定答案。",
                "抱歉，所提供的资料中没有提到世界之窗的门票价格。",):
        assert E._is_refusal(ans), ans

    # 边界说明写在后面不算拒答（韩文公祠那题：先给了 110 路公交）
    ok = "可乘坐 110 路公交，在韩文公祠站下车 [1]。资料中未提供其他公交线路。"
    assert E._is_refusal(ok) is False, ok


def test_e2e_free_is_a_valid_ticket_answer():
    """票价题答"免费/免门票"且块里有依据就算答对，不能因为没金额判错。"""
    E = _load_e2e()
    q = {"id": 10, "city": "佛山", "type": "门票价格", "q": "西樵山门票多少钱",
         "spot": "西樵山", "gold": ["元", "门票", "票价"]}
    free_block = [_FakeChunk("西樵山 2024 年起免门票，直接进山。", spot="西樵山")]
    assert E.chunk_covers(q, free_block) is True
    assert E.answer_has_value(q, "西樵山现在免门票，不用买票 [1]。") is True
    row = E.run_one(q, query=lambda s: free_block,
                    llm=_FakeLLM("西樵山现在免门票，不用买票 [1]。"))
    assert row["category"] == E.CAT_CORRECT, row

    # 裸"免费"不是票价依据：世界之窗那题块里"门口小镇免费"说的是镇子
    q2 = {"id": 4, "city": "深圳", "type": "门票价格", "q": "世界之窗门票价格",
          "spot": "世界之窗", "gold": ["元", "票价", "门票"]}
    town_free = [_FakeChunk("世界之窗门口有个梅拉日亚小镇，免费开放，适合拍照。",
                            spot="世界之窗")]
    assert E.chunk_covers(q2, town_free) is False, "镇子免费不是门票免费"

    # "300元"里的"0元"、"进入园区"里的"入园"都不能当票价依据（真踩过）
    hotel = [_FakeChunk("附近酒店 300元 起，进入园区后往左走就是铁塔。",
                        spot="世界之窗")]
    assert E.chunk_covers(q2, hotel) is False, "酒店价与'入园'不是门票价"


def test_e2e_diagnosis_splits_omitted_fabricated_and_off_target():
    """答错细分：漏写 / 写错编造 / 答偏（块里有值但不是这题问的那件事）。"""
    E = _load_e2e()
    q = {"id": 2, "city": "广州", "type": "开放时间", "q": "陈家祠开放时间",
         "spot": "陈家祠", "gold": ["开放时间", "9:00"]}
    has = [_FakeChunk("陈家祠开放时间 9:00-17:30，售票到 17:00。")]
    blank = [_FakeChunk("陈家祠是岭南建筑代表，木雕砖雕很值得看。")]

    assert E.classify(q, blank, "建议提前预约。", True, "")[0] == E.CAT_KB_MISSING
    assert E.classify(q, has, "建议提前预约，人多。", True, "")[1] == E.DIAG_OMITTED
    assert E.classify(q, has, "一般上午 8 点开门，18:30 关门。", True, "")[1] == E.DIAG_FABRICATED
    # 17:00 是块里真有的值，但问的是几点开，答的是几点停售 → 答偏
    assert E.classify(q, has, "售票到 17:00，逛完大概两小时。", True, "")[1] == E.DIAG_OFF_TARGET
    assert E.classify(q, has, "售票到 17:00，逛完大概两小时。", True, "")[0] == E.CAT_WRONG


def test_e2e_refusal_blames_generation_only_when_blocks_had_value():
    """同样一句拒答：前 3 块有值记生成失误，没值记库缺数据，别把责任推错对象。"""
    E = _load_e2e()
    q = {"id": 36, "group": "同名干扰", "city": "广州", "type": "门票价格",
         "q": "白云山索道多少钱", "spot": "白云山", "gold": ["索道", "元", "票价"]}
    ans = "资料中没有找到白云山索道的票价，无法直接回答。"
    no_price = [_FakeChunk("白云山可以坐索道上山，也可以步行上山。", spot="白云山")]
    with_price = [_FakeChunk("白云山索道票价：上行 25 元，下行 20 元。", spot="白云山")]

    bare = E.run_one(q, query=lambda s: no_price, llm=_FakeLLM(ans))
    assert bare["top3_hit"] is True, "检索侧口径不变：景点对+gold 词即命中"
    assert bare["category"] == E.CAT_KB_MISSING, bare
    assert bare["diagnosis"] == E.DIAG_REFUSED

    stocked = E.run_one(q, query=lambda s: with_price, llm=_FakeLLM(ans))
    assert stocked["category"] == E.CAT_GEN_ERROR, stocked
    assert stocked["diagnosis"] == E.DIAG_REFUSED

    assert E.answer_has_value(q, "索道上行 25 元，下行 20 元 [1]") is True


def test_e2e_wrong_detail_separates_missing_data_from_missing_recall():
    """块里没答案值要分两种：库里也没有（缺数据）vs 库里有没召回（排序问题）。"""
    E = _load_e2e()
    q = {"id": 19, "city": "肇庆", "type": "门票价格", "q": "七星岩门票价格",
         "spot": "七星岩", "gold": ["元", "门票", "票价"]}
    docs = [{"spot": "七星岩", "text": "七星岩门票 78 元，联票 140 元。"},
            {"spot": "七星岩", "text": "七座石灰岩山峰布列如北斗七星。"}]
    assert E.kb_value_stats(q, docs) == (2, 1), E.kb_value_stats(q, docs)
    d = E.detail_for(q, E.CAT_KB_MISSING, E.DIAG_NO_VALUE, docs)
    assert "没召回" in d and "1 块写到了" in d, d

    empty = [{"spot": "七星岩", "text": "七座石灰岩山峰布列如北斗七星。"}]
    assert "数据缺口" in E.detail_for(q, E.CAT_KB_MISSING, E.DIAG_NO_VALUE, empty)
    # 拒答但库里有值：说明是没召回，不是真缺
    refused = E.detail_for(q, E.CAT_KB_MISSING, E.DIAG_REFUSED, docs)
    assert "拒答" in refused and "没召回" in refused, refused

    # 只有库缺数据才追加库内核查
    assert E.detail_for(q, E.CAT_GEN_ERROR, E.DIAG_OMITTED, docs) == ""
    # 比较/城市题没有单一景点可查
    assert E.kb_value_stats({"id": 29, "kind": "compare", "spots": ["广州塔"]}, docs) is None


def test_e2e_llm_failure_is_recorded_not_skipped():
    """LLM 报错/未配置的题单独归类并留原因，不静默当成答错。"""
    E = _load_e2e()
    q = {"id": 2, "city": "广州", "type": "开放时间", "q": "广州塔开放时间",
         "spot": "广州塔", "gold": ["开放时间", "9:00"]}
    chunks = [_FakeChunk("广州塔开放时间：9:00-22:30。", spot="广州塔")]

    row = E.run_one(q, query=lambda s: chunks, llm=_FakeLLM(exc=TimeoutError("超时 90s")))
    assert row["category"] == E.CAT_LLM_ERROR and row["top3_hit"] is True, row
    assert "TimeoutError" in row["llm_error"] and "超时" in row["llm_error"], row["llm_error"]
    assert row["diagnosis"] == "", "失败题不做答错初判"

    off = E.run_one(q, query=lambda s: chunks, llm=_FakeLLM(available=False))
    assert off["category"] == E.CAT_LLM_ERROR and "未配置" in off["llm_error"], off

    # 失败题不进正确率分母：一题失败一题答对 → 判 1 题、1 对
    rows = [row, E.run_one(q, query=lambda s: chunks, llm=_FakeLLM("开放时间 9:00-22:30 [1]"))]
    s = E.summarize(rows)
    assert s["judged"] == 1 and s["correct"] == 1 and s["llm_errors"] == 1, s
    assert s["correct_rate"] == 1.0, s


def test_e2e_city_and_compare_judged_by_spots_not_gold():
    """不点名题看同城景点数够不够，比较题看两个景点是否都提到，不靠 gold 词。"""
    E = _load_e2e()
    city_q = {"id": 25, "group": "不点名", "kind": "city", "city": "广州",
              "city_scope": "广州", "min_spots": 2, "q": "带小孩去广州玩哪几个地方",
              "gold": []}
    assert E.answer_has_value(city_q, "推荐广州塔和陈家祠，都适合带娃。") is True
    assert E.answer_has_value(city_q, "广州塔值得一去。") is False
    assert E.answer_has_value(city_q, "推荐珠海圆明新园。") is False, "外地景点不算"

    cmp_q = {"id": 29, "group": "比较", "kind": "compare", "city": "广州",
             "q": "长隆和广州塔哪个先去", "spots": ["长隆野生动物世界", "广州塔"], "gold": []}
    assert E.answer_has_value(cmp_q, "先去长隆野生动物世界，晚上再去广州塔。") is True
    assert E.answer_has_value(cmp_q, "先去广州塔看夜景。") is False

    # 比较题检索命中要两边都有块
    one_side = [_FakeChunk("广州塔夜景。", spot="广州塔")]
    both = one_side + [_FakeChunk("长隆野生动物世界有熊猫。", spot="长隆野生动物世界")]
    assert E.chunk_covers(cmp_q, one_side) is False
    assert E.chunk_covers(cmp_q, both) is True


def test_e2e_summary_groups_not_mixed():
    """分组各算各的，不混算平均；六类计数加起来等于题数，失败不进分母。"""
    E = _load_e2e()
    rows = [dict(id=1, group="点名", category=E.CAT_CORRECT, top3_hit=True, elapsed_s=1.0),
            dict(id=2, group="点名", category=E.CAT_GEN_ERROR, top3_hit=True, elapsed_s=1.0),
            dict(id=3, group="别名", category=E.CAT_MISS, top3_hit=False, elapsed_s=1.0),
            dict(id=4, group="别名", category=E.CAT_LLM_ERROR, top3_hit=True, elapsed_s=1.0)]
    s = E.summarize(rows)
    assert s["groups"]["点名"]["correct_rate"] == 0.5, s["groups"]["点名"]
    assert s["groups"]["别名"]["correct_rate"] == 0.0
    assert s["groups"]["别名"]["retrieval_top3_rate"] == 0.5, s["groups"]["别名"]
    assert (s["correct"] + s["kb_missing"] + s["gen_error"] + s["wrong_answer"]
            + s["retrieval_miss"] + s["llm_errors"]) == 4, s
    assert s["wrong_total"] == 1, s["wrong_total"]
    assert s["judged"] == 3 and s["error_ids"] == [4]


def test_e2e_questions_reuse_kb_eval_and_prompt_has_context():
    """题目与 kb_eval 是同一份（口径不分叉），且喂给模型的确实是检索块原文。"""
    E = _load_e2e()
    assert E.QUESTIONS is E.E.QUESTIONS, "两边必须是同一个 QUESTIONS 对象"
    assert len(E.QUESTIONS) == 36

    llm = _FakeLLM("9:00 开门 [1]")
    q = {"id": 2, "city": "广州", "type": "开放时间", "q": "陈家祠开放时间",
         "spot": "陈家祠", "gold": ["9:00"]}
    E.run_one(q, query=lambda s: [_FakeChunk("陈家祠开放时间 9:00-17:30，周一闭馆。")], llm=llm)
    sent = llm.seen[0]["messages"]
    assert sent[0]["role"] == "system" and "只依据给定资料" in sent[0]["content"]
    assert "陈家祠开放时间 9:00-17:30" in sent[1]["content"], "检索块原文要进 prompt"
    assert llm.seen[0]["temperature"] == 0.2 and llm.seen[0]["retries"] == 2


def test_eval_split_price_questions_from_rag_metrics():
    """口径：36 题里 11 道票价移出 RAG 分母，25 道攻略类是主指标；题目与 gold 不变。"""
    E = _load_kb_eval()
    prices = [q["id"] for q in E.QUESTIONS if E.is_price_question(q)]
    assert prices == [1, 4, 8, 11, 19, 21, 22, 23, 34, 35, 36], prices
    assert len(E.QUESTIONS) - len(prices) == 25
    s = E.summarize(E.evaluate(E.QUESTIONS, query=lambda _q: []))
    assert s["answerable"] == 25 and s["price_questions"]["answerable"] == 11
    assert s["top1_hits"] == 0 and s["price_questions"]["top1_hits"] == 0
    assert s["rag_ids"] == [q["id"] for q in E.QUESTIONS if q["id"] not in prices]

    E2 = _load_e2e()
    rows = [dict(id=q["id"], group=q.get("group", "点名"), category=E2.CAT_CORRECT,
                 top3_hit=True, elapsed_s=0.1, type=q.get("type", ""), q=q["q"],
                 gold=q.get("gold", []), answerable=True) for q in E.QUESTIONS]
    s2 = E2.summarize(rows)
    assert s2["answerable"] == 25 and s2["correct"] == 25 and s2["correct_rate"] == 1.0
    assert s2["price_questions"]["answerable"] == 11
    assert s2["price_questions"]["ids"] == prices


def test_kb_answer_shape_boost_prefers_clock_chunk_over_article_header():
    """同一篇拆多块：页头带"开放时间"字样但没有时刻，正文块真写时间（时刻贴着开放）。
    答案形态加权后兄弟块顶到该篇代表位，URL 去重不再把真答案块丢掉。"""
    import json
    import pathlib
    import tempfile

    from gdt import rag_kb as R

    d = pathlib.Path(tempfile.mkdtemp())
    docs = d / "docs.jsonl"
    rows = [
        dict(id="陈家祠#0", spot="陈家祠", platform="p",
             title="陈家祠开放时间,陈家祠游玩攻略-去哪儿攻略",
             url="https://q.example.com/poi/1",
             text="2026陈家祠开放时间,广州陈家祠游玩攻略,陈家祠游览攻略路线/地址/开放时间-【去哪儿攻略】"
                  " 去哪儿攻略APP 体验更流畅，还能赢积分换大奖 马上下载 首页 景点门票"),
        dict(id="陈家祠#1", spot="陈家祠", platform="p",
             title="陈家祠开放时间,陈家祠游玩攻略-去哪儿攻略",
             url="https://q.example.com/poi/1",
             text="陈家祠开放时间：每日9:00-17:30（17:00停止入场），逢周一闭馆，旁边就是地铁一号线。"),
        dict(id="陈家祠#2", spot="陈家祠", platform="p",
             title="陈家祠一日游攻略 - 百度经验",
             url="https://j.example.com/a/2",
             text="陈家祠一日游：提前查询陈家祠的开放时间和门票，园区不大，逛一圈一个半小时。"),
    ]
    docs.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    saved = (R.DOCS_PATH, R._INDEX, R._INDEX_MTIME, R._embed_inputs)
    try:
        R.DOCS_PATH = docs
        R._INDEX, R._INDEX_MTIME = None, None
        R._embed_inputs = lambda texts: None      # 不联网，只验检索侧
        out = R.kb_query("陈家祠开放时间", top_k=3)
        assert out[0].id == "陈家祠#1", [(c.id, c.score) for c in out]   # 真写时间的块当代表
        assert "9:00" in out[0].text, out[0].text
        assert len(out) == 2, [c.id for c in out]    # 两篇各留一块，同篇另一块被去重
    finally:
        R.DOCS_PATH, R._INDEX, R._INDEX_MTIME, R._embed_inputs = saved


def test_kb_query_pool_enlarged_so_one_long_article_cannot_starve_others():
    """一篇 14 块的泛攻略占满 raw 前 6 时，放大候选池后别的短篇（写价钱那篇）
    仍能进来，而不是按 URL 去重后只剩长文 1 块。"""
    import json
    import pathlib
    import tempfile

    from gdt import rag_kb as R

    d = pathlib.Path(tempfile.mkdtemp())
    docs = d / "docs.jsonl"
    rows = [dict(id=f"七星岩#A{i}", spot="七星岩", platform="p",
                 title="七星岩门票价格 七星岩游玩攻略 门票 票价",
                 url="https://long.example.com/a",
                 text=f"七星岩门票价格 七星岩景区 游玩攻略 第{i}段：七星岩门票 门票 这里讲景点介绍和交通，没有写具体价格。")
            for i in range(14)]
    rows.append(dict(id="七星岩#B0", spot="七星岩", platform="p",
                     title="七星岩旅游攻略 - 简书",
                     url="https://short.example.com/b",
                     text="七星岩实行一票通制，成人门票价格为60元/人，学生半价。建议从东门进，高铁到肇庆东站转公交。"))
    docs.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    saved = (R.DOCS_PATH, R._INDEX, R._INDEX_MTIME, R._embed_inputs)
    try:
        R.DOCS_PATH = docs
        R._INDEX, R._INDEX_MTIME = None, None
        R._embed_inputs = lambda texts: None
        raw = R.get_index().search("七星岩门票价格", 6)          # 旧池大小：前 6 全是长文
        assert all(c.id.startswith("七星岩#A") for c in raw), [c.id for c in raw]
        out = R.kb_query("七星岩门票价格", top_k=3)
        assert any(c.id == "七星岩#B0" for c in out), [c.id for c in out]
        assert any(c.id.startswith("七星岩#A") for c in out), [c.id for c in out]  # 长文仍占一席（URL 去重后只留一块）
    finally:
        R.DOCS_PATH, R._INDEX, R._INDEX_MTIME, R._embed_inputs = saved


def test_answer_shape_weight_only_applies_to_clock_questions():
    """答案形态加权只用于攻略类的"开放时间"题；票价已划归实时联网，RAG 侧不再特判。"""
    from gdt.rag_kb import _answer_shape_weight

    assert _answer_shape_weight("清晖园门票多少钱", "门票今日最低价 ¥ 26 起") == 1.0   # 票价不特判
    assert _answer_shape_weight("陈家祠开放时间", "开放时间：每日9:00-17:30") == 1.25
    assert _answer_shape_weight("陈家祠开放时间", "灯光秀 20:00 开始") == 1.0
    assert _answer_shape_weight("深圳湾公园骑行路线", "绿道骑行 9:00 开放") == 1.0   # 非时间题不加


def test_fetch_live_price_uses_live_search_not_kb():
    """票价改实时联网：不读 RAG 知识库（kb_query 一旦被调用就报错），
    搜索摘要里有"门票…元"就直接用摘要，不必抓正文。"""
    from gdt import booking, rag_kb, search

    def _boom(*a, **k):
        raise AssertionError("fetch_live_price 不应该再查本地知识库")

    hits = [search.SearchResult(title="广州塔门票多少钱-广州本地宝",
                                url="https://gz.bendibao.com/tour/1.shtml",
                                snippet="广州塔门票：成人票150元/人，摩天轮另收费。")]
    saved_s, saved_k = search.online_search, rag_kb.kb_query
    try:
        search.online_search = lambda q, n=8: hits
        rag_kb.kb_query = _boom
        v, src = booking.fetch_live_price("广州塔")
        assert v == 150.0 and "本地宝" in src
        search.online_search = lambda q, n=8: []      # 摘要里没价 → 返回 None，不编造
        assert booking.fetch_live_price("广州塔") == (None, "")
    finally:
        search.online_search, rag_kb.kb_query = saved_s, saved_k


def test_price_from_text_requires_price_near_ticket_words():
    from gdt.booking import _price_from_text
    assert _price_from_text("门口酒店 ¥35 起，环境不错") is None
    assert _price_from_text("门票今日最低价 ¥26 起") == (26.0, "门票价")
    assert _price_from_text("成人票价格60元/人") == (60.0, "门票价")
    assert _price_from_text("西樵山免门票") == (0.0, "免门票")
    # 特定人群优惠不算景区整体免票（"儿童免票"曾把世界之窗/长隆/长隆海洋王国误判成 0 元）
    assert _price_from_text("儿童身高1.2米（不含）免费；70周岁以上凭身份证可享受免票入园") is None
    assert _price_from_text("1.2米以下儿童免门票") is None
    # 索道/船票这类票种也要认（"白云山索道单程25元"不带"票价"二字）
    assert _price_from_text("白云山索道单程25元，往返40元") == (25.0, "交通票")
    assert _price_from_text("外伶仃岛香洲港船票120元/人") == (120.0, "门票价")
    # 摘要层不认免门票（网友感叹"感谢你们的免门票"不能当 0 元）
    assert _price_from_text("七星岩，感谢你们的免门票！", allow_free=False) is None


def test_price_from_text_rejects_context_mismatch():
    """抽价上下文校验：只收贴着票种词、像正价票的金额，拒掉餐券/押金/优惠票种等误抽。"""
    from gdt.booking import _price_from_text as f
    # 外伶仃岛实测误抽：“船票+10元餐券169元”里的 10 元不是票价
    assert f("【成人】船票+10元餐券169元 【儿童】船票+10元餐券89元") is None
    assert f("珠海外伶仃岛船票价格：横琴码头出发：145元/人(单程)") == (145.0, "门票价")
    # 世界之窗实测误抽：168 是青少年票，220 才是全天成人票（数字在票种前）
    assert f("深圳世界之窗现有220元全天成人票，168元青少年票，110元儿童/长者票等门票") == (220.0, "门票价")
    assert f("世界之窗门票，成人票，168元青少年票/110元儿童票") is None
    # 附加消费不是票价
    assert f("门票押金50元，游玩后原路退回") is None
    assert f("门票+导览20元") is None
    assert f("门票价格100元，另收停车费20元") == (100.0, "门票价")
    # 优惠票种/折扣价不算正价
    assert f("半票15元，游客凭学生证购买") is None
    assert f("成人门票半价20元") is None
    assert f("门票价格为成人全票20元/人，半票15元/人") == (20.0, "门票价")
    # 正价票与免票判定都保留
    assert f("成人票价格60元/人") == (60.0, "门票价")
    assert f("门票今日最低价 ¥26 起") == (26.0, "门票价")
    assert f("西樵山免门票") == (0.0, "免门票")
    assert f("1.2米以下儿童免门票") is None
    assert f("白云山索道单程25元，往返40元") == (25.0, "交通票")


def test_baidu_snippet_reads_new_card_class():
    """百度新版结果卡摘要在 summary-gap_/summary-text_ 里，旧 content-right_ 读不到。"""
    from gdt.search import _baidu_snippet
    new_blk = ("<span class='tts-b-hl'>广州塔</span>"
               "<div class='cos-color-text-tiny summary-gap_68jXq'>门票价格：成人票150元/人</div>")
    assert "成人票150元" in _baidu_snippet(new_blk)
    old_blk = '<span class="content-right_1abc">门票 120 元</span>'
    assert _baidu_snippet(old_blk) == "门票 120 元"
    assert _baidu_snippet("<div class='other'>正文无摘要</div>") == ""


def test_so360_parses_mobile_cards_and_decodes_jump_url():
    """360 走移动版 m.so.com：res-title + summary，跳转链接的 u= 解成真实 URL。"""
    from urllib.parse import quote
    from gdt import search as S

    real = "http://m.fs.bendibao.com/tour/2021820/104327.shtm"
    html = (
        '<div class="g-card res-list"><a class=alink href="https://m.so.com/jump?u='
        + quote(real, safe="") + '&m=abc&from=m.so.com"><h3 class="res-title">清晖园门票价格一览</h3></a>'
        '<div class="res-con"><div class="summary sumext-line-3">清晖园门票价格常规票15元/张</div></div></div>'
        '<div class="res-list"><a href="https://m.so.com/jump?u=x"><h3 class="res-title">清晖园 门票 多少钱_猜您关注</h3></a></div>'
    )

    class _R:
        url = "https://m.so.com/s?q=x"
        text = html

        def raise_for_status(self):
            pass

    saved = S.requests.get
    try:
        S.requests.get = lambda *a, **k: _R()
        res = S.So360Search().search("清晖园 门票 多少钱", 8)
        assert len(res) == 1, res                       # "猜您关注"噪声卡被滤掉
        assert res[0].url == real, res[0].url
        assert "15元" in res[0].snippet
    finally:
        S.requests.get = saved


def test_fetch_live_price_uses_ticket_topic_and_skips_snippet_free():
    """问"索道多少钱"要拿索道去搜（搜"门票"会拿回门票价）；摘要里的免门票不认。"""
    from gdt import booking, search

    seen: list[str] = []

    def fake_search(q, n=8):
        seen.append(q)
        if "索道" in q:
            return [search.SearchResult(
                "白云山索道多少钱", "https://www.baiyunshan.com.cn/x",
                "白云山索道票价：单程上行25元，往返45元。")]
        return [search.SearchResult(
            "七星岩，感谢你们的免门票！", "https://www.douyin.com/note/1",
            "七星岩，感谢你们的免门票！这个城市值得再来！")]

    saved = search.online_search
    try:
        search.online_search = fake_search
        v, src = booking.fetch_live_price("白云山", "白云山索道多少钱")
        assert v == 25.0 and any("索道" in q for q in seen), (v, seen)
        # 摘要口径下"免门票"不算价；页面链因未模拟会返回 None，不能返回 0
        v2, _ = booking.fetch_live_price("七星岩", "七星岩门票价格")
        assert v2 is None, v2
    finally:
        search.online_search = saved


def test_ticket_price_question_routes_to_live_price_not_kb():
    """规则路由：问"XX门票多少钱"走实时价格工具，kb_answer 不被调用；
    "门票怎么选"这类攻略问题仍走知识库。"""
    from gdt import agent as A

    ag = A.TripAgent()
    called = []
    saved_live, saved_kb, saved_direct = (A.booking.fetch_live_price, A.kb_answer,
                                          A.booking.resolve_direct_links)
    try:
        A.booking.fetch_live_price = lambda name, ask="": (150.0, "本地宝《广州塔门票》https://x")
        A.booking.resolve_direct_links = lambda name: {}
        A.booking.clear_compare_cache()
        A.kb_answer = lambda *a, **k: called.append("kb") or "kb-answer"
        out = ag._rule_turn("广州塔门票多少钱")
        assert "实时参考价" in out and "150" in out and not called
        assert "多平台比价直达" in out and "美团" in out and "大众点评" in out
        assert ag._rule_turn("广州塔门票怎么选") == "kb-answer" and called
        assert "live_ticket_price" in [s["function"]["name"] for s in A.TOOL_SPECS]
    finally:
        (A.booking.fetch_live_price, A.kb_answer,
         A.booking.resolve_direct_links) = saved_live, saved_kb, saved_direct
        A.booking.clear_compare_cache()


def test_aggregate_intent_detection():
    """聚合意图识别正例/反例，普通问答与行程题不能被误判。"""
    from gdt.aggregate import detect_aggregate
    pos = [
        "广东有哪些5A级旅游景区？至少列出4个。",
        "广东有哪些景点周一闭馆？",
        "广州有哪些免费好逛的景点？",
        "广东省内收费的5A级景区有多少个？分别是哪些？",
        "哪个城市免费景点最多？列出该城市免费景点。",
        "哪些景点适合带老人去？",
        "哪些景点适合带娃/亲子游？",
        "广东省内哪些景点参观需要提前预约？",
        "盘点一下深圳免费开放的景点",
    ]
    for q in pos:
        spec = detect_aggregate(q)
        assert spec and spec.get("dims"), f"应识别为聚合题：{q} -> {spec}"
    neg = [
        "广州塔门票多少钱？",
        "世界之窗有哪些项目值得玩？",
        "丹霞山怎么去？",
        "带腿脚不好的爸妈在广州玩一天，不想爬山，推荐3个点并说明怎么走。",
        "从深圳出发周末两天带5岁孩子怎么安排路线和住宿？",
        "长隆野生动物世界和珠海长隆海洋王国哪个更值得去？",
    ]
    for q in neg:
        assert detect_aggregate(q) is None, f"不应识别为聚合题：{q} -> {detect_aggregate(q)}"


def test_aggregate_evidence_rules():
    """免费/闭馆/等级/预约/老人/带娃证据规则去噪。"""
    from gdt import aggregate as AG
    from gdt.data_spots import SPOTS
    by_name = {s.name: s for s in SPOTS}
    s_guangzhou = by_name["广州塔"]  # 仅用于带当前景点名的普通句子
    s_danxia = by_name["丹霞山"]
    s_yunmen = by_name["云门山玻璃桥"]
    # 免费：窗口排除条件免票；不因同句别的景点学生票误杀
    assert AG._ev_free("南风古灶向佛山市居民以及全国在读大学生免费开放。") is None
    assert AG._ev_free("65周岁以上老人凭身份证免费。") is None
    assert AG._ev_free("停车场免费，车位紧张。") is None
    assert AG._ev_free("越秀公园门票 免费 镇海楼门票 10元，学生半价5元。")
    # 周一闭馆
    assert AG._ev_closed_monday("陈家祠逢周一闭馆，节假日除外。")
    assert AG._ev_closed_monday("该馆周二闭馆。") is None
    assert AG._ev_closed_monday("并非周一闭馆，说法不一需确认。") is None
    # 等级：只认旅游景区/旅游区/AAAAA，排除规划/打造/5A级风景区
    assert AG._ev_level("丹霞山拥有国家5A级旅游区等荣誉。", s_danxia, "5A")
    assert AG._ev_level("孙中山故居按5A标准规划建设。", by_name["孙中山故居"], "5A") is None
    assert AG._ev_level("石室圣心大教堂是国家5A级风景区。", by_name["石室圣心大教堂"], "5A") is None
    assert AG._ev_level("鼎龙湾致力打造5A景区。", by_name["鼎龙湾"], "5A") is None
    # 预约：排除酒店/停车等噪声与别的景点句子
    assert AG._ev_booking("游客需提前在官方公众号实名预约门票。", s_guangzhou)
    assert AG._ev_booking("酒店提供免费预约的码头接送服务。", s_guangzhou) is None
    assert AG._ev_booking("周末停车需提前在交警小程序预约，预约成功方可停放。", s_guangzhou) is None
    assert AG._ev_booking("景区无需预约，可直接入园。", s_guangzhou) is None
    assert AG._ev_booking("丹霞山需要实名预约购票。", s_yunmen) is None
    # 老人/带娃：排除酒店、导游、门票优惠、问句标题等
    assert AG._ev_elder("平缓的步道适合老人小孩，多处设有休息长椅。", s_guangzhou)
    assert AG._ev_elder("带老人小孩不想走路，选景典酒店。", s_guangzhou) is None
    assert AG._ev_elder("60周岁以上老人凭身份证享受半价门票。", s_guangzhou) is None
    assert AG._ev_elder("广州一日游适合老人和小孩吗？", s_guangzhou) is None
    assert AG._ev_family("童乐园是亲子游的好去处，孩子们可以尽情玩耍。", s_guangzhou)
    assert AG._ev_family("酒店配有儿童乐园，适合亲子入住。", s_guangzhou) is None
    assert AG._ev_family("该项目刺激项目多，不适合小孩。", s_guangzhou) is None


def test_aggregate_filters_and_generation():
    """聚合筛选（免费/5A/闭馆/预约/城市排行/空结果）与生成兜底。"""
    from gdt import aggregate as AG

    def doc(spot, text):
        return {"spot": spot, "title": spot + "攻略", "platform": "test",
                "url": f"https://example.com/{spot}", "text": text}

    by = {
        "沙面岛": [doc("沙面岛", "沙面岛免费开放，适合散步拍照。")],
        "越秀公园": [doc("越秀公园", "越秀公园门票 免费 镇海楼门票 10元，学生半价5元。")],
        "丹霞山": [doc("丹霞山", "丹霞山是国家5A级旅游景区，门票100元。")],
        "孙中山故居": [doc("孙中山故居", "孙中山故居按5A标准规划建设，免费开放。")],
        "广东省博物馆": [doc("广东省博物馆", "门票：免费，需提前在公众号实名预约，周一闭馆。")],
        "陈家祠": [doc("陈家祠", "陈家祠逢周一闭馆，门票10元。")],
        "深圳湾公园": [doc("深圳湾公园", "深圳湾公园免费开放，地铁直达。")],
        "莲花山公园": [doc("莲花山公园", "莲花山公园门票：免费，适合带娃。")],
        "东门老街": [doc("东门老街", "东门老街免费开放，适合逛街。")],
    }
    no_llm = type("NoLLM", (), {"available": False})()

    # 免费（广州）
    r = AG.aggregate_answer_detail("广州有哪些免费开放的景点？", llm=no_llm,
                                   docs_index=(by, len(by)))
    spots = {it["spot"] for it in r["items"]}
    assert r["handled"] and spots == {"沙面岛", "越秀公园", "广东省博物馆"}, spots
    assert "来源：" in r["text"] and "https://example.com/沙面岛" in r["text"]
    # 5A：按规划/建设的不能进
    r = AG.aggregate_answer_detail("广东有哪些5A级旅游景区？", llm=no_llm,
                                   docs_index=(by, len(by)))
    assert [it["spot"] for it in r["items"]] == ["丹霞山"], r["items"]
    # 周一闭馆
    r = AG.aggregate_answer_detail("哪些景点周一闭馆？", llm=no_llm,
                                   docs_index=(by, len(by)))
    spots = {it["spot"] for it in r["items"]}
    assert {"广东省博物馆", "陈家祠"} <= spots and "丹霞山" not in spots, spots
    # 预约：结构化 need_book + 正文证据
    r = AG.aggregate_answer_detail("哪些景点需要提前预约？", llm=no_llm,
                                   docs_index=(by, len(by)))
    spots = {it["spot"] for it in r["items"]}
    assert "广东省博物馆" in spots, spots
    # 城市排行：深圳 3 个免费 > 广州 2/3 个
    by_rank = dict(by)
    by_rank["梧桐山"] = [doc("梧桐山", "梧桐山免费开放，适合登山。")]
    r = AG.aggregate_answer_detail("哪个城市免费景点最多？", llm=no_llm,
                                   docs_index=(by_rank, len(by_rank)))
    assert "深圳" in r["text"] and "深圳湾公园" in r["text"], r["text"][:200]
    # 空结果如实说明，不编造景点
    r = AG.aggregate_answer_detail("哪些景点周一闭馆？", llm=no_llm,
                                   docs_index=({}, 0))
    assert r["n_items"] == 0
    assert "没有找到" in r["text"] and "丹霞山" not in r["text"]
    # LLM 整理：拿到全部条目，回答附来源
    seen = {}

    class _FakeLLM:
        available = True
        def chat(self, messages, **kw):
            seen["messages"] = messages
            return {"content": "整理的清单 [1][2]"}

    r = AG.aggregate_answer_detail("广州有哪些免费开放的景点？", llm=_FakeLLM(),
                                   docs_index=(by, len(by)))
    assert "整理的清单" in r["text"] and "来源：" in r["text"]
    assert "全部列出" in seen["messages"][0]["content"]
    user = seen["messages"][1]["content"]
    for it in r["items"]:
        assert it["spot"] in user, it["spot"]


def test_kb_answer_routes_aggregate_and_rag():
    """kb_answer 入口分流——聚合题走聚合通道，普通题仍走 RAG。"""
    import gdt.aggregate as AG
    import gdt.rag_kb as RK
    saved_agg, saved_q = AG.aggregate_answer, RK.kb_query
    try:
        called = {"agg": 0, "q": 0}

        def fake_agg(q):
            # 只在确实识别为聚合题时才“命中”，模拟真实 aggregate_answer 的分流语义
            if AG.detect_aggregate(q) is None:
                return None
            called["agg"] += 1
            return "AGG_ANSWER"

        def fake_q(q, spot=None):
            called["q"] += 1
            return []

        AG.aggregate_answer = fake_agg
        RK.kb_query = fake_q
        # 聚合题：不走向量检索
        out = RK.kb_answer("广东有哪些5A级旅游景区？")
        assert out == "AGG_ANSWER" and called == {"agg": 1, "q": 0}, (out, called)
        # 普通题：不走聚合通道（这里 fake_agg 若被调用会返回 AGG_ANSWER 且计数）
        called["agg"] = 0
        out = RK.kb_answer("广州塔门票多少钱？")
        assert called["agg"] == 0 and called["q"] == 1 and out != "AGG_ANSWER", (out, called)
    finally:
        AG.aggregate_answer = saved_agg
        RK.kb_query = saved_q


def test_kb_answer_llm_timeout_falls_back_to_raw_chunks():
    """kb_answer 生成限时 20s/retries=0；超时或异常直接回退攻略原文摘录。"""
    import pathlib
    import tempfile
    import time
    import gdt.rag_kb as R

    class _C:
        def __init__(self):
            self.title, self.text, self.url = "广州塔攻略", "开放时间与游玩路线原文", "https://x/1"
            self.platform, self.spot, self.score = "测试站", "广州塔", 1.0

    class _L:
        available = True
        seen = None

        def chat(self, messages, **kw):
            _L.seen = dict(kw)
            time.sleep(0.15)
            raise TimeoutError("upstream read timeout")

    tmp = pathlib.Path(tempfile.mkdtemp()) / "docs.jsonl"
    tmp.write_text("{}", encoding="utf-8")
    saved = (R.kb_query, R.get_llm, R.DOCS_PATH)
    try:
        R.kb_query = lambda q, s=None: [_C()]
        R.get_llm = lambda: _L()
        R.DOCS_PATH = tmp
        t0 = time.monotonic()
        out = R.kb_answer("广州塔几点去合适", "广州塔")
        cost = time.monotonic() - t0
    finally:
        R.kb_query, R.get_llm, R.DOCS_PATH = saved
    assert cost < 1.0, cost
    assert _L.seen and _L.seen.get("timeout") == 20 and _L.seen.get("retries") == 0, _L.seen
    assert "最相关的攻略原文" in out and "开放时间与游玩路线原文" in out, out


def test_ticket_policy_routes_to_live_price_and_prompt():
    """要门票/学生优惠属时效信息：提示词和规则路由都优先进 live_ticket_price。"""
    import gdt.agent as A

    prompt = A.build_system_prompt()
    assert "学生票" in prompt and "免票政策" in prompt and "稳定攻略" in prompt, prompt[:500]
    specs = {s["function"]["name"]: s["function"]["description"] for s in A.TOOL_SPECS}
    assert "学生票" in specs["live_ticket_price"] and "优惠" in specs["live_ticket_price"]
    assert "稳定攻略" in specs["kb_ask"]

    ag = A.TripAgent()
    called = []
    orig_live, orig_kb = A.tool_live_price, A.tool_kb_ask
    try:
        A.tool_live_price = lambda ctx, spot, ask="": (
            called.append(("live", spot, ask)) or "live-answer")
        A.tool_kb_ask = lambda *a, **k: called.append(("kb",)) or "kb-answer"
        q = "广州塔要门票吗，学生有没有优惠，几点去比较合适"
        assert ag._rule_turn(q) == "live-answer"
        assert called == [("live", "广州塔", q)], called
        called.clear()
        assert A._dispatch(ag.ctx, "live_ticket_price",
                           {"spot": "广州塔", "question": q}) == "live-answer"
        assert called == [("live", "广州塔", q)], called
        called.clear()
        assert ag._rule_turn("广州塔开放时间") == "kb-answer"
        assert ("kb",) in called, called
    finally:
        A.tool_live_price, A.tool_kb_ask = orig_live, orig_kb


def test_kb_build_guard_blocks_non_kb_intent_in_stream():
    """普通问答里模型误调 kb_build 被拦截，回填提示并继续下一轮。"""
    import gdt.agent as A

    class _LLM:
        available = True

        def __init__(self):
            self.calls = 0
            self.tool_msgs = []

        def chat_stream(self, messages, **kw):
            self.calls += 1
            if self.calls == 1:
                yield ("tool_calls", [{"id": "c1", "name": "kb_build",
                                       "args": '{"spots":"广州塔"}', "final": ""}])
                yield ("final", "")
            else:
                self.tool_msgs = [m.get("content", "") for m in messages
                                  if m.get("role") == "tool"]
                yield ("text", "下一轮正常回答")
                yield ("final", "下一轮正常回答")

        def chat(self, messages, **kw):
            return {"role": "assistant", "content": "普通消息正常响应"}

    ag = A.TripAgent()
    llm = _LLM()
    ag.llm = llm
    ag._HEARTBEAT_SEC = 100
    dispatched = []
    orig = A._dispatch

    def spy(ctx, name, args):
        dispatched.append(name)
        return "不该执行"

    A._dispatch = spy
    try:
        evs = list(ag.handle_stream("广州塔开放时间"))
        statuses = [p for k, p in evs if k == "status"]
        txt = "".join(p for k, p in evs if k == "text")
        assert any("⏹ 跳过 kb_build（非入库意图）" in s for s in statuses), statuses
        assert not dispatched, f"非入库意图不该执行 kb_build：{dispatched}"
        assert any("当前不是入库请求，不要调用 kb_build" in m for m in llm.tool_msgs), llm.tool_msgs
        assert "下一轮正常回答" in txt and llm.calls == 2, (txt, llm.calls)
        assert ag.lock.acquire(blocking=False), "拦截后锁应已释放"
        ag.lock.release()
    finally:
        A._dispatch = orig


def test_kb_build_explicit_intent_allowed_and_llm_turn_blocks_non_intent():
    """明确说“入库”时 kb_build 正常放行；非流式 _llm_turn 同样拦截非入库误调。"""
    import gdt.agent as A

    class _StreamLLM:
        available = True

        def __init__(self):
            self.calls = 0
            self.tool_msgs = []

        def chat_stream(self, messages, **kw):
            self.calls += 1
            if self.calls == 1:
                yield ("tool_calls", [{"id": "c1", "name": "kb_build",
                                       "args": '{"spots":"广州塔"}', "final": ""}])
                yield ("final", "")
            else:
                self.tool_msgs = [m.get("content", "") for m in messages
                                  if m.get("role") == "tool"]
                yield ("text", "入库完成")
                yield ("final", "入库完成")

    dispatched = []
    orig = A._dispatch

    def fake_dispatch(ctx, name, args):
        dispatched.append((name, args.get("spots")))
        return "KB_BUILD_OK"

    A._dispatch = fake_dispatch
    try:
        ag = A.TripAgent()
        ag.llm = _StreamLLM()
        ag._HEARTBEAT_SEC = 100
        evs = list(ag._handle_stream("帮我入库 广州塔"))
        statuses = [p for k, p in evs if k == "status"]
        assert dispatched == [("kb_build", "广州塔")], dispatched
        assert any("KB_BUILD_OK" in m for m in ag.llm.tool_msgs), ag.llm.tool_msgs
        assert not any("跳过 kb_build" in s for s in statuses), statuses
        assert "入库完成" in "".join(p for k, p in evs if k == "text")

        class _ChatLLM:
            available = True

            def __init__(self):
                self.calls = 0
                self.tool_msgs = []

            def chat(self, messages, **kw):
                self.calls += 1
                if self.calls == 1:
                    return {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "c1", "type": "function",
                         "function": {"name": "kb_build", "arguments": '{"spots":"广州塔"}'}}]}
                self.tool_msgs = [m.get("content", "") for m in messages
                                  if m.get("role") == "tool"]
                return {"role": "assistant", "content": "非入库被拦截后正常回答"}

        ag2 = A.TripAgent()
        llm2 = _ChatLLM()
        ag2.llm = llm2
        before = len(dispatched)
        out = ag2.handle("广州塔开放时间")
        assert len(dispatched) == before, f"_llm_turn 也没执行 kb_build：{dispatched}"
        assert any("当前不是入库请求，不要调用 kb_build" in m for m in llm2.tool_msgs), llm2.tool_msgs
        assert "非入库被拦截后正常回答" in out and llm2.calls == 2, (out, llm2.calls)
    finally:
        A._dispatch = orig


def test_kb_build_prompt_spec_and_ticket_policy_routing():
    """提示词/工具描述收紧 kb_build；要门票/学生优惠组合问句仍优先进 live_ticket_price。"""
    import gdt.agent as A

    prompt = A.build_system_prompt()
    assert "严禁调用 kb_build" in prompt and "普通问答" in prompt, prompt[:600]
    specs = {s["function"]["name"]: s["function"]["description"] for s in A.TOOL_SPECS}
    assert "仅在用户明确说" in specs["kb_build"] and "严禁调用" in specs["kb_build"]
    assert "普通问答" in specs["kb_build"]

    ag = A.TripAgent()
    called = []
    orig_live, orig_ask, orig_build = A.tool_live_price, A.tool_kb_ask, A.tool_kb_build
    try:
        A.tool_live_price = lambda ctx, spot, ask="": (
            called.append(("live", spot, ask)) or "live-answer")
        A.tool_kb_ask = lambda *a, **k: called.append(("kb_ask",)) or "kb-answer"
        A.tool_kb_build = lambda *a, **k: called.append(("kb_build",)) or "build-answer"
        for q in ("广州塔要门票吗", "广州塔学生有优惠吗",
                  "广州塔要门票吗，学生有没有优惠，几点去比较合适"):
            called.clear()
            assert ag._rule_turn(q) == "live-answer", q
            assert called == [("live", "广州塔", q)], (q, called)
            assert not any(c[0] == "kb_build" for c in called), called
    finally:
        A.tool_live_price, A.tool_kb_ask, A.tool_kb_build = orig_live, orig_ask, orig_build


def test_rerank_fuse_blends_and_falls_back(monkeypatch):
    """rerank 精排分与检索分按 0.25/0.75 融合后取 top_k；接口异常返回 None 走原顺序。"""
    import gdt.rag_kb as R

    def chunk(i, score):
        return R.Chunk(id=f"c{i}", spot="s", platform="p", title=f"t{i}",
                       url=f"https://e.example.com/{i}", text=f"doc{i}", score=score)

    chunks = [chunk(0, 1.0), chunk(1, 0.9), chunk(2, 0.85)]
    monkeypatch.setattr(R, "RERANK_API_KEY", "test-key")

    class Resp:
        status_code = 200

        def json(self):
            return {"results": [{"index": 2, "relevance_score": 0.99},
                                {"index": 1, "relevance_score": 0.3},
                                {"index": 0, "relevance_score": 0.1}]}

    monkeypatch.setattr(R.requests, "post", lambda *a, **k: Resp())
    out = R._rerank_fuse("q", chunks, 2)
    assert [c.id for c in out] == ["c2", "c1"], [(c.id, c.score) for c in out]

    def boom(*a, **k):
        raise TimeoutError("timeout")

    monkeypatch.setattr(R.requests, "post", boom)
    assert R._rerank_fuse("q", chunks, 2) is None
    # 没配 key 时直接不发请求
    monkeypatch.setattr(R, "RERANK_API_KEY", "")
    assert R._rerank_fuse("q", chunks, 2) is None


def test_kb_query_sends_pool_to_rerank_and_closes(monkeypatch):
    """kb_query 开启重排时把去重后的候选池交给 rerank，取它排好的 top_k；GDT_RERANK=0 关闭。"""
    import json
    import pathlib
    import tempfile

    from gdt import rag_kb as R

    d = pathlib.Path(tempfile.mkdtemp())
    docs = d / "docs.jsonl"
    rows = [dict(id=f"广州塔#{i}", spot="广州塔", platform="p", title=f"广州塔攻略{i}",
                 url=f"https://e.example.com/{i}",
                 text=f"广州塔开放时间每日9:30-22:30，第{i}篇攻略写了交通和购票方式。")
            for i in range(4)]
    docs.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    saved = (R.DOCS_PATH, R._INDEX, R._INDEX_MTIME, R._embed_inputs)
    try:
        R.DOCS_PATH = docs
        R._INDEX, R._INDEX_MTIME = None, None
        R._embed_inputs = lambda texts: None
        monkeypatch.setenv("GDT_RERANK", "1")
        monkeypatch.setattr(R, "RERANK_API_KEY", "test-key")
        seen = {}

        def fake(q, chunks, top_k):
            seen["ids"] = [c.id for c in chunks]
            return list(reversed(chunks))[:top_k]

        monkeypatch.setattr(R, "_rerank_fuse", fake)
        out = R.kb_query("广州塔开放时间", top_k=2)
        assert len(seen["ids"]) == 4, seen      # 候选池大于 top_k 才送 rerank
        assert [c.id for c in out] == list(reversed(seen["ids"]))[:2]
        # 开关关闭时不调用 rerank，按原检索顺序截断
        monkeypatch.setenv("GDT_RERANK", "0")
        monkeypatch.setattr(R, "_rerank_fuse", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
        out_off = R.kb_query("广州塔开放时间", top_k=2)
        assert len(out_off) == 2
    finally:
        R.DOCS_PATH, R._INDEX, R._INDEX_MTIME, R._embed_inputs = saved

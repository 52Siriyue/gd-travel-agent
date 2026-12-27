# 测试：对话路由、工具调用、流式输出与超时收尾
"""对话代理路由、工具调用、流式输出与超时收尾测试。"""
from __future__ import annotations

from gdt.agent import TripAgent, tool_plan_trip, tool_prepare_order, tool_confirm_order, TripContext
from gdt.data_spots import match_spot, match_spots_in_text, recommend
from gdt.planner import GAP_MIN, plan_route, format_itinerary

def test_agent_lock_is_reentrant():
    """Web 端点会先拿锁再调 handle；handle 里再拿一次不能自锁死。"""
    import gdt.agent as A
    orig = A.get_llm
    A.get_llm = lambda: type("L", (), {"available": False, "api_key": ""})()
    try:
        ag = A.TripAgent()
        with ag.lock:
            reply = ag.handle("广州出发 规划 广州塔 沙面 2天")
    finally:
        A.get_llm = orig
    assert "行程" in reply or "天" in reply


def test_agent_rule_mode():
    from types import SimpleNamespace
    agent = TripAgent()
    agent.llm = SimpleNamespace(available=False)   # 强制确定性规则模式
    assert agent.mode.startswith(("规则", "LLM"))
    reply = agent.handle("广州出发 规划 广州塔 沙面 1天")
    assert "行程" in reply or "天" in reply
    reply2 = agent.handle("导出行程书")
    assert "导出" in reply2 or "html" in reply2.lower() or ".md" in reply2.lower()


def test_plan_options():
    from gdt.planner import plan_options
    opts = plan_options("三水区", ["漂流", "爬山"], days=1)
    assert 2 <= len(opts) <= 3
    letters = [l for l, _, _ in opts]
    assert letters == ["A", "B", "C"][:len(letters)]
    for _, _, it in opts:   # 一日游不允许排过23:00
        assert all(v.leave_min <= 23 * 60 for d in it.days for v in d.visits)
    assert any("南丹山" in v.spot.name for _, _, it in opts for d in it.days for v in d.visits)


def test_adopt_option_flow():
    from gdt.agent import TripAgent
    agent = TripAgent()
    r1 = agent._rule_turn("我想去三水区一日游，有点想玩漂流和爬山")
    assert "方案" in r1 and agent.ctx.options
    r2 = agent._rule_turn("采用方案B")
    assert agent.ctx.itinerary is not None and "已采用" in r2


def test_live_price_offline_safe():
    # 搜不到 / 搜索异常时安全回退，不崩溃、不编造
    from gdt import booking, search
    saved = search.online_search
    try:
        search.online_search = lambda q, n=8: []
        assert booking.fetch_live_price("不存在景点xyz") == (None, "")

        def _down(q, n=8):
            raise RuntimeError("net down")
        search.online_search = _down
        assert booking.fetch_live_price("不存在景点xyz") == (None, "")
    finally:
        search.online_search = saved


def test_direct_plan_for_named_spots():
    """点名景点要行程时直接出唯一结果，不走方案候选。

    模型那边会把点名几个景点当成意图型需求，去调 plan_options 吐 A/B/C，
    再回一句方案 B 很适合您。用户没要过方案，也没见过 A 和 C。
    """
    a = TripAgent()
    out = a._direct_plan("从潮州出发 规划 潮州古城 广济桥 韩文公祠 1天")
    assert out and "已为 3 个景点规划 1 天行程" in out
    assert not a.ctx.options, "不该留下方案候选"
    assert a.ctx.itinerary and len(a.ctx.itinerary.days) == 1
    # 改行程、问景点这些说法不能被直通吃掉，否则会掉进重新规划
    assert a._direct_plan("把白云山加到第二天") is None
    assert a._direct_plan("广州塔好玩吗") is None
    assert a._direct_plan("订票 广州塔 沙面 2人") is None


def test_direct_edit_routes_to_add_remove():
    """说"把 X 加到第二天"只动那一天，不该整条重排。

    模型处理这句话时会调 plan_trip 把手里所有景点重新规划一遍；规则模式更糟，
    它掉进规划分支，行程直接变成只有这一个景点。
    """
    a = TripAgent()
    tool_plan_trip(a.ctx, "广州塔 沙面 陈家祠 珠江夜游 白云山", 2)
    base = [(d.index, [v.spot.name for v in d.visits]) for d in a.ctx.itinerary.days]
    out = a._direct_edit("把越秀公园加到第二天")
    assert out and "越秀公园" in out
    days = [(d.index, [v.spot.name for v in d.visits]) for d in a.ctx.itinerary.days]
    assert days[0] == base[0], "第 1 天不该被动到"
    assert "越秀公园" in days[1][1] and len(days[1][1]) == len(base[1][1]) + 1
    out = a._direct_edit("撤掉越秀公园")
    assert "撤掉" in out
    assert [(d.index, [v.spot.name for v in d.visits]) for d in a.ctx.itinerary.days] == base
    # 还没有行程时不能假装改成功：交给模型的话它会把"现在还没有行程"
    # 润色成"好的，我已经把白云山加到了第一天"
    empty = TripAgent()._direct_edit("把白云山加到第二天")
    assert empty and "还没有" in empty and "白云山" in empty, empty
    empty_rm = TripAgent()._direct_edit("把白云山撤掉")
    assert empty_rm and "还没有" in empty_rm, empty_rm
    # 库里叫“开元寺潮州”，用户只会说“开元寺”，得靠模糊匹配认出来
    b = TripAgent()
    tool_plan_trip(b.ctx, "潮州古城 广济桥 韩文公祠", 1)
    out = b._direct_edit("把开元寺加到第一天")
    assert out and "开元寺" in out, out
    # 一句话点两个景点的交给模型逐个处理，别只挑一个
    assert b._direct_edit("把广州塔和沙面加到第一天") is None


def test_chat_edit_spot_tools():
    """对话里说"加到第二天""撤掉某景点"，走的是同一套 planner，改完要 bump 版本号。

    版本号是 Web 端判断"要不要重画右侧"的依据，失败时不能动它，
    否则前端会白重绘一次、还可能把用户正在看的行程刷掉。
    """
    from gdt.agent import tool_add_spot, tool_remove_spot

    ctx = TripContext()
    tool_plan_trip(ctx, "广州塔 沙面岛 陈家祠 珠江夜游", 2)
    rev0 = ctx.rev
    assert rev0 == 1, "规划也算一次改动"

    msg = tool_add_spot(ctx, "越秀公园", 1)
    assert "越秀公园" in msg and ctx.rev == rev0 + 1
    assert "越秀公园" in [v.spot.name for v in ctx.itinerary.days[0].visits]

    # 没说第几天也要能自己找到它在哪天
    msg2 = tool_remove_spot(ctx, "越秀公园")
    assert "越秀公园" in msg2 and ctx.rev == rev0 + 2
    assert "越秀公园" not in [v.spot.name for d in ctx.itinerary.days for v in d.visits]

    before = ctx.rev
    assert "没找到" in tool_add_spot(ctx, "火星基地", 1)
    assert "已经在行程里" in tool_add_spot(ctx, "广州塔", 1)
    assert "不在当前行程里" in tool_remove_spot(ctx, "白云山")
    assert ctx.rev == before, "失败不该触发前端重绘"


def test_chat_edit_requires_itinerary():
    """还没规划就让它加景点，应该提示先规划，而不是抛异常。"""
    from gdt.agent import tool_add_spot, tool_remove_spot

    ctx = TripContext()
    assert "还没有行程" in tool_add_spot(ctx, "广州塔", 1)
    assert "还没有行程" in tool_remove_spot(ctx, "广州塔")
    assert ctx.rev == 0


def test_empty_spot_text_asks_for_names():
    """一个字没给时要问去哪些景点，别回"未识别：。"这种空列表话术。"""
    msg = tool_plan_trip(TripContext(), "")
    assert "景点" in msg and "未识别" not in msg, msg


def test_history_is_trimmed_and_keeps_pairs():
    """长会话不能把历史一路带进模型；裁剪后 system 在头、且从 user 开始。"""
    import gdt.agent as A

    orig = A.get_llm
    A.get_llm = lambda: type("L", (), {"available": False, "api_key": ""})()
    try:
        ag = A.TripAgent()
    finally:
        A.get_llm = orig
    for i in range(40):
        role = "user" if i % 2 == 0 else "assistant"
        ag.history.append({"role": role, "content": f"m{i}"})
    ag._trim_history()
    assert ag.history[0]["role"] == "system"
    assert len(ag.history) <= ag._MAX_TURNS + 1, len(ag.history)
    assert ag.history[1]["role"] == "user", "不能从半轮的 assistant 开始"


def test_rule_mode_stream_also_takes_the_direct_path():
    """没配 key 的机器上，"加到第二天"也要走直接改，别退回整条重排。"""
    import gdt.agent as A

    orig = A.get_llm
    A.get_llm = lambda: type("L", (), {"available": False, "api_key": ""})()
    try:
        ag = A.TripAgent()
        tool_plan_trip(ag.ctx, "广州塔、沙面、陈家祠", 2)
        before = [[v.spot.name for v in d.visits] for d in ag.ctx.itinerary.days]
        events = list(ag.handle_stream("把白云山加到第二天"))
    finally:
        A.get_llm = orig
    text = "".join(p for k, p in events if k == "text")
    assert "白云山" in text, text
    assert any(k == "plan" for k, _ in events), "行程变了要推 plan 事件给前端"
    after = [[v.spot.name for v in d.visits] for d in ag.ctx.itinerary.days]
    assert after[0] == before[0], f"第 1 天不该被顺带重排：{before} → {after}"
    assert "白云山" in after[1]


def test_hotel_suggestion_cached_per_city():
    """同城住宿建议半小时内复用：搜索 + LLM 一次七秒，问到第二次不该再花七秒。

    搜不到结果时不缓存——那多半是搜索通道临时风控，过一会儿就通了。
    """
    import pathlib
    import tempfile

    import gdt.hotels as H
    from gdt.search import SearchResult
    calls = []

    def fake_search(q, n=8):
        calls.append(q)
        return [SearchResult("潮州某酒店", "https://example.com/h", "性价比高，近古城")]

    class NoLLM:
        available = False

    orig = (H.online_search, H.get_llm, dict(H._HOTEL_CACHE),
            H._DISK_PATH, H._DISK)
    try:
        H.online_search, H.get_llm = fake_search, lambda: NoLLM()
        H._HOTEL_CACHE.clear()
        # 真跑过导出的话 kb/hotel_cache.json 里已有真数据，别拿它冒充"第一次"
        H._DISK_PATH = pathlib.Path(tempfile.mkdtemp()) / "hotel_cache.json"
        H._DISK = None
        first = H.suggest_hotels("潮州")
        second = H.suggest_hotels("潮州")
        assert "潮州" in first and first == second
        assert len(calls) == 1, f"第二次应命中缓存，实际搜了 {len(calls)} 次"
        assert H.suggest_hotels("  ") == "想住哪个城市？例如：广州 住宿推荐"
        # 搜不到（空结果）不进缓存
        H.online_search = lambda q, n=8: []
        miss = H.suggest_hotels("汕头")
        assert "未搜到" in miss
        assert not any(k.startswith("汕头|") for k in H._HOTEL_CACHE)
    finally:
        H.online_search, H.get_llm = orig[0], orig[1]
        H._DISK_PATH, H._DISK = orig[3], orig[4]
        H._HOTEL_CACHE.clear()
        H._HOTEL_CACHE.update(orig[2])


def test_hotel_two_cities_are_fetched_in_parallel():
    """两城过夜的行程要查两次住宿，串行就是 14 秒；必须并发。"""
    import time
    import gdt.agent as A
    from gdt.hotels import overnight_cities

    def slow(city, n=4):
        time.sleep(0.4)
        return f"🏨 {city} 住宿建议"

    orig = A.suggest_hotels
    try:
        A.suggest_hotels = slow
        it = plan_route([match_spot("广州塔")[0], match_spot("潮州古城")[0],
                         match_spot("汕头小公园")[0]], days=3)
        assert overnight_cities(it) == ["潮州", "汕头"], overnight_cities(it)
        ctx = TripContext()
        ctx.itinerary = it
        t0 = time.perf_counter()
        out = A.tool_hotels(ctx)
        cost = time.perf_counter() - t0
        assert "潮州" in out and "汕头" in out
        assert cost < 0.7, f"两城应并发，实际 {cost:.2f}s"
    finally:
        A.suggest_hotels = orig


def test_direct_plan_reads_chinese_days():
    """“两天”要排成两天。

    改造前只认阿拉伯数字，“广州塔 沙面 两天”排出来是“规划 1 天行程”，
    用户说两天系统给一天。
    """
    from gdt.agent import TripAgent, _days_from_text
    for text, want in [("两天", 2), ("三天两夜", 3), ("一天", 1), ("十二天", 12),
                       ("二十天", 20), ("2天", 2), ("两日游", 2)]:
        assert _days_from_text(text) == want, (text, _days_from_text(text))
    assert _days_from_text("广州塔门票多少钱") is None
    out = TripAgent().handle("广州出发 广州塔 沙面 两天")
    assert "规划 2 天行程" in out, out[:80]


def test_lookup_route_bypasses_llm():
    """只问一件事（住宿/天气/车次）时直连工具。

    走模型的话：工具 13 秒 + 模型把同样的住宿建议再复述一遍 20 秒，实测
    “潮州住哪”35 秒；直连只要工具那一次。一句话问两件事时必须交回模型编排。
    """
    import gdt.agent as A
    calls = {"llm": 0}
    orig = (A.tool_hotels, A.TripAgent._llm_turn)

    def fake_hotels(ctx, city=""):
        return f"🏨 {city or '本行程'} 住宿建议"

    def fake_llm(self, text):
        calls["llm"] += 1
        return "LLM 回复"

    try:
        A.tool_hotels = fake_hotels
        A.TripAgent._llm_turn = fake_llm
        ag = A.TripAgent()
        out = ag.handle("潮州住哪")
        assert out == "🏨 潮州 住宿建议", out
        assert calls["llm"] == 0, "住宿单问不该走模型"
        # 问两件事 → 交给模型
        ag.handle("潮州住哪 顺便看看天气")
        assert calls["llm"] >= 1
        # 带规划意图时不算单纯查询
        ag.handle("住宿加上两天行程")
        assert calls["llm"] >= 2
    finally:
        A.tool_hotels, A.TripAgent._llm_turn = orig[0], orig[1]


def test_llm_client_retries_and_surfaces_errors():
    """429 退避重试一次；4xx 不重试；空 choices 报 ValueError；流里 error 要抛。

    以前一次 429 就直接抛给调用方，摘要整段降级成抽取式；内容被风控拦掉返回
    空 choices 时是 IndexError；“流式里塞 error 分片”则被当成没看见，用户端
    一片空白。
    """
    import gdt.summarizer as S

    class Resp:
        def __init__(self, code, payload):
            self.status_code = code
            self._payload = payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise S.requests.HTTPError(f"HTTP {self.status_code}")

        def json(self):
            return self._payload

    class StreamResp:
        status_code = 200

        def raise_for_status(self):
            pass

        def iter_lines(self, decode_unicode=False):
            yield 'data: {"error": {"message": "rate limited"}}'

    llm = S.LLMClient()
    llm.api_key, llm.base_url, llm.model = "k", "http://x", "m"
    orig = (S.requests.post, S.time.sleep)
    calls = []
    S.time.sleep = lambda s: None          # 别真的等 0.6 秒
    try:
        def ok_after_429(url, **kw):
            calls.append(url)
            return Resp(429, {}) if len(calls) == 1 else Resp(200, {"choices": [{"message": {"content": "ok"}}]})
        S.requests.post = ok_after_429
        assert llm.chat([{"role": "user", "content": "hi"}])["content"] == "ok"
        assert len(calls) == 2, f"429 应该重试一次，实际 {len(calls)} 次"

        calls.clear()
        S.requests.post = lambda url, **kw: (calls.append(url), Resp(400, {}))[1]
        try:
            llm.chat([{"role": "user", "content": "hi"}])
        except S.requests.HTTPError:
            pass
        else:
            raise AssertionError("400 是请求本身的问题，不该重试")
        assert len(calls) == 1

        S.requests.post = lambda url, **kw: Resp(200, {"choices": []})
        try:
            llm.chat([{"role": "user", "content": "hi"}])
        except ValueError:
            pass
        else:
            raise AssertionError("空 choices 应报 ValueError，不是 IndexError")

        S.requests.post = lambda url, **kw: StreamResp()
        try:
            list(llm.chat_stream([{"role": "user", "content": "hi"}]))
        except RuntimeError:
            pass
        else:
            raise AssertionError("流式 error 分片必须抛出去，否则前端一片空白")
    finally:
        S.requests.post, S.time.sleep = orig[0], orig[1]


def test_train_legs_query_in_parallel():
    """跨四座城市的三段车次互不依赖，应该并发查；串行会白等三倍。"""
    import time

    import gdt.agent as A
    from gdt import report

    orig = (A.cached_weather, A.query_trains, A.spot_images, A.suggest_hotels,
            report.export_report, A.booking.compare_data)
    calls: list[tuple[str, str]] = []

    def fake_trains(a, b, d=None):
        calls.append((a, b))
        time.sleep(0.4)
        return f"🚄 {a} → {b}"

    try:
        A.cached_weather = lambda c, d=None: ""
        A.query_trains = fake_trains
        A.spot_images = lambda s, n=1: []
        A.suggest_hotels = lambda *a, **k: ""
        A.booking.compare_data = lambda name, ask="": {"spot": name, "price": None, "source": "",
                                                       "checked_at": "12-16 18:00", "links": {}}
        report.export_report = lambda b, with_pdf=True: ("a.md", "a.html", None)
        it = plan_route([match_spot("广州塔")[0], match_spot("珠海渔女")[0],
                         match_spot("丹霞山")[0], match_spot("潮州古城")[0]], days=4,
                        start_date="2026-12-12")
        ctx = TripContext()
        ctx.itinerary = it
        t0 = time.perf_counter()
        A.tool_export_report(ctx)
        cost = time.perf_counter() - t0
    finally:
        (A.cached_weather, A.query_trains, A.spot_images, A.suggest_hotels,
         report.export_report, A.booking.compare_data) = orig
    assert len(calls) == 3, f"四座城市应查三段城际，实际 {calls}"
    assert cost < 1.0, f"三段应并发（各 0.4s），实际 {cost:.2f}s"


def test_bing_search_pages_only_when_more_are_needed():
    """Bing 一页只回五六条，要得多就翻第二页；只要五六条时别多发一次请求。"""
    import gdt.search as S

    calls: list = []

    def fake_get(url, params=None, headers=None, timeout=None):
        calls.append(params.get("first"))
        n = "1" if params.get("first") in (1,) else "2"

        class R:
            status_code = 200
            text = (f'<li class="b_algo"><h2><a href="https://x.com/{n}a">甲{n}</a></h2><p>摘要</p></li>'
                    f'<li class="b_algo"><h2><a href="https://x.com/same">重复</a></h2><p>摘要</p></li>')

            def raise_for_status(self):
                pass

        return R()

    orig = S.requests.get
    S.requests.get = fake_get
    try:
        S.BingSearch().search("潮州 攻略", 8)      # 两页加起来才 3 条，必须翻页
        two = list(calls)
        calls.clear()
        S.BingSearch().search("潮州 攻略", 6)      # 只要 6 条：单页就够，不该翻页
        one = list(calls)
    finally:
        S.requests.get = orig
    assert two == [1, 11], two
    assert one == [1], one


def test_hotel_disk_cache_keyed_by_city_dates_and_prefs():
    """同一城市 + 同一日期偏好，重启后再导出不该重算一遍 LLM；换了日期要重算。"""
    import pathlib
    import tempfile

    from gdt import hotels

    tmp = pathlib.Path(tempfile.mkdtemp()) / "hotel_cache.json"
    calls: list[tuple[str, str]] = []

    def fake_build(city, n, scope=""):
        calls.append((city, scope))
        return (f"🏨 {city} 建议（{scope}）", True)

    orig = (hotels._DISK_PATH, hotels._DISK, hotels._HOTEL_CACHE, hotels._build_hotels)
    try:
        hotels._DISK_PATH, hotels._DISK = tmp, None
        hotels._HOTEL_CACHE = {}
        hotels._build_hotels = fake_build
        a = hotels.suggest_hotels("潮州", scope="2026-12-13~2026-12-15")
        hotels._HOTEL_CACHE.clear()          # 模拟重启：内存没了，只剩磁盘
        hotels._DISK = None
        b = hotels.suggest_hotels("潮州", scope="2026-12-13~2026-12-15")
        c = hotels.suggest_hotels("潮州", scope="2025-01-01~2025-01-03")
    finally:
        (hotels._DISK_PATH, hotels._DISK, hotels._HOTEL_CACHE,
         hotels._build_hotels) = orig
    assert a == b, "同参数的第二次应直接命中磁盘缓存"
    assert c != a, "换了日期就该重算，不能拿旧建议糊弄"
    assert len(calls) == 2, calls
    assert tmp.exists(), "缓存该落到磁盘上"


def test_origin_asked_before_planning_when_missing():
    """没说从哪出发：规划前先问一句并给快捷选项，绝不静默假定起点；回答后按起点重排。"""
    from types import SimpleNamespace
    ag = TripAgent(); ag.llm = SimpleNamespace(available=False)
    out = ag.handle("规划 潮州古城 广济桥 2天")
    assert "从哪个城市出发" in out and "【点选】" in out, out
    assert "广州出发" in out and "就在潮州当地" in out, out
    assert ag.ctx.itinerary is None, "问起点时不该先把行程排了"
    assert ag.ctx.pending_plan and ag.ctx.pending_plan["days"] == 2
    # 回答“广州出发” → 直接排，总览写起点，首日跨城段从广州出发
    out2 = ag.handle("广州出发")
    it = ag.ctx.itinerary
    assert it and it.origin_city == "广州" and it.days[0].depart_from == "广州", it
    assert "起点：广州" in out2 and "已为 2 个景点规划 2 天行程（从 广州 出发）" in out2, out2[:120]
    assert ag.ctx.origin_city == "广州" and ag.ctx.pending_plan is None
    # 同一会话后续规划沿用起点，不再重复问
    out3 = ag.handle("规划 潮州古城 广济桥 韩文公祠 1天")
    assert "从 广州 出发" in out3 and ag.ctx.pending_plan is None, out3[:80]


def test_origin_local_allowed_and_labelled_everywhere():
    """用户说“就在当地”：允许留空，起点按首站城市算并明确标注（对话+MD+HTML+文本版行程书）。"""
    from types import SimpleNamespace
    from gdt import report
    import gdt.agent as A
    ag = A.TripAgent(); ag.llm = SimpleNamespace(available=False)
    out = ag.handle("规划 潮州古城 广济桥 韩文公祠 1天")
    assert "从哪个城市出发" in out
    out2 = ag.handle("就在当地")
    it = ag.ctx.itinerary
    assert it and it.origin_city == "潮州" and it.origin_local is True, it and (it.origin_city, it.origin_local)
    assert "起点按首站 潮州 当地算" in out2
    assert "起点：潮州（按首站当地算）" in out2
    b = report.ReportBundle(itinerary=it)
    md = report.build_markdown(b); html_out = report.build_html(b)
    assert "起点：潮州（按首站当地算）" in md and "起点：潮州（按首站当地算）" in html_out
    txt = A._chat_report_text(it, b, ("a.md", "a.html"))
    assert "- 起点：潮州（按首站当地算）" in txt, txt[:200]


def test_pending_origin_reasks_and_clears_on_topic_change():
    """等起点时：认不出就再问一次；换成别的话题就丢掉待确认，不卡死。"""
    from types import SimpleNamespace
    import gdt.agent as A
    ag = TripAgent(); ag.llm = SimpleNamespace(available=False)
    ag.handle("规划 潮州古城 广济桥 2天")
    r = ag.handle("唔")
    assert "没认出这个出发地" in r and ag.ctx.pending_plan, r
    saved = A.tool_live_price
    try:
        A.tool_live_price = lambda ctx, spot, ask="": f"LIVE:{spot}"
        r2 = ag.handle("广州塔门票多少钱")
        assert "LIVE:" in r2 and ag.ctx.pending_plan is None, r2
    finally:
        A.tool_live_price = saved


def test_llm_dispatch_plan_trip_asks_origin_when_missing():
    """LLM 工具调用路径同样拦：没给 origin 且会话里也没确认过，先问再排。"""
    import gdt.agent as A
    ctx = A.TripContext()
    out = A._dispatch(ctx, "plan_trip", {"spots": "潮州古城 广济桥", "days": 2})
    assert "从哪个城市出发" in out and ctx.itinerary is None and ctx.pending_plan, out
    out2 = A._dispatch(ctx, "plan_trip", {"spots": "潮州古城 广济桥", "days": 2, "origin": "广州"})
    assert "已为" in out2 and ctx.itinerary and ctx.itinerary.origin_city == "广州", out2[:80]
    assert ctx.pending_plan is None


def test_web_plan_requires_origin_confirmation():
    """/api/plan 缺起点时不排，返回待确认提示；带 origin 或 origin_local 才排。"""
    import threading
    from types import SimpleNamespace
    import webapp
    ag = TripAgent(); ag.llm = SimpleNamespace(available=False)

    class _Ag:
        lock = threading.RLock(); ctx = ag.ctx; llm = ag.llm

    orig = webapp._session_agent
    webapp._session_agent = lambda req: _Ag()
    try:
        r = webapp.api_plan(webapp.PlanReq(spots=["潮州古城", "广济桥"], days=2), None)
        assert r["ok"] is False and "从哪个城市出发" in r["message"] and ag.ctx.itinerary is None, r
        r2 = webapp.api_plan(webapp.PlanReq(spots=["潮州古城", "广济桥"], days=2, origin="广州"), None)
        assert r2["ok"] is True and r2["origin"] == "广州" and "起点：广州" in r2["message"], r2.get("origin")
        r3 = webapp.api_plan(webapp.PlanReq(spots=["潮州古城", "广济桥"], days=2, origin_local=True), None)
        assert r3["ok"] is True and r3["origin_local"] is True and "起点：潮州（按首站当地算）" in r3["message"]
    finally:
        webapp._session_agent = orig


def test_stream_status_heartbeat_tool_events_and_reasoning():
    """模型调用立刻发状态、等待中按心跳推已用时、工具前后都有状态，reasoning 转发为 thinking。"""
    import time
    import gdt.agent as A

    class _LLM:
        available = True

        def __init__(self):
            self.calls = 0

        def chat_stream(self, messages, **kw):
            self.calls += 1
            if self.calls == 1:
                time.sleep(0.3)
                yield ("reasoning", "先想一下")
                yield ("tool_calls", [{"id": "c1", "name": "search_food",
                                       "args": '{"city":"潮州"}'}])
                yield ("final", "")
            else:
                yield ("text", "整理好了")
                yield ("final", "整理好了")

    ag = A.TripAgent()
    llm = _LLM()
    ag.llm = llm
    ag._HEARTBEAT_SEC = 0.05
    saved = A._dispatch
    calls = []
    A._dispatch = lambda ctx, name, args: (calls.append(name) or "🍜 faked")
    try:
        evs = list(ag._handle_stream("帮我随便看看这个行程"))
    finally:
        A._dispatch = saved
    assert evs and evs[0][0] == "status" and "思考中 已用时 0s" in evs[0][1], evs[:3]
    heartbeats = [p for k, p in evs if k == "status" and "思考中 已用时" in p]
    assert len(heartbeats) >= 2, heartbeats
    statuses = [p for k, p in evs if k == "status"]
    assert any("🔧 调用 search_food" in s for s in statuses), statuses
    assert any("✅ search_food 完成" in s for s in statuses), statuses
    assert ("thinking", "先想一下") in evs, evs
    assert any(k == "text" and "整理好了" in p for k, p in evs)
    assert calls == ["search_food"] and llm.calls == 2


def test_model_self_edit_blocked_after_plan_in_same_turn():
    """模型排完行程后不许再 remove_spot/add_spot 自纠错；直接停下并如实说明。"""
    import gdt.agent as A

    class _LLM:
        available = True

        def __init__(self):
            self.calls = 0

        def chat_stream(self, messages, **kw):
            self.calls += 1
            if self.calls == 1:
                yield ("tool_calls", [{"id": "c1", "name": "plan_trip",
                                       "args": '{"spots":"广州塔 沙面","days":1,"origin":"广州"}'}])
                yield ("final", "")
            else:
                yield ("tool_calls", [{"id": "c2", "name": "remove_spot",
                                       "args": '{"spot":"广州塔"}'}])
                yield ("final", "")

        def chat(self, messages, **kw):
            self.calls += 1
            if self.calls == 1:
                return {"role": "assistant", "content": "",
                        "tool_calls": [{"id": "c1", "type": "function",
                                        "function": {"name": "plan_trip",
                                                     "arguments": '{"spots":"广州塔 沙面","days":1,"origin":"广州"}'}}]}
            return {"role": "assistant", "content": "",
                    "tool_calls": [{"id": "c2", "type": "function",
                                    "function": {"name": "remove_spot", "arguments": '{"spot":"广州塔"}'}}]}

    ag = A.TripAgent()
    llm = _LLM()
    ag.llm = llm
    evs = list(ag._handle_stream("帮我看看这个行程还有啥要补充的"))
    txt = "".join(p for k, p in evs if k == "text")
    names = [v.spot.name for d in ag.ctx.itinerary.days for v in d.visits]
    assert "广州塔" in names, names
    assert "不再自动增删" in txt, txt[:200]
    assert llm.calls == 2, llm.calls

    ag2 = A.TripAgent()
    llm2 = _LLM()
    ag2.llm = llm2
    out = ag2._llm_turn("帮我看看这个行程还有啥要补充的")
    names2 = [v.spot.name for d in ag2.ctx.itinerary.days for v in d.visits]
    assert "广州塔" in names2 and "不再自动增删" in out, (names2, out[:100])
    assert llm2.calls == 2, llm2.calls


def test_tool_round_cap_is_three_and_reports_truthfully():
    """工具轮次上限 3 轮；到上限如实告诉用户，不再无限循环。"""
    import gdt.agent as A

    class _LLM:
        available = True

        def __init__(self):
            self.chat_calls = 0

        def chat(self, messages, **kw):
            self.chat_calls += 1
            return {"role": "assistant", "content": "",
                    "tool_calls": [{"id": f"c{self.chat_calls}", "type": "function",
                                    "function": {"name": "search_food", "arguments": '{"city":"潮州"}'}}]}

        def chat_stream(self, messages, **kw):
            self.chat_calls += 1
            yield ("tool_calls", [{"id": f"s{self.chat_calls}", "name": "search_food",
                                   "args": '{"city":"潮州"}'}])
            yield ("final", "")

    ag = A.TripAgent()
    llm = _LLM()
    ag.llm = llm
    saved = A._dispatch
    seen = []
    A._dispatch = lambda ctx, name, args: (seen.append(name) or "ok")
    try:
        out = ag._llm_turn("帮我看看潮州吃什么")
        assert "3 轮上限" in out and llm.chat_calls == 3 and len(seen) == 3, (out, llm.chat_calls, seen)
        ag2 = A.TripAgent()
        llm2 = _LLM()
        ag2.llm = llm2
        ag2._HEARTBEAT_SEC = 100
        evs = list(ag2._handle_stream("帮我看看潮州吃什么"))
        txt = "".join(p for k, p in evs if k == "text")
        assert "3 轮上限" in txt and llm2.chat_calls == 3, (txt[:100], llm2.chat_calls)
    finally:
        A._dispatch = saved


def test_llm_stream_forwards_reasoning_content():
    """summarizer 流式解析要把 reasoning_content 单独转发，不混进正文。"""
    import gdt.summarizer as S

    class Resp:
        status_code = 200

        def raise_for_status(self):
            pass

        def iter_lines(self, decode_unicode=False):
            yield 'data: {"choices":[{"delta":{"reasoning_content":"先想"}}]}'
            yield 'data: {"choices":[{"delta":{"content":"答案"}}]}'
            yield 'data: {"choices":[{"delta":{}}]}'
            yield 'data: [DONE]'

    llm = S.LLMClient()
    llm.api_key, llm.base_url, llm.model = "k", "http://x", "m"
    orig = S.requests.post
    S.requests.post = lambda *a, **k: Resp()
    try:
        evs = list(llm.chat_stream([{"role": "user", "content": "hi"}]))
    finally:
        S.requests.post = orig
    assert ("reasoning", "先想") in evs and ("text", "答案") in evs, evs
    assert ("final", "答案") in evs


def test_pending_origin_accepts_campus_and_plans_without_reasking():
    """pending_plan 状态下回“华南农业大学出发”：直接按广州排，不再反问。"""
    from types import SimpleNamespace
    import gdt.agent as A

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    out = ag.handle("情侣广州两天")
    assert "从哪个城市出发" in out and ag.ctx.pending_plan, out[:120]
    orig = A.geocode_city
    A.geocode_city = lambda *a, **k: (_ for _ in ()).throw(AssertionError("离线地标不该联网"))
    try:
        out2 = ag.handle("华南农业大学出发")
    finally:
        A.geocode_city = orig
    assert "从哪个城市出发" not in out2 and "没认出这个出发地" not in out2, out2[:160]
    assert "起点：广州" in out2 and ag.ctx.origin_city == "广州", out2[:160]
    it = ag.ctx.itinerary
    assert it and it.origin_city == "广州", (out2[:100], it)
    assert ag.ctx.pending_plan is None
    assert all(v.spot.city == "广州" for d in it.days for v in d.visits), out2[:160]


def test_pending_origin_outside_province_keeps_pending():
    """pending_plan 状态下回外省城市：提示只能按省内算，不排也不清空 pending_plan。"""
    from types import SimpleNamespace
    import gdt.agent as A

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    out = ag.handle("情侣广州两天")
    assert "从哪个城市出发" in out and ag.ctx.pending_plan, out[:120]
    orig = A.geocode_city
    A.geocode_city = lambda *a, **k: (_ for _ in ()).throw(AssertionError("外省城市不该联网"))
    try:
        r = ag.handle("北京出发")
    finally:
        A.geocode_city = orig
    assert "起点暂时只能按广东省内城市算" in r, r
    assert "没认出这个出发地" not in r, r
    assert ag.ctx.pending_plan and ag.ctx.itinerary is None, r
    # 重新回答省内城市后仍能正常排
    out2 = ag.handle("广州出发")
    assert "从哪个城市出发" not in out2 and ag.ctx.itinerary and ag.ctx.pending_plan is None, out2[:120]


def test_tool_timeout_isolation_heartbeat_and_lock_release():
    """慢工具到点返回降级文本、期间有心跳，超时后锁释放且能继续普通对话。"""
    import time
    import gdt.agent as A

    class _LLM:
        available = True

        def __init__(self):
            self.calls = 0
            self.tool_msgs = []

        def chat_stream(self, messages, **kw):
            self.calls += 1
            if self.calls == 1:
                yield ("tool_calls", [{"id": "c1", "name": "kb_ask",
                                       "args": '{"question":"江边夜景几点去"}', "final": ""}])
                yield ("final", "")
            else:
                self.tool_msgs = [m.get("content", "") for m in messages
                                  if m.get("role") == "tool"]
                yield ("text", "已按超时降级结果回答")
                yield ("final", "已按超时降级结果回答")

        def chat(self, messages, **kw):
            return {"role": "assistant", "content": "普通消息正常响应"}

    ag = A.TripAgent()
    llm = _LLM()
    ag.llm = llm
    ag._HEARTBEAT_SEC = 0.05
    ag._TOOL_TIMEOUTS = {"kb_ask": 0.5}
    orig = A._dispatch

    def slow(ctx, name, args):
        if name == "kb_ask":
            time.sleep(3)
        return "迟到的结果"

    A._dispatch = slow
    try:
        t0 = time.monotonic()
        evs = list(ag.handle_stream("江边夜景那个要门票吗，学生有没有优惠，几点去比较合适"))
        cost = time.monotonic() - t0
        assert cost < 1.8, cost
        statuses = [p for k, p in evs if k == "status"]
        assert any("调用 kb_ask 已用时" in s for s in statuses), statuses
        assert any("⏱ kb_ask 超时" in s for s in statuses), statuses
        assert any("⏱ kb_ask 执行超时" in m for m in llm.tool_msgs), llm.tool_msgs
        txt = "".join(p for k, p in evs if k == "text")
        assert "已按超时降级结果回答" in txt, txt
        assert llm.calls == 2, llm.calls
        # 慢工具超时后锁已释放：普通 handle 立即能响应
        out = ag.handle("随便聊一句")
        assert "普通消息正常响应" in out, out
    finally:
        A._dispatch = orig


def test_turn_total_timeout_ends_stream_and_releases_lock():
    """整轮总时长上限生效：主模型流一直不回也会结束 SSE 并释放锁。"""
    import time
    import gdt.agent as A

    class _LLM:
        available = True

        def chat_stream(self, messages, **kw):
            time.sleep(2)
            yield ("text", "迟到的模型回复")
            yield ("final", "迟到的模型回复")

        def chat(self, messages, **kw):
            return {"role": "assistant", "content": "后续消息正常"}

    ag = A.TripAgent()
    ag.llm = _LLM()
    ag._HEARTBEAT_SEC = 0.05
    ag._MAX_TURN_SECONDS = 0.25
    t0 = time.monotonic()
    evs = list(ag.handle_stream("帮我随便聊聊"))
    cost = time.monotonic() - t0
    txt = "".join(p for k, p in evs if k == "text")
    assert cost < 1.5 and "秒上限" in txt, (cost, txt)
    assert ag.lock.acquire(blocking=False), "超时结束后锁未释放"
    ag.lock.release()
    assert "后续消息正常" in ag.handle("再说一句")


def test_turn_limit_finishes_once_with_partial_text_and_no_retry():
    """工具执行耗到整轮上限时只发一条上限状态，保留部分正文并完整收尾。"""
    import time
    import gdt.agent as A

    class _LLM:
        available = True

        def __init__(self):
            self.calls = 0
            self.tool_msgs = []

        def chat_stream(self, messages, **kw):
            self.calls += 1
            if self.calls == 1:
                yield ("text", "批次① 广州核心：")
                yield ("tool_calls", [{"id": "c1", "name": "recommend_spots",
                                       "args": '{"city":"广州"}', "final": ""}])
                yield ("final", "批次① 广州核心：")
            else:
                yield ("text", "不该有")
                yield ("final", "不该有")

        def chat(self, messages, **kw):
            return {"role": "assistant", "content": "后续消息正常"}

    ag = A.TripAgent()
    llm = _LLM()
    ag.llm = llm
    ag._HEARTBEAT_SEC = 0.05
    ag._MAX_TURN_SECONDS = 0.45
    ag._MIN_TOOL_REMAIN_SECONDS = 0.05   # 让首个工具来得及启动，再在等待中撞上整轮上限
    ag._TOOL_TIMEOUTS = {"recommend_spots": 5.0}
    dispatched = []
    orig = A._dispatch

    def slow(ctx, name, args):
        dispatched.append(name)
        time.sleep(2)
        return "迟到结果"

    A._dispatch = slow
    try:
        t0 = time.monotonic()
        evs = list(ag.handle_stream("用知识库把广东 150 个景点逐个讲透"))
        cost = time.monotonic() - t0
        assert cost < 1.6, f"到点应尽快收尾，实际 {cost:.2f}s"
        statuses = [p for k, p in evs if k == "status"]
        assert sum("已达到本轮时长上限" in s for s in statuses) == 1, statuses
        assert not any("本轮已用尽总时长" in s or "处理达到" in s for s in statuses), statuses
        txt = "".join(p for k, p in evs if k == "text")
        assert "批次① 广州核心：" in txt and txt.count("批次① 广州核心：") == 1, txt
        assert "秒上限" in txt and "按城市/分批继续问" in txt, txt
        assert "不该有" not in txt and llm.calls == 1, (llm.calls, txt)
        assert dispatched == ["recommend_spots"], dispatched
        # 历史里当前工具调用补了占位 tool 消息，下一次请求不会缺 tool 响应
        assert any(m.get("role") == "tool" and "未执行" in m.get("content", "")
                   for m in ag.history), ag.history[-3:]
        assert ag.lock.acquire(blocking=False), "超时结束后锁未释放"
        ag.lock.release()
        assert "后续消息正常" in ag.handle("随便聊一句")
    finally:
        A._dispatch = orig


def test_turn_limit_skips_remaining_multi_tool_calls_without_duplicate_status():
    """预算不足 3s 时不再排队 6 个工具，也不重复刷“已用尽”状态。"""
    import time
    import gdt.agent as A

    class _LLM:
        available = True

        def __init__(self):
            self.calls = 0

        def chat_stream(self, messages, **kw):
            self.calls += 1
            time.sleep(0.15)
            calls = [{"id": f"c{i}", "name": "recommend_spots",
                      "args": '{"city":"广州"}', "final": ""} for i in range(6)]
            yield ("tool_calls", calls)
            yield ("final", "")

        def chat(self, messages, **kw):
            return {"role": "assistant", "content": "后续消息正常"}

    ag = A.TripAgent()
    llm = _LLM()
    ag.llm = llm
    ag._HEARTBEAT_SEC = 0.05
    ag._MAX_TURN_SECONDS = 0.3
    dispatched = []
    orig = A._dispatch
    A._dispatch = lambda ctx, name, args: dispatched.append(name) or "ok"
    try:
        t0 = time.monotonic()
        evs = list(ag.handle_stream("用知识库把广东 150 个景点逐个讲透"))
        cost = time.monotonic() - t0
        assert cost < 1.2, cost
        statuses = [p for k, p in evs if k == "status"]
        assert sum("已达到本轮时长上限" in s for s in statuses) == 1, statuses
        assert not any("本轮已用尽总时长" in s or "处理达到" in s for s in statuses), statuses
        assert dispatched == [], f"预算不足时不应再派发工具：{dispatched}"
        assert llm.calls == 1
        txt = "".join(p for k, p in evs if k == "text")
        assert "秒上限" in txt and "按城市/分批继续问" in txt, txt
        assert not any(m.get("tool_calls") for m in ag.history), "未执行的工具调用不应写入历史"
    finally:
        A._dispatch = orig


def test_fix_urls_in_answer_repairs_typo_keeps_trusted_and_unknown():
    """模型复述改错一个字的同域名链接修回工具原文；正确/未知链接不动。"""
    import gdt.agent as A

    meituan = "https://www.meituan.com/shop/123?query=%E7%8F%A0%E6%B1%9F%E5%A4%9C%E6%B8%B8&from=search"
    douyin = "https://www.douyin.com/search/%E7%8F%A0%E6%B1%9F%E5%A4%9C%E6%B8%B8"
    tool_text = (f"美团：{meituan}\n抖音：{douyin}\n"
                 "携程：https://you.ctrip.com/sight/guangzhou226/123.html\n"
                 "活动：https://huodong.com/venue/detail/eyMXy")
    meituan_bad = meituan.replace("%E7%8F%A0", "%E7%8F%AD")
    douyin_bad = douyin.replace("%E7%8F%A0", "%E7%8F%AD")
    unknown = "https://example.com/some/other/page"
    answer = (f"美团买票：{meituan_bad}\n"
              f"正确链接：{meituan}\n"
              f"抖音：{douyin_bad}\n"
              f"自己补的来源：{unknown}\n"
              "Markdown：[活动网](https://huodong.com/venue/detail/eyMXy)\n"
              "纯文本没有链接。")
    fixed = A.fix_urls_in_answer(answer, [tool_text])
    assert meituan in fixed and meituan_bad not in fixed, fixed
    assert douyin in fixed and douyin_bad not in fixed, fixed
    assert fixed.count(meituan) == 2, fixed   # 错链接修回后 + 原本正确那条
    assert unknown in fixed, fixed
    assert "[活动网](https://huodong.com/venue/detail/eyMXy)" in fixed, fixed
    assert A.fix_urls_in_answer("纯文本无链接", [tool_text]) == "纯文本无链接"
    assert A.fix_urls_in_answer("无可靠工具原文 https://www.meituan.com/shop/1", []) == \
        "无可靠工具原文 https://www.meituan.com/shop/1"


def test_fix_urls_applied_in_stream_and_llm_turn():
    """最终回答出口（流式与非流式）都会把模型改错的链接修正后再返回。"""
    import gdt.agent as A

    good = "https://www.meituan.com/shop/1?q=%E7%8F%A0%E6%B1%9F%E5%A4%9C%E6%B8%B8"
    bad = good.replace("%E7%8F%A0", "%E7%8F%AD")
    tool_res = f"购票直达：{good}"

    class _LLM:
        available = True

        def __init__(self):
            self.calls = 0
            self.mode = "stream"

        def _tool_call(self):
            return {"id": "c1", "name": "live_ticket_price",
                    "function": {"name": "live_ticket_price",
                                 "arguments": '{"spot":"珠江夜游"}'}}

        def chat_stream(self, messages, **kw):
            self.mode = "stream"
            self.calls += 1
            if self.calls == 1:
                yield ("tool_calls", [{"id": "c1", "name": "live_ticket_price",
                                       "args": '{"spot":"珠江夜游"}', "final": ""}])
                yield ("final", "")
            else:
                yield ("text", f"购票链接：{bad}")
                yield ("final", f"购票链接：{bad}")

        def chat(self, messages, **kw):
            self.mode = "chat"
            self.calls += 1
            if self.mode == "chat" and self.calls == 1:
                return {"role": "assistant", "content": "", "tool_calls": [self._tool_call()]}
            return {"role": "assistant", "content": f"购票链接：{bad}"}

    orig = A._dispatch
    A._dispatch = lambda ctx, name, args: tool_res
    try:
        ag = A.TripAgent()
        llm = _LLM()
        ag.llm = llm
        ag._HEARTBEAT_SEC = 100
        evs = list(ag.handle_stream("帮我随便聊聊"))
        txt = "".join(p for k, p in evs if k == "text")
        assert good in txt and bad not in txt, txt
        assert llm.calls == 2

        ag2 = A.TripAgent()
        llm2 = _LLM()
        ag2.llm = llm2
        out = ag2._llm_turn("帮我随便聊聊")
        assert good in out and bad not in out, out
        assert llm2.calls == 2
    finally:
        A._dispatch = orig


def test_llm_turn_deadline_wraps_up_without_dispatching_remaining_tools():
    """非流式 _llm_turn：整轮到点或剩余不足 3s 时直接完整收尾，不再派发工具。"""
    import time
    import gdt.agent as A

    class _SlowToolLLM:
        available = True

        def __init__(self):
            self.calls = 0

        def chat(self, messages, **kw):
            self.calls += 1
            time.sleep(0.15)
            return {"role": "assistant", "content": "",
                    "tool_calls": [{"id": f"c{i}", "type": "function",
                                    "function": {"name": "recommend_spots",
                                                 "arguments": '{"city":"广州"}'}}
                                   for i in range(6)]}

    class _HangLLM:
        available = True

        def __init__(self):
            self.calls = 0

        def chat(self, messages, **kw):
            self.calls += 1
            time.sleep(2)
            return {"role": "assistant", "content": "迟到"}

    dispatched = []
    orig = A._dispatch
    A._dispatch = lambda ctx, name, args: dispatched.append(name) or "ok"
    try:
        ag = A.TripAgent()
        llm = _SlowToolLLM()
        ag.llm = llm
        ag._MAX_TURN_SECONDS = 0.3
        t0 = time.monotonic()
        out = ag._llm_turn("用知识库把广东 150 个景点逐个讲透")
        assert time.monotonic() - t0 < 1.2
        assert dispatched == [], dispatched
        assert "秒上限" in out and "按城市/分批继续问" in out, out
        assert llm.calls == 1

        ag2 = A.TripAgent()
        llm2 = _HangLLM()
        ag2.llm = llm2
        ag2._MAX_TURN_SECONDS = 0.25
        t0 = time.monotonic()
        out2 = ag2._llm_turn("帮我随便聊聊")
        assert time.monotonic() - t0 < 1.2
        assert "秒上限" in out2 and "按城市/分批继续问" in out2, out2
    finally:
        A._dispatch = orig


def test_budget_from_text_colloquial_amounts():
    """口语预算金额都能认；没有数字的“别太贵/省点”不产生预算。"""
    import gdt.agent as A
    assert A._budget_from_text("预算 400") == 400
    assert A._budget_from_text("预算约 500") == 500
    assert A._budget_from_text("控制在400以内") == 400
    assert A._budget_from_text("压到 400 以内") == 400
    assert A._budget_from_text("400以内") == 400
    assert A._budget_from_text("人均300") == 300
    # 口径：明确“N个人预算X”按总预算除以人数折算成人均；“拿不准”的裸金额按人均
    assert A._budget_from_text("两个人预算800") == 400
    assert A._budget_from_text("别太贵") == 0
    assert A._budget_from_text("省点") == 0
    assert A._budget_from_text("3天以内") == 0
    assert A._budget_from_text("10:00以内") == 0

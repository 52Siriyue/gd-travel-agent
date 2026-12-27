# 测试：订单草稿、确认流程与实时比价
"""订单与实时比价测试。"""
from __future__ import annotations

from gdt.agent import TripAgent, tool_plan_trip, tool_prepare_order, tool_confirm_order, TripContext
from gdt.data_spots import match_spot, match_spots_in_text, recommend

def test_order_flow():
    ctx = TripContext()
    out = tool_prepare_order(ctx, "广州塔", "2026-11-01", 2)
    assert "GD-" in out and "待确认" in out
    result = tool_confirm_order(ctx, ctx.last_order_id)
    assert "已确认" in result and "meituan" in result


def test_order_rejects_bad_count_and_survives_broken_file():
    """人数非法直接拒（不落一份负数总价的订单）；单份存档坏了不影响列表。"""
    from gdt import booking
    from gdt.data_spots import match_spot
    spot = match_spot("广州塔")[0]
    for bad in (0, -3, "两个"):
        try:
            booking.create_order(spot, "2026-12-01", bad)
        except ValueError as e:
            assert "人数" in str(e), e
        else:
            raise AssertionError(f"count={bad!r} 应该被拒")
    bad_file = booking._order_dir() / "GD-BROKEN.json"
    bad_file.write_text('{"order_id": "GD-BROKEN"', encoding="utf-8")
    try:
        orders = booking.list_orders()
        assert isinstance(orders, list) and all(o.order_id != "GD-BROKEN" for o in orders)
    finally:
        bad_file.unlink(missing_ok=True)


def test_compare_data_cached_and_falls_back_to_search_links():
    """compare_data：30 分钟内同一景点只联网一次；直达解析失败回退平台站内搜索。"""
    from gdt import booking

    calls = {"price": 0, "direct": 0}
    orig = (booking.fetch_live_price, booking.resolve_direct_links)
    try:
        def fake_price(name, ask=""):
            calls["price"] += 1
            return 150.0, "本地宝（实时搜索·门票价）https://x"

        def fake_direct(name):
            calls["direct"] += 1
            return {"ctrip": "https://gs.ctrip.com/html5/you/sight/1.html"}   # 点评没解析到

        booking.fetch_live_price = fake_price
        booking.resolve_direct_links = fake_direct
        booking.clear_compare_cache()
        d1 = booking.compare_data("广州塔")
        booking.compare_data("广州塔")
        assert calls == {"price": 1, "direct": 1}, f"缓存没生效：{calls}"
        assert d1["price"] == 150.0 and d1["spot"] == "广州塔" and d1["checked_at"]
        assert d1["source"].startswith("本地宝")
        assert d1["links"]["ctrip"] == "https://gs.ctrip.com/html5/you/sight/1.html"
        assert d1["links"]["dianping"].startswith("https://m.dianping.com/search/keyword/")
        assert d1["links"]["meituan"].startswith("https://i.meituan.com/s/")
        # 返回的是副本：调用方改了不污染缓存
        d1["price"] = 999
        assert booking.compare_data("广州塔")["price"] == 150.0
        # 换了问句票种就不共用缓存
        booking.compare_data("广州塔", "索道多少钱")
        assert calls["price"] == 2
        # 查价抛异常不能炸导出：降级为未查到 + 仍给搜索链接
        def boom(*a, **k):
            raise RuntimeError("network down")
        booking.fetch_live_price = boom
        booking.clear_compare_cache()
        d3 = booking.compare_data("白云山")
        assert d3["price"] is None and d3["links"]["douyin"].startswith("https://www.douyin.com/")
    finally:
        booking.fetch_live_price, booking.resolve_direct_links = orig
        booking.clear_compare_cache()


def test_compare_section_in_markdown_and_html():
    """行程书比价板块：只列收费景点、带来源/未查到、四平台新窗口链接、不拿旧价冒充实时价。"""
    from gdt import report
    from gdt.planner import plan_route
    it = plan_route([match_spot("广州塔")[0], match_spot("沙面岛")[0],
                     match_spot("广州塔")[0]], days=2, start_date="2026-12-10")
    blocks = [
        {"spot": "广州塔", "price": 150.0, "source": "本地宝（实时搜索·门票价）https://x/y",
         "checked_at": "12-16 18:00",
         "links": {"meituan": "https://m.example/mt?a=1&b=2", "ctrip": "https://m.example/ct",
                   "douyin": "https://m.example/dy", "dianping": "https://m.example/dp"}},
        {"spot": "珠海渔女", "price": None, "source": "", "checked_at": "12-16 18:00",
         "links": {"meituan": "https://m.example/mt2", "ctrip": "https://m.example/ct2",
                   "douyin": "https://m.example/dy2", "dianping": "https://m.example/dp2"}},
    ]
    b = report.ReportBundle(itinerary=it, compare_blocks=blocks)
    md = report.build_markdown(b)
    html_out = report.build_html(b)
    assert "## 💰 门票比价" in md, "Markdown 缺比价板块"
    assert "| 景点 | 实时参考价（含来源） | 美团 | 携程 | 抖音 | 大众点评 |" in md
    assert "¥150/人 · 来源：本地宝 · 12-16 18:00" in md, md[md.find("门票比价"):][:400]
    assert "https://x/y" not in md, "来源里的长跳转 URL 不该塞进表格"
    assert "[美团](https://m.example/mt?a=1&b=2)" in md
    assert "未查到实时价" in md
    # 比价板块在行程总览之后、天气之前
    assert md.find("门票比价") > md.find("行程总览")
    assert md.find("门票比价") < md.find("出行清单")
    assert "<h2>💰 门票比价" in html_out
    assert 'href="https://m.example/mt?a=1&amp;b=2" target="_blank" rel="noopener noreferrer"' in html_out
    assert "¥150/人 · 来源：本地宝" in html_out and "未查到实时价" in html_out
    # 所有平台链接都是新窗口打开
    seg = html_out[html_out.find("💰 门票比价"):html_out.find("出行清单")]
    assert seg.count('target="_blank"') == 8, seg.count('target="_blank"')
    # 没有比价块（免费景点行程）就不出空板块
    md2 = report.build_markdown(report.ReportBundle(itinerary=plan_route(
        [match_spot("沙面岛")[0]], days=1)))
    assert "门票比价" not in md2


def test_create_order_compare_block_and_single_compare_source():
    """create_order 只用 compare_data 一次取价+四平台直达；草稿正文含比价板块。"""
    from gdt import booking
    from gdt.data_spots import match_spot

    spot = match_spot("珠江夜游")[0]
    links = {
        "meituan": "https://i.meituan.com/item/ceremony-test",
        "ctrip": "https://you.ctrip.com/sight/zhujiang-test.html",
        "douyin": "https://www.douyin.com/search/zhujiang-test",
        "dianping": "https://www.dianping.com/shop/zhujiang-test",
    }
    calls = []

    def fake_compare(name, ask=""):
        calls.append((name, ask))
        return {"spot": name, "price": 128.0, "source": "测试来源（实时搜索）",
                "checked_at": "12-18 12:00", "links": dict(links)}

    orig = (booking.compare_data, booking.fetch_live_price)
    booking.compare_data = fake_compare
    booking.fetch_live_price = lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("create_order 已经走 compare_data，不该再调 fetch_live_price"))
    try:
        draft = booking.create_order(spot, "2026-12-19", 2)
        assert len(calls) == 1 and calls[0][0] == spot.name, calls
        assert draft.compare_links == links
        out = booking.format_order(draft)
        assert "💰 多平台比价直达（实时联网参考）" in out, out
        assert "价格来源：测试来源（实时搜索）" in out and "下单平台" in out, out
        assert "2026-12-19" in out and "2 人" in out and "¥256" in out, out
        for label, key in (("美团", "meituan"), ("携程", "ctrip"),
                           ("抖音", "douyin"), ("大众点评", "dianping")):
            assert f"- {label}：{links[key]}" in out, (label, out)
    finally:
        booking.compare_data, booking.fetch_live_price = orig


def test_confirm_order_has_four_platform_direct_entries():
    """确认订单的门票入口含美团直达优先+备选，以及携程/抖音/大众点评直达。"""
    from gdt import booking
    from gdt.data_spots import match_spot

    spot = match_spot("珠江夜游")[0]
    links = {
        "meituan": "https://i.meituan.com/item/mt-compare",
        "ctrip": "https://you.ctrip.com/sight/ctrip-compare.html",
        "douyin": "https://www.douyin.com/search/dy-compare",
        "dianping": "https://www.dianping.com/shop/dp-compare",
    }
    orig = (booking.compare_data, booking.fetch_live_price, booking.resolve_meituan_urls)
    try:
        booking.fetch_live_price = lambda *a, **k: (_ for _ in ()).throw(AssertionError("不应调用"))
        booking.compare_data = lambda name, ask="": {
            "spot": name, "price": 128.0, "source": "测试来源", "checked_at": "12-18 12:00",
            "links": dict(links)}
        draft = booking.create_order(spot, "2026-12-19", 2)
        booking.resolve_meituan_urls = lambda name, n=2: [
            "https://i.meituan.com/item/mt-direct-1",
            "https://i.meituan.com/item/mt-direct-2",
        ]
        booking.compare_data = lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("草稿已保存四平台链接，确认时不应重复查 compare_data"))
        out = booking.confirm_order(draft.order_id)
        assert "美团-商品页直达：https://i.meituan.com/item/mt-direct-1" in out, out
        assert "备选：https://i.meituan.com/item/mt-direct-2" in out, out
        assert "美团-站内搜索" in out, out
        assert "携程-直达：https://you.ctrip.com/sight/ctrip-compare.html" in out, out
        assert "抖音-直达：https://www.douyin.com/search/dy-compare" in out, out
        assert "大众点评-直达：https://www.dianping.com/shop/dp-compare" in out, out
        saved = booking.load_order(draft.order_id)
        assert saved.status == "handed_off" and saved.links.get("meituan_direct") in out, saved
    finally:
        booking.compare_data, booking.fetch_live_price, booking.resolve_meituan_urls = orig


def test_confirm_old_order_without_compare_links_backfills():
    """旧订单 JSON 没有 compare_links 也能加载/格式化；确认时按需补查并写回。"""
    import json
    from dataclasses import asdict
    from gdt import booking
    from gdt.data_spots import match_spot

    spot = match_spot("珠江夜游")[0]
    oid = "GD-20261219-9099"
    draft = booking.OrderDraft(
        order_id=oid, spot_id=spot.id, spot_name=spot.name, city=spot.city,
        date="2026-12-19", count=2, unit_price_est=spot.ticket,
        total_est=spot.ticket * 2, platforms=["美团旅行", "携程"],
        links=booking.build_links(spot), created_at="2026-12-19 10:00:00",
        live_price=None, live_price_src="")
    data = asdict(draft)
    data.pop("compare_links", None)
    path = booking._order_dir() / f"{oid}.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    fresh = {
        "meituan": "https://i.meituan.com/item/old-backfill-mt",
        "ctrip": "https://you.ctrip.com/sight/old-backfill-ctrip.html",
        "douyin": "https://www.douyin.com/search/old-backfill-dy",
        "dianping": "https://www.dianping.com/shop/old-backfill-dp",
    }
    calls = []

    def fake_compare(name, ask=""):
        calls.append(name)
        return {"spot": name, "price": None, "source": "", "checked_at": "12-19 10:00",
                "links": dict(fresh)}

    orig = (booking.compare_data, booking.resolve_meituan_urls)
    booking.compare_data = fake_compare
    booking.resolve_meituan_urls = lambda name, n=2: []
    try:
        loaded = booking.load_order(oid)
        assert loaded is not None and loaded.compare_links == {}, loaded
        # 旧草稿无 compare_links 时格式化仍退到旧 links 的站内搜索，正文不崩
        draft_text = booking.format_order(loaded)
        assert "多平台比价直达" in draft_text and "美团" in draft_text, draft_text
        out = booking.confirm_order(oid)
        assert calls == [spot.name], calls
        for label, key in (("携程-直达", "ctrip"), ("抖音-直达", "douyin"),
                           ("大众点评-直达", "dianping")):
            assert f"{label}：{fresh[key]}" in out, (label, out)
        saved = booking.load_order(oid)
        assert saved.status == "handed_off" and saved.compare_links.get("ctrip") == fresh["ctrip"], saved
    finally:
        booking.compare_data, booking.resolve_meituan_urls = orig
        path.unlink(missing_ok=True)


def test_direct_order_returns_raw_format_without_llm():
    """明确订票句走规则直通，原样返回订单草稿（含四平台比价链接），不调 LLM。"""
    from types import SimpleNamespace
    import gdt.agent as A

    sentinel = ("🎫 订单草稿 GD-20261219-1234（待确认）\n"
                "  下单平台：美团旅行 / 携程\n"
                "💰 多平台比价直达（实时联网参考）\n"
                "- 美团：https://i.meituan.com/mt\n"
                "- 携程：https://you.ctrip.com/ctrip\n"
                "- 抖音：https://www.douyin.com/dy\n"
                "- 大众点评：https://www.dianping.com/dp\n"
                "- 原始草稿尾行")
    calls = []

    def fake_prepare(ctx, spot, date="", count=1):
        calls.append((spot, date, count))
        return sentinel

    orig = A.tool_prepare_order
    A.tool_prepare_order = fake_prepare
    try:
        ag = A.TripAgent()
        ag.llm = SimpleNamespace(available=True)
        ag._llm_turn = lambda *a, **k: (_ for _ in ()).throw(AssertionError("明确订票不该调 LLM"))
        out = ag.handle("订票 珠江夜游 2026-12-19 2人")
        assert out == sentinel and calls == [("珠江夜游", "2026-12-19", 2)], (out, calls)
        out2 = ag.handle("订票 珠江夜游 2人")
        assert out2 == sentinel and calls[-1] == ("珠江夜游", "", 2), (out2, calls)
        assert ag.history[-1]["content"] == sentinel
        # 流式入口同样直通，不调用 LLM
        ag2 = A.TripAgent()
        ag2.llm = SimpleNamespace(available=True)
        evs = list(ag2.handle_stream("订票 珠江夜游 2026-12-19 2人"))
        txt = "".join(p for k, p in evs if k == "text")
        assert txt == sentinel and calls[-1] == ("珠江夜游", "2026-12-19", 2), (txt[:80], calls)
    finally:
        A.tool_prepare_order = orig


def test_llm_order_tool_result_passed_through_unchanged():
    """LLM 路径调 prepare_ticket_order/confirm_order 时，工具原文直接作为最终回复，不压缩。"""
    import gdt.agent as A
    from gdt import booking

    links = {
        "meituan": "https://i.meituan.com/item/llm-mt",
        "ctrip": "https://you.ctrip.com/sight/llm-ctrip.html",
        "douyin": "https://www.douyin.com/search/llm-dy",
        "dianping": "https://www.dianping.com/shop/llm-dp",
    }
    orig = (booking.compare_data, booking.fetch_live_price)

    def fake_compare(name, ask=""):
        return {"spot": name, "price": 128.0, "source": "测试来源",
                "checked_at": "12-18 12:00", "links": dict(links)}

    booking.compare_data = fake_compare
    booking.fetch_live_price = lambda *a, **k: (_ for _ in ()).throw(AssertionError("不应调用"))

    class _LLM:
        available = True

        def __init__(self):
            self.calls = 0

        def chat(self, messages, **kw):
            self.calls += 1
            if self.calls == 1:
                return {"role": "assistant", "content": "",
                        "tool_calls": [{"id": "c1", "type": "function",
                                        "function": {"name": "prepare_ticket_order",
                                                     "arguments": '{"spot":"珠江夜游","date":"2026-12-19","count":2}'}}]}
            return {"role": "assistant", "content": "模型压缩版：已下单，略去比价链接"}

        def chat_stream(self, messages, **kw):
            self.calls += 1
            if self.calls == 1:
                yield ("tool_calls", [{"id": "s1", "name": "prepare_ticket_order",
                                       "args": '{"spot":"珠江夜游","date":"2026-12-19","count":2}'}])
                yield ("final", "")
            else:
                yield ("text", "模型压缩版：已下单，略去比价链接")
                yield ("final", "模型压缩版：已下单，略去比价链接")

    try:
        ag = A.TripAgent()
        llm = _LLM()
        ag.llm = llm
        out = ag.handle("订票吧")
        order = booking.load_order(ag.ctx.last_order_id)
        raw = booking.format_order(order)
        assert out == raw and llm.calls == 1, (out, raw, llm.calls)
        assert "模型压缩版" not in out
        for key in links:
            assert links[key] in out, (key, out)
        assert "多平台比价直达" in out and "价格来源：测试来源" in out

        ag2 = A.TripAgent()
        llm2 = _LLM()
        ag2.llm = llm2
        ag2._HEARTBEAT_SEC = 100
        evs = list(ag2.handle_stream("订票吧"))
        txt = "".join(p for k, p in evs if k == "text")
        order2 = booking.load_order(ag2.ctx.last_order_id)
        raw2 = booking.format_order(order2)
        assert txt == raw2 and llm2.calls == 1, (txt[:120], raw2[:120], llm2.calls)
        assert "模型压缩版" not in txt and all(links[k] in txt for k in links)
    finally:
        booking.compare_data, booking.fetch_live_price = orig


def test_compare_data_stale_cache_fallback_and_fresh_not_network():
    """30 分钟内 fresh 不重复联网；过期 ≤24h 且联网失败/超时返回带时间的 stale 旧价。"""
    import time
    import gdt.agent as A
    from gdt import booking

    calls = {"price": 0, "direct": 0}
    orig = (booking.fetch_live_price, booking.resolve_direct_links)
    orig_timeout = booking._LIVE_PRICE_ATTEMPT_TIMEOUT
    try:
        def fake_price(name, ask=""):
            calls["price"] += 1
            return 150.0, "本地宝（实时搜索·门票价）https://x"

        def fake_direct(name):
            calls["direct"] += 1
            return {"ctrip": "https://gs.ctrip.com/html5/you/sight/1.html"}

        booking.fetch_live_price = fake_price
        booking.resolve_direct_links = fake_direct
        booking.clear_compare_cache()
        d1 = booking.compare_data("广州塔")
        d2 = booking.compare_data("广州塔")
        assert calls == {"price": 1, "direct": 1}, calls
        assert d1["stale"] is False and d2["stale"] is False and d1["checked_at"]
        assert d1["price"] == 150.0

        # 过期但 ≤24h，且联网超时：立刻回旧价 + 上次查询时间，不冒充刚查
        booking.clear_compare_cache()
        old_when = "12-20 21:47"
        old_links = dict(d1["links"])
        booking._COMPARE_CACHE["广州塔|"] = (
            time.monotonic() - booking._COMPARE_TTL - 60,
            {"spot": "广州塔", "price": 150.0, "source": "旧来源",
             "checked_at": old_when, "links": old_links})
        booking._LIVE_PRICE_ATTEMPT_TIMEOUT = 0.15
        stale_calls = {"price": 0, "direct": 0}

        def slow_price(name, ask=""):
            stale_calls["price"] += 1
            time.sleep(2)
            return None, ""

        def tracking_direct(name):
            stale_calls["direct"] += 1
            return {}

        booking.fetch_live_price = slow_price
        booking.resolve_direct_links = tracking_direct
        t0 = time.monotonic()
        stale = booking.compare_data("广州塔")
        cost = time.monotonic() - t0
        assert cost < 1.2, cost
        assert stale["price"] == 150.0 and stale["stale"] is True, stale
        assert stale["checked_at"] == old_when and stale["source"] == "旧来源"
        assert stale_calls == {"price": 1, "direct": 0}, stale_calls
        assert stale["links"] == old_links

        # 工具文案必须明示上次查询时间与仅供参考，不能说“实时参考价/联网查询”
        ag = A.TripAgent()
        saved_compare = booking.compare_data
        booking.compare_data = lambda *a, **k: dict(stale)
        try:
            out = A.tool_live_price(ag.ctx, "广州塔", "广州塔门票多少钱")
        finally:
            booking.compare_data = saved_compare
        assert f"上次查询时间 {old_when}，价格可能变动，以平台当日实价为准" in out, out
        assert "实时参考价" not in out and "联网查询" not in out, out
        assert "多平台比价直达" in out
    finally:
        booking.fetch_live_price, booking.resolve_direct_links = orig
        booking._LIVE_PRICE_ATTEMPT_TIMEOUT = orig_timeout
        booking.clear_compare_cache()


def test_compare_data_no_cache_timeout_degrades_within_budget():
    """无缓存且联网超时：两次 10s 短尝试在预算内返回降级文本（四平台链接+库内参考价）。"""
    import time
    import gdt.agent as A
    from gdt import booking, search as S

    orig = (booking.fetch_live_price, booking.resolve_direct_links,
            booking._LIVE_PRICE_ATTEMPT_TIMEOUT, S.online_search)
    real_fetch = booking.fetch_live_price
    try:
        calls = {"price": 0}

        def slow_price(name, ask=""):
            calls["price"] += 1
            time.sleep(2)
            return None, ""

        booking.fetch_live_price = slow_price
        booking.resolve_direct_links = lambda name: {}
        booking._LIVE_PRICE_ATTEMPT_TIMEOUT = 0.15
        booking.clear_compare_cache()
        t0 = time.monotonic()
        data = booking.compare_data("白云山")
        cost = time.monotonic() - t0
        assert cost < 1.2, f"无缓存超时应快速降级，实际 {cost:.2f}s"
        assert calls["price"] == 2, calls
        assert data["price"] is None and data["stale"] is False, data
        assert data["links"]["meituan"].startswith("https://i.meituan.com/")

        ag = A.TripAgent()
        out = A.tool_live_price(ag.ctx, "白云山", "白云山门票多少钱")
        assert "实时票价暂时查不到" in out, out
        assert "库内参考" in out and "多平台比价直达" in out, out
        assert "美团" in out and "大众点评" in out, out

        # fetch_live_price 自身也受单次预算约束：网络调用卡 2s 时按 budget 返回
        def slow_search(q, n=8):
            time.sleep(2)
            return []

        S.online_search = slow_search
        t1 = time.monotonic()
        val = real_fetch("广州塔", "", budget=0.2)
        cost2 = time.monotonic() - t1
        assert val == (None, ""), val
        assert cost2 < 0.8, f"fetch_live_price 未遵守内部预算：{cost2:.2f}s"
    finally:
        (booking.fetch_live_price, booking.resolve_direct_links,
         booking._LIVE_PRICE_ATTEMPT_TIMEOUT, S.online_search) = orig
        booking.clear_compare_cache()

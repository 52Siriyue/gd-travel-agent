"""核心逻辑测试：python tests/test_planner.py 或 pytest tests/"""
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
atexit.register(lambda: shutil.rmtree(_TMP_DIR, ignore_errors=True))

from gdt.data_spots import match_spot, match_spots_in_text, recommend  # noqa: E402
from gdt.geo import haversine_km, road_segment  # noqa: E402
from gdt.geo import GeoPoint  # noqa: E402
from gdt.planner import GAP_MIN, plan_route, format_itinerary  # noqa: E402
from gdt.agent import TripAgent, tool_plan_trip, tool_prepare_order, tool_confirm_order, TripContext  # noqa: E402


def test_haversine():
    # 广州→深圳 直线约 100km
    d = haversine_km(23.1291, 113.2644, 22.5431, 114.0579)
    assert 90 < d < 115, d


def test_road_segment():
    a = GeoPoint("广州市中心", "广州", 23.1291, 113.2644)
    b = GeoPoint("陈家祠", "广州", 23.1148, 113.2457)
    seg = road_segment(a, b)
    assert 0 < seg.km < 10 and seg.minutes > 0 and not seg.intercity


def test_fuzzy_match():
    spot, alts = match_spot("小蛮腰")
    assert spot and spot.name == "广州塔"
    spot2, alts2 = match_spot("长隆")
    assert spot2 is None or spot2.name  # 泛词可能无唯一解，不应崩溃
    spot3, _ = match_spot("广州长隆")
    assert spot3 and spot3.city == "广州"


def test_match_in_text():
    spots = match_spots_in_text("帮我安排广州塔、沙面和珠江夜游，再去潮州古城")
    names = [s.name for s in spots]
    assert "广州塔" in names and "沙面岛" in names and "珠江夜游" in names and "潮州古城" in names


def test_plan_route_same_city():
    spots = [match_spot(n)[0] for n in ("广州塔", "陈家祠", "沙面", "白云山", "北京路步行街")]
    it = plan_route(spots, days=2)
    assert len(it.days) == 2
    assert all(len(d.cities) == 1 and d.cities[0] == "广州" for d in it.days)
    # 时间轴单调且包含午餐提示
    for d in it.days:
        assert d.visits[0].arrive_min >= 9 * 60
    txt = format_itinerary(it)
    assert "广州" in txt and "行程总览" in txt


def test_plan_route_auto_days():
    spots = [match_spot(n)[0] for n in ("广州塔", "陈家祠", "沙面", "丹霞山", "南华寺")]
    it = plan_route(spots)  # 自动分天
    assert len(it.days) >= 2
    assert it.total_km > 200  # 广州↔韶关往返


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


def test_recommend():
    spots = recommend(city="惠州", tag="海滩")
    assert spots and any("湾" in s.name for s in spots)


# ---------------- 新增模块 ----------------
def test_weather_code_map():
    from gdt.weather import WEATHER_CN, holiday_of, crowd_level
    from datetime import date
    assert "雨" in WEATHER_CN[61] and "晴" in WEATHER_CN[0]
    assert holiday_of(date(2026, 10, 2))  # 国庆段
    wk = crowd_level(date(2026, 10, 24))
    assert "周末" in wk and "提前订票" in wk and "中等偏高" not in wk, wk
    assert "人流较少" in crowd_level(date(2026, 10, 20))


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


def test_trains_fallback():
    from gdt.trains import _fallback
    text = _fallback("广州", "珠海", "2026-11-01", "测试")
    assert "12306.cn" in text and "广州" in text


def test_images_parser():
    # 离线可测：解析器对空响应返回空列表不崩
    from gdt.images import search_images
    assert isinstance(search_images("不存在的查询xyz", 1), list)


def test_closed_day_swap():
    from gdt.planner import _fix_closed_groups
    spots = [match_spot(n)[0] for n in ("黄埔军校", "广州塔", "沙面", "陈家祠")]
    groups = [[spots[0], spots[1]], [spots[2], spots[3]]]
    warnings: list[str] = []
    _fix_closed_groups(groups, ["2026-11-02", "2026-11-03"], warnings)  # 11-02 是周一
    assert spots[0] not in groups[0]            # 闭馆景点被移出周一
    assert any("调到" in w for w in warnings)   # 有对调说明


def test_pace_modes():
    spots = [match_spot(n)[0] for n in
             ("广州塔", "沙面岛", "陈家祠", "北京路步行街", "白云山", "越秀公园", "永庆坊")]
    compact = plan_route(spots, pace="compact")
    relaxed = plan_route(spots, pace="relaxed")
    assert len(compact.days) <= len(relaxed.days)
    assert compact.pace == "compact" and relaxed.pace == "relaxed"


def test_pace_shifts_start_time():
    """天数被锁死时，节奏至少要体现在"几点动身"上。

    之前 pace 只在自动分天时参与运算，指定天数后完全不生效，
    下拉框拨了等于没拨。
    """
    spots = [match_spot(n)[0] for n in ("广州塔", "沙面岛", "陈家祠", "珠江夜游")]
    times = {}
    for pace in ("compact", "standard", "relaxed"):
        it = plan_route(spots, days=2, pace=pace)
        times[pace] = min(v.arrive_min for d in it.days for v in d.visits)
    assert times["compact"] < times["standard"] < times["relaxed"], times


def test_pace_capacity_warning():
    """从容节奏装不下时给柔和建议：不能一边说“从容”一边说“更赶”。"""
    spots = [match_spot(n)[0] for n in
             ("广州塔", "沙面岛", "陈家祠", "珠江夜游", "白云山")]
    relaxed = plan_route(spots, days=2, pace="relaxed")
    joined = " ".join(relaxed.warnings)
    assert "从容" in joined and ("撤掉一个点" in joined or "更松" in joined), relaxed.warnings
    assert "会比" not in joined and "更赶" not in joined, relaxed.warnings
    # 标准节奏装得下就不该冒出这条噪音
    standard = plan_route(spots, days=2, pace="standard")
    assert not any("更赶" in w for w in standard.warnings), standard.warnings


def test_overnight_cities():
    from gdt.hotels import overnight_cities
    # 一天来回：不用订房
    one = plan_route([match_spot(n)[0] for n in ("广州塔", "沙面岛")], days=1)
    assert overnight_cities(one) == []
    # 广州加潮州两天：第 1 天下午就转到潮州，只睡潮州
    two = plan_route([match_spot(n)[0] for n in ("广州塔", "潮州古城", "广济桥")], days=2)
    assert overnight_cities(two) == ["潮州"], overnight_cities(two)
    # 同一城市三天：两晚都在广州，但只报一次
    same = plan_route([match_spot(n)[0] for n in ("广州塔", "沙面岛", "陈家祠", "白云山")], days=3)
    assert overnight_cities(same) == ["广州"]


def test_dates_and_weekday():
    spots = [match_spot(n)[0] for n in ("广州塔", "沙面岛")]
    it = plan_route(spots, days=2, start_date="2026-11-01")  # 周日
    assert it.days[0].date == "2026-11-01" and it.days[1].date == "2026-11-02"
    assert "周日" in it.days[0].date_label


def test_district_locations():
    from gdt.data_spots import spots_by_location, location_label, recommend
    sanshui = spots_by_location("三水区")
    assert len(sanshui) >= 4 and any("南丹山" in s.name for s in sanshui)
    assert location_label("三水区") == "佛山三水"
    raft = recommend(city="三水", tag="漂流")
    assert any("南丹山" in s.name for s in raft)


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


def test_budget_validation():
    spots = [match_spot(n)[0] for n in ("广州塔", "沙面岛", "陈家祠")]
    over = plan_route(spots, days=1, budget=50)
    ok = plan_route(spots, days=1, budget=2000)
    assert any("超出" in w for w in over.warnings)
    assert any("在预算内" in w for w in ok.warnings)
    assert over.budget == 50


def test_season_validation():
    it = plan_route([match_spot("南丹山森林王国")[0]], days=1, start_date="2026-12-05")
    assert any("季节" in w and "漂流" in w for w in it.warnings)
    it2 = plan_route([match_spot("南丹山森林王国")[0]], days=1, start_date="2026-07-01")
    assert not any("季节" in w for w in it2.warnings)


def test_wgs_to_gcj():
    from gdt.geo import _wgs84_to_gcj02
    lat, lng = _wgs84_to_gcj02(23.1066, 113.3245)   # 广州塔
    # GCJ02 相对 WGS84 偏移约 0.002~0.006 度
    assert 0.001 < abs(lat - 23.1066) < 0.008
    assert 0.001 < abs(lng - 113.3245) < 0.008


def test_idle_gap_detected():
    """白天被夜游项目隔开时，中间那段必须被识别为空档并给补位建议。"""
    spots = [match_spot(x)[0] for x in ("广州塔", "沙面岛", "珠江夜游")]
    it = plan_route(spots, days=2, start_date="2026-11-01")
    day1 = it.days[0]
    assert day1.idles, "第 1 天 11:33→18:30 之间应该有空档"
    idle = day1.idles[0]
    assert idle.minutes >= 180, idle.minutes
    assert idle.before == "珠江夜游", idle.before
    # 补位建议要顺路：市区空档不该推荐 30km 外的郊野景点
    assert all(p["km"] <= 30 for p in idle.picks), idle.picks
    assert idle.picks, "长空档应给出补位建议"


def test_idle_picks_exclude_taken():
    """补位建议不能推荐已经在行程里的景点。"""
    spots = [match_spot(x)[0] for x in ("广州塔", "沙面岛", "珠江夜游")]
    it = plan_route(spots, days=2, start_date="2026-11-01")
    chosen = {s.name for s in it.spot_list()}
    for d in it.days:
        for idle in d.idles:
            assert not ({p["name"] for p in idle.picks} & chosen), idle.picks


def test_lunch_fallback():
    """上午有安排就该有午餐；整天从傍晚才开始的不硬塞午饭。"""
    spots = [match_spot(x)[0] for x in ("广州塔", "沙面岛", "珠江夜游")]
    it = plan_route(spots, days=2, start_date="2026-11-01")
    assert it.days[0].lunch, "第 1 天上午有行程，应当安排午餐"
    # 整天只有夜游项目，18:30 才开始，塞午饭没有意义
    night = plan_route([match_spot("珠江夜游")[0]], days=1, start_date="2026-11-01")
    assert not night.days[0].lunch, "18:30 才开始的一天不该排午餐"


def test_evening_spot_does_not_idle_away_the_afternoon():
    """标了傍晚的景点只是建议，不该把白天整段空出来。

    广济桥的最佳时间是傍晚，早先的排法让它在 10:47 之后一直等到 17:00，
    中间五个多小时写成自由活动。一天三个景点排成这样，比白天去一趟更糟。
    """
    spots = [match_spot(x)[0] for x in ("潮州古城", "广济桥", "韩文公祠")]
    it = plan_route(spots, days=1, start_date="2026-11-22")
    d = it.days[0]
    bridge = next(v for v in d.visits if v.spot.name == "广济桥")
    assert bridge.arrive_min < 15 * 60, f"广济桥不该等到傍晚：{bridge.arrive}"
    # 只看景点之间的空档：收尾空档（before 为空）是当天最后一段，属于正常留白
    gaps = [(i.start_min, i.end_min) for i in d.idles if i.before]
    assert all(e - s < GAP_MIN for s, e in gaps), f"不该留出长空档：{gaps}"


def test_night_cruise_still_goes_after_dark():
    """珠江夜游白天不开船，该等还是要等。"""
    it = plan_route([match_spot("珠江夜游")[0]], days=1, start_date="2026-11-01")
    v = it.days[0].visits[0]
    assert v.arrive_min >= 18 * 60, f"夜游船应排在 18:30 之后，实际 {v.arrive}"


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


def test_no_idle_when_full_day():
    """排满的一天不该误报空档。"""
    spots = [match_spot(x)[0] for x in ("沙面岛", "陈家祠", "北京路步行街", "越秀公园")]
    it = plan_route(spots, days=1, start_date="2026-11-01")
    assert not it.days[0].idles, [(i.span, i.minutes) for i in it.days[0].idles]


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


def test_insert_spot_fills_gap():
    """点"加进行程"后，当天空档应该被吃掉，景点数 +1。"""
    from gdt.planner import insert_spot
    spots = [match_spot(x)[0] for x in ("广州塔", "沙面岛", "珠江夜游")]
    it = plan_route(spots, days=2, start_date="2026-11-01")
    before_visits = len(it.days[0].visits)
    before_gap = sum(i.minutes for i in it.days[0].idles)
    assert before_gap > 120, "这个组合第 1 天本来就该有空档"

    it, msg = insert_spot(it, 1, match_spot("白云山")[0])
    assert len(it.days[0].visits) == before_visits + 1
    after_gap = sum(i.minutes for i in it.days[0].idles)
    assert after_gap < before_gap - 120, f"空档没减少：{before_gap} → {after_gap}"
    assert "白云山" in msg


def test_insert_spot_only_touches_one_day():
    """只重排目标那一天，其它天的景点与顺序必须原样保留。"""
    from gdt.planner import insert_spot
    spots = [match_spot(x)[0] for x in ("广州塔", "沙面岛", "珠江夜游")]
    it = plan_route(spots, days=2, start_date="2026-11-01")
    day2_before = [v.spot.id for v in it.days[1].visits]
    day2_date = it.days[1].date

    it, _ = insert_spot(it, 1, match_spot("白云山")[0])
    assert [v.spot.id for v in it.days[1].visits] == day2_before
    assert it.days[1].date == day2_date
    # 总里程/门票要跟着重算，不能还是旧值
    assert it.total_km == round(sum(d.km for d in it.days), 1)
    assert it.ticket_total == sum(v.spot.ticket for d in it.days for v in d.visits)


def test_insert_spot_rejects_duplicate_and_bad_day():
    """重复加同一个景点、或天数越界，都要明确报错而不是静默改坏行程。"""
    from gdt.planner import insert_spot
    spots = [match_spot(x)[0] for x in ("广州塔", "沙面岛")]
    it = plan_route(spots, days=1, start_date="2026-11-01")
    it, _ = insert_spot(it, 1, match_spot("陈家祠")[0])
    try:
        insert_spot(it, 1, match_spot("陈家祠")[0])
    except ValueError as e:
        assert "已经在行程里" in str(e)
    else:
        raise AssertionError("重复插入应当报错")
    try:
        insert_spot(it, 9, match_spot("白云山")[0])
    except ValueError as e:
        assert "没有第 9 天" in str(e)
    else:
        raise AssertionError("天数越界应当报错")


def test_insert_spot_refreshes_other_day_picks():
    """加进去的景点，不能再出现在其它天的补位建议里。"""
    from gdt.planner import insert_spot
    spots = [match_spot(x)[0] for x in ("广州塔", "沙面岛", "珠江夜游")]
    it = plan_route(spots, days=2, start_date="2026-11-01")
    added = match_spot("广东省博物馆")[0]
    it, _ = insert_spot(it, 1, added)     # 第1天是周日，省博开门
    for d in it.days:
        for idle in d.idles:
            assert added.id not in {p.get("id") for p in idle.picks}, idle.picks


def test_insert_spot_rejects_closed_day():
    """周一闭馆的博物馆不能塞进周一那天——人到了门口才发现关门，比拒掉更糟。"""
    from gdt.planner import insert_spot
    spots = [match_spot(x)[0] for x in ("广州塔", "沙面岛", "珠江夜游")]
    it = plan_route(spots, days=2, start_date="2026-11-01")   # 11-02 是周一
    before = [v.spot.name for v in it.days[1].visits]
    try:
        insert_spot(it, 2, match_spot("广东省博物馆")[0])
    except ValueError as e:
        assert "闭馆" in str(e) and "第 1 天" in str(e), str(e)
    else:
        raise AssertionError("闭馆日应当拒绝加进去")
    assert [v.spot.name for v in it.days[1].visits] == before, "被拒时不能改动行程"


def test_gap_pick_skips_closed_spot():
    """空档补位也不能推荐当天闭馆的地方。"""
    from gdt.geo import GeoPoint
    from gdt.planner import _pick_for_gap
    anchor = GeoPoint("广州市中心", "广州", 23.1291, 113.2644)
    mon = {p["id"] for p in _pick_for_gap("广州", 300, set(), anchor, 20, "2026-11-02")}
    sun = {p["id"] for p in _pick_for_gap("广州", 300, set(), anchor, 20, "2026-11-01")}
    assert "gz10" not in mon, "周一的建议里不该出现每周一闭馆的广东省博物馆"
    assert "gz10" in sun, "周日应当能推荐它"


def test_remove_spot_restores_gap():
    """加错了能撤：撤掉之后那天的空档要重新出现，并且建议里能看到它。"""
    from gdt.planner import insert_spot, remove_spot
    spots = [match_spot(x)[0] for x in ("广州塔", "沙面岛", "珠江夜游")]
    it = plan_route(spots, days=2, start_date="2026-11-01")
    gap0 = sum(i.minutes for i in it.days[0].idles)

    it, _ = insert_spot(it, 1, match_spot("白云山")[0])
    it, msg = remove_spot(it, 1, match_spot("白云山")[0].id)
    assert "白云山" in msg
    assert [v.spot.name for v in it.days[0].visits] == ["沙面岛", "珠江夜游"]
    assert sum(i.minutes for i in it.days[0].idles) >= gap0 - 60, "撤掉后空档应该回来"
    names = [p["name"] for i in it.days[0].idles for p in i.picks]
    assert "白云山" in names, f"刚撤掉的景点应重新出现在补位建议里：{names}"
    assert it.total_km == round(sum(d.km for d in it.days), 1)


def test_add_then_remove_is_idempotent():
    """加一个景点再撤回来，整份行程必须回到一模一样。

    以前第 2 天用的是"城市中心"锚点，insert/remove 用的是"前一晚落脚点"，
    两边口径不同：加一次再撤一次，第 2 天的出发时刻和里程就漂了。
    """
    from gdt.planner import insert_spot, remove_spot
    spots = [match_spot(x)[0] for x in ("广州塔", "沙面岛", "陈家祠", "珠江夜游", "白云山", "越秀公园")]
    it = plan_route(spots, days=2, start_date="2026-11-01")
    before = [(d.start_time, d.end_time, d.km, [v.spot.name for v in d.visits]) for d in it.days]

    it2, _ = insert_spot(it, 1, match_spot("永庆坊")[0])
    it3, _ = remove_spot(it2, 1, match_spot("永庆坊")[0].id)
    after = [(d.start_time, d.end_time, d.km, [v.spot.name for v in d.visits]) for d in it3.days]
    assert after == before, f"加撤一轮后行程变了：\n{before}\n{after}"
    assert it3.total_km == it.total_km


def test_day_two_starts_from_last_night():
    """第 2 天从第 1 天最后一个景点出发，不再凭空从市中心开始。"""
    spots = [match_spot(x)[0] for x in ("广州塔", "沙面岛", "陈家祠", "珠江夜游", "白云山", "越秀公园")]
    it = plan_route(spots, days=2, start_date="2026-11-01")
    last1 = it.days[0].visits[-1]
    first2 = it.days[1].visits[0]
    assert first2.seg is not None
    # 分段里程应接近"昨晚落脚点 → 第 2 天第一站"，而不是市中心到第一站
    hop = haversine_km(last1.spot.lat, last1.spot.lng, first2.spot.lat, first2.spot.lng) * 1.3
    assert abs(first2.seg.km - hop) < 2.5, f"{first2.seg.km} vs {hop}"


def test_stay_hint_only_for_days_with_a_next_day():
    """住宿建议：多日行程每天给出"今晚住哪"，最后一天不需要。"""
    from gdt.planner import stay_hint
    from webapp import _days_payload
    spots = [match_spot(x)[0] for x in ("广州塔", "沙面岛", "陈家祠", "珠江夜游", "白云山", "越秀公园")]
    it = plan_route(spots, days=2, start_date="2026-11-01")
    days = _days_payload(it)
    assert days[0].get("stay", {}).get("text"), "第 1 天应该给出当晚住哪"
    assert not days[-1].get("stay"), "最后一天不用住宿建议"
    # 逻辑在 planner 里，网页卡片和导出的行程书共用同一份，别在两处各写一遍
    assert stay_hint(it.days[-1], None) == {}
    assert "明早" in stay_hint(it.days[0], it.days[1])["text"]
    stay = days[0]["stay"]
    assert stay["city"] == it.days[0].visits[-1].spot.city
    assert "明早" in stay["text"]
    # 单日行程不该冒出一条莫名其妙的住宿提示
    one = plan_route([match_spot(x)[0] for x in ("广州塔", "沙面岛")], days=1)
    assert all(not d.get("stay") for d in _days_payload(one))


def test_weather_brief_fits_in_title():
    """卡片标题只放得下一小截天气，完整那段有三行，不能直接塞进去。"""
    from webapp import _weather_brief
    full = ("🌦 广州 2026-11-23：阵雨 🌦，18.1~22.2℃，降雨概率 59%\n"
            "   客流：工作日（客流较低，游玩体验好）\n   建议：带伞")
    brief = _weather_brief(full)
    assert brief == "阵雨 🌦 18.1~22.2℃ 雨59%", brief
    assert "\n" not in brief and len(brief) < 30
    # 查询失败时不要把错误文本当天气显示
    assert _weather_brief("⚠ 天气查询失败（timeout），出行请查看天气 App") == ""
    assert _weather_brief("") == ""


def test_weather_cache_hits_once_and_skips_failures():
    """同一天同一城只查一次；查失败不缓存，下次还能重试。"""
    import gdt.weather as W
    calls = []

    def fake(city, d=None):
        calls.append(city)
        return f"🌦 {city} {d}：晴 ☀️，20~28℃，降雨概率 0%\n   客流：工作日"

    def fake_fail(city, d=None):
        calls.append(city)
        return "⚠ 天气查询失败（timeout），出行请查看天气 App"

    orig = W.city_weather
    try:
        W.city_weather = fake
        W._CACHE.clear()
        first = W.cached_weather("广州", "2026-11-23")
        W.cached_weather("广州", "2026-11-23")
        assert len(calls) == 1, f"第二次应该命中缓存，实际查了 {len(calls)} 次"

        W.city_weather = fake_fail
        W._CACHE.clear()
        W.cached_weather("佛山", "2026-11-23")
        W.cached_weather("佛山", "2026-11-23")
        assert len(calls) == 3, "失败的结果不能被缓存半小时"
    finally:
        W.city_weather = orig
        W._CACHE.clear()
    assert "晴" in first


def test_remove_spot_drops_empty_day():
    """撤完那天一个景点都不剩，就把整天移出，并重排序号。"""
    from gdt.planner import remove_spot
    spots = [match_spot(x)[0] for x in ("广州塔", "沙面岛", "珠江夜游")]
    it = plan_route(spots, days=2, start_date="2026-11-01")
    only = it.days[1].visits[0].spot
    it, msg = remove_spot(it, 2, only.id)
    assert len(it.days) == 1, f"空掉的那天该移除：{[d.index for d in it.days]}"
    assert [d.index for d in it.days] == [1], "剩余天要重新编号"
    assert "整天移出" in msg


def test_remove_spot_rejects_unknown():
    """撤一个不在这天的景点必须报错，不能悄悄把行程改短。"""
    from gdt.planner import remove_spot
    spots = [match_spot(x)[0] for x in ("沙面岛", "陈家祠")]
    it = plan_route(spots, days=1, start_date="2026-11-01")
    before = len(it.days[0].visits)
    try:
        remove_spot(it, 1, "gz04")   # 白云山，本来就没排进来
    except ValueError as e:
        assert "没有这个景点" in str(e)
    else:
        raise AssertionError("撤不存在的景点应当报错")
    assert len(it.days[0].visits) == before


def test_rebuild_keeps_everything_identical():
    """从"每天有哪些景点"重建，结果必须和原行程一模一样。

    刷新页面、换设备都靠这个函数把行程接回来，一旦重建会重新排序或重新
    分天，用户已经手动改过的行程就会被悄悄改掉。
    """
    from gdt.planner import rebuild_itinerary, insert_spot
    spots = [match_spot(x)[0] for x in ("广州塔", "沙面岛", "珠江夜游")]
    it = plan_route(spots, days=2, start_date="2026-11-01")
    it, _ = insert_spot(it, 1, match_spot("白云山")[0])
    groups = [[v.spot for v in d.visits] for d in it.days]

    re = rebuild_itinerary(groups, start_date=it.start_date, pace=it.pace)
    assert [d.date for d in re.days] == [d.date for d in it.days], "日期不能变"
    for a, b in zip(it.days, re.days):
        assert [v.spot.name for v in a.visits] == [v.spot.name for v in b.visits], \
            f"第{a.index}天的景点和顺序都应当不变"
        assert [(v.arrive, v.leave) for v in a.visits] == \
               [(v.arrive, v.leave) for v in b.visits], f"第{a.index}天时间轴应当一致"
        assert len(a.idles) == len(b.idles), "空档要跟着一起复原"
    assert abs(re.total_km - it.total_km) < 0.1
    assert re.ticket_total == it.ticket_total


def test_cross_city_starts_from_first_named_city():
    """跨城行程从"最先点名的景点所在市"起手，而不是景点最多的市。

    早先按数量定出发城市："广州塔 + 潮州三个景点"里潮州有 3 个，于是第 1 天
    09:17 就排在韩文公祠门口——人还在广州。数量多只说明那城玩得细。
    """
    spots = [match_spot(x)[0] for x in ("广州塔", "潮州古城", "广济桥", "韩文公祠")]
    it = plan_route(spots, days=2)
    assert it.origin_city == "广州", it.origin_city
    assert it.days[0].cities[0] == "广州", f"第 1 天应当还在广州：{it.days[0].cities}"
    # 后面几天才轮到潮州
    assert "潮州" in it.days[-1].cities


def test_cross_city_transfer_not_double_counted():
    """当天转场之后，次日不能再从老城跑一遍同样的长途。

    第 1 天写着"12:13 转场潮州"，第 2 天又从广州塔出发跑 447 公里，
    等于同一段路算了两遍，人一天都在车上。
    """
    spots = [match_spot(x)[0] for x in ("广州塔", "潮州古城", "广济桥", "韩文公祠")]
    it = plan_route(spots, days=2)
    d1, d2 = it.days[0], it.days[1]
    assert d1.transfer_to == "潮州" and d1.transfer_same_day, "第 1 天下午应当能转到潮州"
    seg = d2.visits[0].seg
    assert not seg.intercity, f"第 2 天不该再跨城：{seg.km}km"
    local1 = sum(v.seg.km for v in d1.visits if v.seg and not v.seg.intercity)
    assert local1 < 20, f"次日的市内车程不该包含跨城那段：{local1}km"
    assert d1.km > 400, f"跨城里程要记在转场那天：{d1.km}"


def test_origin_city_from_text():
    """"从广州出发"这种说法要认出来，否则第 1 天从潮州起手。"""
    from gdt.agent import _origin_city
    assert _origin_city("从广州出发 潮州古城 广济桥 2天") == "广州"
    assert _origin_city("广州出发去潮州玩两天") == "广州"
    assert _origin_city("规划 潮州古城 广济桥 2天") == ""

    spots = [match_spot(x)[0] for x in ("潮州古城", "广济桥", "韩文公祠")]
    it = plan_route(spots, days=2, start_city="广州")
    d1 = it.days[0]
    assert it.origin_city == "广州"
    assert d1.depart_from == "广州" and d1.depart_min, "第 1 天要有出发段"
    assert d1.route_label.startswith("广州→潮州"), d1.route_label


def test_tail_idle_when_day_ends_early():
    """一天早早收工，剩下的半天要登记成空档，不能停在下午两点就没下文。"""
    spots = [match_spot(x)[0] for x in ("陈家祠", "沙面")]
    it = plan_route(spots, days=1)
    d = it.days[0]
    tail = [x for x in d.idles if not x.before]
    assert tail, "收尾空档没登记"
    assert tail[0].end_min == 19 * 60


def test_transfer_survives_add_and_remove():
    """加一个景点再撤回，转场那行和当天结束时间都要回到原样。"""
    from gdt.planner import insert_spot, remove_spot
    spots = [match_spot(x)[0] for x in ("广州塔", "潮州古城", "广济桥", "韩文公祠")]
    it = plan_route(spots, days=2)
    before = [(d.start_time, d.end_time, d.transfer_to, d.transfer_same_day) for d in it.days]
    extra = match_spot("开元寺潮州")[0]
    it2, _ = insert_spot(it, 2, extra)
    assert it2.days[0].transfer_to == "潮州", "加景点后第 1 天的转场不能丢"
    it3, _ = remove_spot(it2, 2, extra.id)
    after = [(d.start_time, d.end_time, d.transfer_to, d.transfer_same_day) for d in it3.days]
    assert after == before, f"加撤之后应当回到原样：{before} → {after}"


def test_image_filter_drops_irrelevant_titles():
    """搜图结果要按标题过一遍：搜“韩文公祠”曾经返回一堆韩语学习图。"""
    from gdt.images import _keep, _relevant
    spot = match_spot("韩文公祠")[0]
    keys = (spot.name, spot.city)
    assert not _keep("韩语字母表巧记巧背 - 知乎", "https://pic3.zhimg.com/a.jpg", keys)
    assert _keep("潮州韩文公祠:免费参观的古迹", "https://img1.baidu.com/a.jpg", keys)
    # 字体站出的“字”和汽车图，跟景点无关，域名直接拒
    assert not _keep("韩", "https://font.hanyuguoxue.com/zidian/a.png", ())
    assert not _keep("某车型", "https://car3.autoimg.cn/a.jpg", ())
    # 早期缓存没有标题，来源不可查，一律不当真
    assert not _relevant({"full": "https://pic3.zhimg.com/a.jpg", "title": ""}, spot)
    assert _relevant({"full": "https://img1.baidu.com/a.jpg", "title": "潮州韩文公祠"}, spot)


def test_rebuild_rejects_empty():
    """空存档不能变成一条 0 天的假行程。"""
    from gdt.planner import rebuild_itinerary
    try:
        rebuild_itinerary([[], []])
    except ValueError as e:
        assert "空的" in str(e)
    else:
        raise AssertionError("空行程应当报错")


def test_train_rows_only_keep_real_destination():
    """12306 会把终点在更远处的车次也塞进结果，那条的到达时刻是更远那站的。"""
    from gdt.trains import _fmt_dur, _parse_train, _ticket
    rev = {"IZQ": "广州南", "CBQ": "潮汕", "CMQ": "潮阳"}
    f = [""] * 35
    f[3], f[6], f[7], f[8], f[9], f[10] = "G3017", "IZQ", "CBQ", "06:18", "08:25", "02:07"
    f[30], f[31] = "有", "3"
    row = "|".join(f)
    hit = _parse_train(row, "CBQ", rev)
    assert hit and hit["code"] == "G3017"
    assert hit["from_station"] == "广州南" and hit["to_station"] == "潮汕"
    # 问的是潮汕，终点在潮阳的那几行不要
    assert _parse_train(row, "CMQ", rev) is None
    assert _fmt_dur("02:07") == "2小时7分" and _fmt_dur("00:35") == "35分"
    assert _ticket("有") == "有票" and _ticket("3") == "剩3张" and _ticket("无") == "无票"


def test_trip_id_unique_within_same_second():
    """同一秒里两次规划不能拿到同一个 id，否则后一份存档覆盖前一份。"""
    from pathlib import Path

    import webapp

    ids = [webapp._save_trip({"days": [], "total_km": 0}) for _ in range(3)]
    try:
        assert len(set(ids)) == 3, ids
        assert all(webapp._trip_path(i) is not None for i in ids)
    finally:
        for tid in ids:
            (Path("output/history") / f"trip_{tid}.json").unlink(missing_ok=True)


def test_absurd_amap_duration_rejected_and_no_overflow():
    """高德把跨海路线报成十几小时时不能采信：既不能进缓存，也不能把时间轴顶过午夜。"""
    import tempfile

    import gdt.geo as G

    class Resp:
        def __init__(self, minutes):
            self._m = minutes

        def json(self):
            return {"status": "1", "route": {"paths": [{"duration": self._m * 60}]}}

    a = GeoPoint("长隆", "珠海", 22.1105, 113.5301)
    b = GeoPoint("外伶仃岛", "珠海", 22.0928, 114.0963)
    tmp = Path(tempfile.mkdtemp()) / "amap.json"
    orig = (G.requests.get, G.AMAP_CACHE, G.get)
    try:
        G.AMAP_CACHE = tmp
        G.get = lambda key, default="": "fake-key"
        G.requests.get = lambda *a, **k: Resp(678)
        assert G._amap_driving_min(a, b, est_min=156) is None, "678 分钟的跨海路线不该采信"
        assert not tmp.exists() or "678" not in tmp.read_text(encoding="utf-8"), "离谱值不能落盘"
        G.requests.get = lambda *a, **k: Resp(150)
        assert G._amap_driving_min(a, b, est_min=156) == 155, "合理值要照用（含 5 分钟接驳）"

        # 整条链路：行程再怪也不该出现 24:00 之后的时刻
        G.requests.get = lambda *a, **k: Resp(678)
        G.AMAP_CACHE = Path(tempfile.mkdtemp()) / "amap2.json"
        spots = [match_spot(x)[0] for x in ("情侣路", "长隆海洋王国", "外伶仃岛")]
        it = plan_route(spots, days=3, start_city="珠海")
        for d in it.days:
            for v in d.visits:
                assert v.leave_min < 24 * 60, f"第{d.index}天 {v.spot.name} 排到 {v.leave}"
    finally:
        G.requests.get, G.AMAP_CACHE, G.get = orig


def test_extra_days_tell_the_truth():
    """景点比天数少时按实际天数出，提示里不能出现"拆为 N 天"这种自相矛盾的话。"""
    spots = [match_spot("广州塔")[0], match_spot("沙面")[0]]
    it = plan_route(spots, days=4)
    assert len(it.days) == 2, [len(it.days)]
    warn = " ".join(it.warnings)
    assert "按 2 天排" in warn, warn
    assert "拆为 4 天" not in warn, warn


def test_ferry_island_gets_boarding_hint():
    """海岛要坐船，行程得主动提醒，不能只写个"车程"。"""
    spots = [match_spot(x)[0] for x in ("情侣路", "长隆海洋王国", "外伶仃岛")]
    it = plan_route(spots, days=3, start_city="珠海")
    assert any("需坐船" in w for w in it.warnings), it.warnings


def test_empty_spot_text_asks_for_names():
    """一个字没给时要问去哪些景点，别回"未识别：。"这种空列表话术。"""
    msg = tool_plan_trip(TripContext(), "")
    assert "景点" in msg and "未识别" not in msg, msg


def test_amap_cache_hot_path_avoids_disk_reads():
    """同一段路算第二次不该再读盘 / 再请求：进程内缓存要顶住。

    规划一次要算几十段车程，以前每段都重新解析 130KB 的 amap_cache.json，
    冷启动 1.5s 里绝大部分耗在这里。
    """
    import gdt.geo as G
    tmp = Path(tempfile.mkdtemp()) / "amap.json"
    orig = (G.requests.get, G.AMAP_CACHE, G.get)
    hits = []

    class Resp:
        def json(self):
            return {"status": "1", "route": {"paths": [{"duration": 600}]}}

    try:
        G.AMAP_CACHE = tmp
        G.get = lambda key, default="": "fake-key"
        G.requests.get = lambda *a, **k: (hits.append(1), Resp())[1]
        a = G.GeoPoint("甲", "广州", 23.1111, 113.1111)
        b = G.GeoPoint("乙", "广州", 23.2222, 113.2222)
        m1 = G._amap_driving_min(a, b, est_min=15)
        m2 = G._amap_driving_min(a, b, est_min=15)
        assert m1 == m2 == 15, (m1, m2)
        assert len(hits) == 1, f"第二次应该命中缓存，实际请求了 {len(hits)} 次"
        assert tmp.exists(), "算出来的车程要落盘，重启后不用重算"
    finally:
        G.requests.get, G.AMAP_CACHE, G.get = orig


def test_weather_bad_date_is_friendly():
    """日期格式不对时给人话，别让 ValueError 冒到 /api/weather 变成 500。"""
    from gdt.weather import city_weather
    msg = city_weather("广州", "2026-13-45")
    assert "看不懂" in msg, msg


def test_weather_forecast_fetched_once_per_city():
    """同一座城的多个日期只抓一次预报，逐日切片；过去的日期不拿今天冒充。"""
    import gdt.weather as W
    calls = []

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"daily": {
                "time": ["2026-11-25", "2026-11-26", "2026-11-27"],
                "weather_code": [0, 63, 80],
                "temperature_2m_max": [26, 22, 24],
                "temperature_2m_min": [18, 17, 19],
                "precipitation_probability_max": [5, 70, 50],
            }}

    orig = W.requests.get
    orig_cache = dict(W._CITY_FORECAST)
    try:
        W.requests.get = lambda *a, **k: (calls.append(1), Resp())[1]
        W._CITY_FORECAST.clear()
        d1 = W.city_weather("广州", "2026-11-26")
        d2 = W.city_weather("广州", "2026-11-27")
        assert len(calls) == 1, f"两天同城应该只抓一次，实际 {len(calls)} 次"
        assert "中雨" in d1 and "70%" in d1, d1
        assert "阵雨" in d2, d2
        past = W.city_weather("广州", "2026-11-01")
        assert "不在当前预报范围" in past, past
    finally:
        W.requests.get = orig
        W._CITY_FORECAST.clear()
        W._CITY_FORECAST.update(orig_cache)


def test_img_proxy_blocks_internal_hosts():
    """图片代理不能变成内网读取器：回环/内网/云元数据地址一律拒。"""
    import webapp

    def fake_gai(host, port, **kw):
        ip = {"evil.internal": "127.0.0.1", "meta.data": "169.254.169.254",
              "lan.box": "192.168.1.10", "cdn.ok": "93.184.216.34"}[host]
        return [(2, 1, 6, "", (ip, port))]

    orig = webapp.socket.getaddrinfo
    try:
        webapp.socket.getaddrinfo = fake_gai
        assert not webapp._public_image_url("http://evil.internal/x.jpg")
        assert not webapp._public_image_url("http://meta.data/latest/meta-data/")
        assert not webapp._public_image_url("http://lan.box/a.png")
        assert not webapp._public_image_url("file:///C:/Windows/win.ini")
        assert webapp._public_image_url("https://cdn.ok/a.jpg")
        assert not webapp._public_image_url("http://cdn.ok:22/a.jpg"), "非常见端口不放行"
        # 多 IP 的域名里混一个内网地址也不行（DNS 轮询可能把请求转进去）
        webapp.socket.getaddrinfo = lambda h, p, **kw: [
            (2, 1, 6, "", ("93.184.216.34", p)), (2, 1, 6, "", ("10.0.0.5", p))]
        assert not webapp._public_image_url("https://cdn.ok/a.jpg")
    finally:
        webapp.socket.getaddrinfo = orig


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


def test_frontend_map_is_self_hosted():
    """地图库必须本地自带：unpkg 被拦时 L.map 会在顶层抛错，整个页面脚本停摆。"""
    from gdt.config import PROJECT_ROOT
    js = PROJECT_ROOT / "static" / "vendor" / "leaflet" / "leaflet.js"
    assert js.exists() and js.stat().st_size > 100_000, "leaflet.js 没随仓库落地"
    assert "Leaflet" in js.read_text(encoding="utf-8", errors="ignore")[:800]
    html = (PROJECT_ROOT / "static" / "index.html").read_text(encoding="utf-8")
    assert "unpkg.com/leaflet" not in html, "页面不应再依赖 unpkg"
    assert "/static/vendor/leaflet/leaflet.js" in html
    assert "mapmask" in html, "加载失败要有空壳提示，不能整页报错"


def test_route_geometry_rejects_too_many_points():
    """点数超上限直接退回直线示意：每段都要打高德，不设限等于开放配额刷取。"""
    import webapp
    many = ";".join(f"{23.1+i * 0.01},{113.1+i * 0.01}" for i in range(20))
    r = webapp.api_route_geometry(many)
    assert r["ok"] is False and r["paths"] == []
    ok_pts = ";".join(f"{23.1+i * 0.01},{113.1+i * 0.01}" for i in range(3))
    r2 = webapp.api_route_geometry(ok_pts)
    assert "paths" in r2 and len(r2["paths"]) == 2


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


def test_frontend_esc_escapes_quotes():
    """esc 必须连引号一起转义，否则 URL 里的 \" 能跳出 href 造成注入。"""
    from gdt.config import PROJECT_ROOT
    html = (PROJECT_ROOT / "static" / "index.html").read_text(encoding="utf-8")
    line = next(l for l in html.splitlines() if l.startswith("function esc("))
    assert "&quot;" in line and "&#39;" in line, line
    assert "&lt;" in line and "&amp;" in line


def test_trains_rejects_same_city_and_bad_date():
    """同城、坏日期、过去日期都得当场答，不许去 12306 试站点组合。

    这三条在改造前都要走完整轮网络请求：同城实测 17 秒，坏日期 13 秒，
    最后还返回"广州南→广州南"这种废话。
    """
    from gdt.trains import query_trains
    same = query_trains("广州", "广州", "2026-12-05")
    assert "同城不用坐火车" in same and "车次（共" not in same, same[:80]
    # “广州市”和“广州”是同一个城市，别当成两个
    suffix = query_trains("广州市", "广州", "2026-12-05")
    assert "同城不用坐火车" in suffix, suffix[:80]
    bad = query_trains("广州", "潮州", "2026-12-32")
    assert "看不懂" in bad, bad[:80]
    past = query_trains("广州", "潮州", "2000-01-01")
    assert "已经过去" in past, past[:80]


def test_trains_header_counts_all_not_truncated():
    """标题里的"共 N 班"是总数，截断得要说明列出几班。"""
    from gdt.trains import _format
    one = {"code": "G1", "depart": "08:00", "from_station": "广州南", "arrive": "09:00",
           "to_station": "潮汕", "duration": "01:00", "second_class": "有", "first_class": "无"}
    text = _format("广州", "潮州", "2026-12-05", [dict(one) for _ in range(9)], top=6)
    head = text.splitlines()[0]
    assert "共 9 班" in head and "最早的 6 班" in head, head
    assert text.count("G1") == 6, text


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


def test_report_html_escapes_attribute_urls():
    """导出件里的图片/攻略链接来自外部搜索，URL 里的引号必须转义。

    旧代码 `<img src="{u}">` 直拼：一条带 `"` 的图片地址就能加个 onerror，
    用户双击打开导出的 HTML 就执行了（本地文件权限比网页更大）。
    """
    from gdt import report
    from gdt.planner import plan_route
    it = plan_route([match_spot("广州塔")[0], match_spot("沙面岛")[0]], days=2)
    bad = 'https://x.com/a.jpg" onerror="alert(1)'
    b = report.ReportBundle(itinerary=it,
                            image_blocks=[("广州塔", bad)],
                            guide_blocks=[("广州塔", "要点", [bad])])
    html_out = report.build_html(b)
    assert 'src="https://x.com/a.jpg" onerror=' not in html_out, "图片地址没转义"
    assert 'href="https://x.com/a.jpg" onerror=' not in html_out, "攻略链接没转义"
    assert "&quot;" in html_out
    # Markdown 版里的图片用单引号包裹，单引号不能原样出现
    md = report.build_markdown(b)
    assert "src='https://x.com/a.jpg'" not in md


def test_export_gathers_blocks_in_parallel():
    """导出时的天气/高铁/配图/住宿/比价互不依赖，必须并发凑齐。

    改造前串行：两日行程实测 32 秒（住宿 9.4s + 逐日天气 + 配图 各一段，
    最后才轮到 PDF）。这里把五路都换成固定耗时，串行会超过 1.2 秒。
    """
    import time
    import gdt.agent as A
    from gdt import report

    def slow(*a, **k):
        time.sleep(0.3)
        return "x"

    def fake_compare(name, ask=""):
        time.sleep(0.3)
        return {"spot": name, "price": 70.0, "source": "本地宝（实时搜索·门票价）",
                "checked_at": "12-16 18:00",
                "links": {"meituan": "https://m.example/mt", "ctrip": "https://m.example/ct",
                          "douyin": "https://m.example/dy", "dianping": "https://m.example/dp"}}

    orig = (A.cached_weather, A.query_trains, A.spot_images, A.suggest_hotels,
            report.export_report, A.booking.compare_data)
    try:
        A.cached_weather = lambda c, d=None: (time.sleep(0.3), "🌦 晴")[1]
        A.query_trains = lambda a, b, d=None: (time.sleep(0.3), "🚄 G1")[1]
        A.spot_images = lambda s, n=1: (time.sleep(0.3),
                                        [{"thumb": "https://x/a.jpg", "full": "https://x/a.jpg"}])[1]
        A.suggest_hotels = slow
        A.booking.compare_data = fake_compare
        report.export_report = lambda b, with_pdf=True: ("a.md", "a.html", None)

        # 两城两日：天气 2 天 + 高铁 1 段 + 配图 2 张 + 住宿 1 城 + 比价（收费景点）
        it = plan_route([match_spot("广州塔")[0], match_spot("潮州古城")[0]], days=2,
                        start_date="2026-12-10")
        ctx = TripContext()
        ctx.itinerary = it
        t0 = time.perf_counter()
        out = A.tool_export_report(ctx)
        cost = time.perf_counter() - t0
        assert "行程书已导出" in out or "行程" in out, out[:80]
        assert cost < 1.2, f"五路应并发，实际 {cost:.2f}s"
        assert ctx.bundle.image_blocks and ctx.bundle.weather_blocks
        assert ctx.bundle.compare_blocks, "收费景点应填进比价块"
    finally:
        (A.cached_weather, A.query_trains, A.spot_images, A.suggest_hotels,
         report.export_report, A.booking.compare_data) = orig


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


def test_chat_report_text_is_readable_and_has_no_table_syntax():
    """对话里的文本版行程书：总览+逐日+比价+订票清单+提示+文件名，只用 **/#/-/裸链接。"""
    import gdt.agent as A
    from gdt import report
    from gdt.planner import plan_route
    it = plan_route([match_spot("广州塔")[0], match_spot("沙面岛")[0]], days=2,
                    start_date="2026-12-19")
    it.book_spots = ["广州塔（需提前预约）"]
    it.warnings = ["测试提示：周末人多"]
    blocks = [
        {"spot": "广州塔", "price": 150.0, "source": "本地宝（实时搜索·门票价）https://x/y",
         "checked_at": "12-16 18:00",
         "links": {"meituan": "https://m.example/mt", "ctrip": "https://m.example/ct",
                   "douyin": "https://m.example/dy", "dianping": "https://m.example/dp"}},
    ]
    b = report.ReportBundle(itinerary=it, compare_blocks=blocks)
    out = A._chat_report_text(it, b, ("C:\\out\\行程规划书_x.md", "C:\\out\\行程规划书_x.html"),
                              pdf_pending=True)
    assert out.startswith("# 🌏")
    assert "2 天" in out and "门票预估" in out and "线路：" in out
    assert "餐饮预估" not in out and "餐饮¥" not in out
    assert "# 🗺 逐日安排" in out and "**第 1 天**" in out and "**第 2 天**" in out
    assert "**广州塔**（广州）｜门票" in out
    assert "午餐" in out and "晚餐" in out and "🏨" in out
    assert "# 💰 门票比价" in out and "广州塔｜¥150/人 · 来源：本地宝" in out
    assert "美团 https://m.example/mt" in out and "大众点评 https://m.example/dp" in out
    assert "# 🎫 订票清单" in out and "- 广州塔（需提前预约）" in out
    assert "# ⚠️ 提示" in out and "- 测试提示：周末人多" in out
    assert "行程规划书_x.html" in out and "行程规划书_x.md" in out
    assert "PDF 版：后台生成中" in out
    assert "C:\\out" not in out, "对话文本里不该甩绝对路径"
    assert "|" not in out, "对话只支持轻量 md，不能用 ASCII 竖线表格"
    # PDF 已就绪时列出文件名、不再说后台生成中
    out2 = A._chat_report_text(it, b, ("x.md", "x.html", "x.pdf"), pdf_pending=False)
    assert "PDF 版： x.pdf" in out2 and "后台生成中" not in out2
    # 没有比价块 / 订票清单 / 提示时，不输出空板块
    it2 = plan_route([match_spot("沙面岛")[0]], days=1)
    it2.book_spots, it2.warnings = [], []
    out3 = A._chat_report_text(it2, report.ReportBundle(itinerary=it2), ("x.md",), pdf_pending=True)
    assert "门票比价" not in out3 and "订票清单" not in out3 and "⚠️ 提示" not in out3


def test_tool_export_report_returns_text_book_not_just_paths():
    """tool_export_report 返回对话可读文本版规划书（含比价），文件只留文件名。"""
    import pathlib
    import tempfile

    import gdt.agent as A
    from gdt import report
    from gdt.planner import plan_route

    tmp = pathlib.Path(tempfile.mkdtemp())
    md, htmlp = tmp / "行程规划书_t.md", tmp / "行程规划书_t.html"
    md.write_text("# hi", encoding="utf-8")
    htmlp.write_text("<html></html>", encoding="utf-8")
    orig = (A.cached_weather, A.query_trains, A.spot_images, A.suggest_hotels,
            A.booking.compare_data, report.export_report)
    try:
        A.cached_weather = lambda c, d=None: ""
        A.query_trains = lambda a, b, d=None: ""
        A.spot_images = lambda s, n=1: []
        A.suggest_hotels = lambda *a, **k: ""
        A.booking.compare_data = lambda name, ask="": {
            "spot": name, "price": 150.0, "source": "本地宝（实时搜索·门票价）http://x",
            "checked_at": "12-16 18:00",
            "links": {"meituan": "https://m.example/mt", "ctrip": "https://m.example/ct",
                      "douyin": "https://m.example/dy", "dianping": "https://m.example/dp"}}
        report.export_report = lambda b, with_pdf=True: (md, htmlp)
        it = plan_route([match_spot("广州塔")[0], match_spot("沙面岛")[0]], days=2,
                        start_date="2026-12-19")
        ctx = TripContext()
        ctx.itinerary = it
        out = A.tool_export_report(ctx, with_pdf=False)
        assert "# 🌏 广东行程规划书" in out and "# 🗺 逐日安排" in out
        assert "# 💰 门票比价" in out and "广州塔｜¥150/人" in out
        assert "沙面岛｜" not in out, "免费景点不该进比价板块"
        assert "行程规划书_t.html" in out and "行程规划书_t.md" in out
        assert str(tmp) not in out, "文本里不该出现绝对路径"
        assert "PDF 版：后台生成中" in out
        assert ctx.last_export == (md, htmlp)
    finally:
        (A.cached_weather, A.query_trains, A.spot_images, A.suggest_hotels,
         A.booking.compare_data, report.export_report) = orig


def test_export_api_builds_buttons_from_last_export_not_text():
    """文本版行程书里没有路径/文件名时，/api/export 的 files 仍从 last_export 给出按钮。"""
    import pathlib
    import tempfile
    import threading
    import types

    import webapp
    import gdt.agent as A

    tmp = pathlib.Path(tempfile.mkdtemp())
    md, htmlp = tmp / "行程规划书_b.md", tmp / "行程规划书_b.html"
    md.write_text("# hi", encoding="utf-8")
    htmlp.write_text("<h1>hi</h1>", encoding="utf-8")

    class _Ag:
        lock = threading.RLock()
        ctx = types.SimpleNamespace(bundle=None, last_export=(md, htmlp))

    saved = (webapp._session_agent, webapp._out_dir, A.tool_export_report, A.booking.compare_data)
    try:
        A.booking.compare_data = lambda name, ask="": {"spot": name, "price": None, "source": "",
                                                       "checked_at": "", "links": {}}
        webapp._session_agent = lambda req: _Ag()
        webapp._out_dir = lambda: tmp
        A.tool_export_report = lambda ctx, with_pdf=True: "# 🌏 广东行程规划书\n**2 天**\n纯文本计划书，没有路径"
        req = types.SimpleNamespace(state=types.SimpleNamespace(sid="s" * 12),
                                    cookies={"sid": "s" * 12},
                                    client=types.SimpleNamespace(host="127.0.0.1"))
        res = webapp.api_export(req)
        assert res["text"].startswith("# 🌏 广东行程规划书")
        assert [f["kind"] for f in res["files"]] == ["html", "md"], res["files"]
        assert all(f["url"].startswith("/api/file?path=") for f in res["files"])
        assert res["pdf_job"] == ""      # bundle 为 None 不起后台 PDF
        # 前端导出消息要把文本版行程书按轻量 md 渲染（# 标题 / **加粗** / - 列表 / 裸链接）
        idx = (pathlib.Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(encoding="utf-8")
        assert "linkify(md(j.text))" in idx, "导出消息没走 md()，会满屏 ** 和 #"
    finally:
        (webapp._session_agent, webapp._out_dir, A.tool_export_report,
         A.booking.compare_data) = saved


def test_frontend_stream_throttled_and_checks_status():
    """流式渲染要按帧合并，且先看 HTTP 状态再当 SSE 解析。

    旧代码每个增量都整段重画 innerHTML（长回答几百次重排）；401/500 时把
    JSON 错误体当 SSE 读，最后用户看到一句“undefined”。
    """
    from gdt.config import PROJECT_ROOT
    html = (PROJECT_ROOT / "static" / "index.html").read_text(encoding="utf-8")
    assert "requestAnimationFrame" in html and "cancelAnimationFrame" in html
    assert "if(ev.type==='text'){full+=ev.delta;ok=true;schedule()}" in html, "文本增量应走按帧合并"
    assert "if(!r.ok){" in html and "服务端返回 " in html, "流式接口要先校验状态码"
    assert "d.innerHTML=linkify(md(full));document.getElementById('chatlog').scrollTop=1e9}" not in html, \
        "不该再在增量里直接整段重画"


def test_image_proxy_checks_peer_address():
    """图片代理除了查域名解析，还要核对真正连上的对端 IP。

    白名单校验和实际连接是两次独立的 DNS 解析，恶意域名可以先回公网、再回
    127.0.0.1（DNS 重绑定），把内网接口/云主机元数据借这个代理读出来。
    """
    import webapp

    assert webapp._is_public_ip("8.8.8.8")
    for bad in ("127.0.0.1", "169.254.169.254", "10.0.0.5", "::1", "not-an-ip"):
        assert not webapp._is_public_ip(bad), bad
    assert not webapp._public_image_url("http://127.0.0.1:8000/x.jpg")
    assert not webapp._public_image_url("http://localhost/x.jpg")
    assert not webapp._public_image_url("https://10.0.0.5:8443/x.jpg"), "端口不在白名单"
    assert not webapp._public_image_url("file:///C:/Windows/win.ini")

    class _Sock:
        def getpeername(self):
            return ("127.0.0.1", 80)

    class _Conn:
        sock = _Sock()

    class _Raw:
        _connection = _Conn()

    class _Resp:
        raw = _Raw()

    assert webapp._peer_ip(_Resp()) == "127.0.0.1"
    assert webapp._peer_ip(object()) is None, "取不到对端时不该抛异常"


def test_pdf_worker_serves_all_exports_from_one_thread():
    """浏览器只能待在创建它的线程里：所有导出都要排队进同一个线程。"""
    import pathlib as _p
    import tempfile
    import threading

    from gdt.report import _PdfWorker

    w = _PdfWorker()
    seen: list[int] = []

    def fake_loop():                     # 替掉真浏览器那段，只看排队是否正确
        while True:
            job = w._q.get(timeout=5)
            if job is None:
                return
            seen.append(threading.get_ident())
            job[3]["err"] = ""
            job[3]["done"].set()

    w._loop = fake_loop
    hp = _p.Path(tempfile.gettempdir()) / "x.html"
    outs: list[str] = []
    ts = [threading.Thread(target=lambda: outs.append(w.render(hp, hp.with_suffix(".pdf"))))
          for _ in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(10)
    assert outs == ["", "", ""], outs
    assert len(seen) == 3 and len(set(seen)) == 1, "三次导出必须落在同一个线程"
    w._q.put(None)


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


def test_export_report_names_never_collide():
    """同一秒里两次导出必须落到两个文件，后一个不能盖掉前一个。"""
    import pathlib
    import tempfile
    from datetime import datetime as _dt

    from gdt.config import PROJECT_ROOT  # noqa: F401
    from gdt import report

    out = pathlib.Path(tempfile.mkdtemp())
    old_dir = report.get
    fixed = _dt(2026, 1, 1, 10, 0, 0)

    class _Fixed:
        @staticmethod
        def now():
            return fixed

    orig_dt = report.datetime
    report.get = lambda k: str(out) if k == "OUTPUT_DIR" else old_dir(k)
    report.datetime = _Fixed
    try:
        b = report.ReportBundle(itinerary=plan_route([match_spot("广州塔")[0]],
                                                     start_date="2026-12-12"))
        a1 = report.export_report(b, with_pdf=False)
        a2 = report.export_report(b, with_pdf=False)
    finally:
        report.datetime = orig_dt
        report.get = old_dir
    assert a1[0] != a2[0], "同一秒两次导出拿到了同一个文件名"
    assert all(p.exists() for p in (*a1, *a2))
    assert a2[0].stem.endswith("_1"), a2[0].name


def test_frontend_caches_geometry_and_images_per_session():
    """重画行程卡不该把高德算路和图搜再问一遍。

    实测一次 render 会打 2 个 route_geometry + 每个景点一个 spot_images；
    加景点、改节奏都会整份重画，全问一遍等于白吃配额，还会让虚线路径再闪一次。
    """
    from gdt.config import PROJECT_ROOT
    html = (PROJECT_ROOT / "static" / "index.html").read_text(encoding="utf-8")
    assert "const GEO_CACHE=new Map()" in html and "const IMG_CACHE=new Map()" in html
    assert "const hit=GEO_CACHE.get(qs);" in html and "if(hit){paint(hit);return}" in html
    assert "const hit=IMG_CACHE.get(id);" in html
    assert html.count("fetch('/api/route_geometry") == 1, "算路请求只该在 drawGeo 里发一次"
    assert "window._lastPlan=j" in html, "留下最后一份行程，方便重画与自测"


def test_access_token_auto_generated_and_loopback_exempt():
    """局域网能进来就得有令牌，但本机自己开浏览器不该被拦。"""
    import os
    import pathlib
    import tempfile

    import main as M
    from gdt.config import get

    old = os.environ.pop("ACCESS_TOKEN", None)
    envf = pathlib.Path(tempfile.mkdtemp()) / ".env"
    envf.write_text("LLM_MODEL=glm-4-flash\nACCESS_TOKEN=\n", encoding="utf-8")
    try:
        tok = M._ensure_access_token(env_path=envf)
        assert len(tok) >= 12, tok
        text = envf.read_text(encoding="utf-8")
        assert f"ACCESS_TOKEN={tok}" in text
        assert "ACCESS_TOKEN=\n" not in text, "空的那行必须删掉，否则会盖住新值"
        assert "LLM_MODEL=glm-4-flash" in text, "别的配置不能丢"
        assert get("ACCESS_TOKEN") == tok, "本进程立刻生效"
        assert M._ensure_access_token(env_path=envf) == tok, "重启后应沿用同一个令牌"
        assert envf.read_text(encoding="utf-8").count("ACCESS_TOKEN=") == 1
    finally:
        os.environ.pop("ACCESS_TOKEN", None)
        if old is not None:
            os.environ["ACCESS_TOKEN"] = old

    # 中间件：回环免令牌、局域网要令牌
    import webapp
    import inspect

    src = inspect.getsource(webapp._token_ok)
    assert '"127.0.0.1", "::1"' in src, "本机来源应免令牌"
    assert "compare_digest" in src, "令牌比较要常量时间"


def test_frontend_patches_only_changed_day():
    """加/撤景点只重画那一天，别把地图视野和别的天一起推倒重来。"""
    from gdt.config import PROJECT_ROOT
    html = (PROJECT_ROOT / "static" / "index.html").read_text(encoding="utf-8")
    assert "function patchDay(j,dayNo)" in html
    assert "function drawDay(d,di,bounds)" in html and "function dayCardEl(d,di)" in html
    assert "patchDay(j,day)" in html, "加/撤景点应走局部重画"
    # 全量重画才 fitBounds；局部重画不能动视野
    body = html.split("function patchDay(j,dayNo){")[1].split("\n}")[0]
    assert "fitBounds" not in body, "局部重画不该重新框视野"
    assert "replaceWith(card)" in body and "updateSummary(j)" in body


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


def test_export_hands_back_md_html_before_pdf_finishes():
    """导出不能再同步等 PDF：接口先回 md/html + 任务号，PDF 打完挂到任务里。"""
    import asyncio
    import pathlib
    import tempfile
    import threading
    import time
    import types

    import webapp
    from gdt import agent as A
    from gdt import report

    tmp = pathlib.Path(tempfile.mkdtemp())
    md = tmp / "行程规划书_t.md"
    html = tmp / "行程规划书_t.html"
    md.write_text("# hi", encoding="utf-8")
    html.write_text("<h1>hi</h1>", encoding="utf-8")

    class _Ag:
        lock = threading.RLock()
        ctx = types.SimpleNamespace(bundle=object(), last_export=(md, html))

    def slow_pdf(bundle, html_path=None):
        time.sleep(0.8)                       # 假装浏览器在排版
        p = pathlib.Path(html_path).with_suffix(".pdf")
        p.write_bytes(b"%PDF-1.4")
        return p

    saved = (webapp._session_agent, webapp._out_dir, webapp._EXPORT_JOBS,
             A.tool_export_report, report.export_pdf)
    try:
        webapp._session_agent = lambda req: _Ag()
        webapp._out_dir = lambda: tmp
        webapp._EXPORT_JOBS = webapp.OrderedDict()
        A.tool_export_report = lambda ctx, with_pdf=True: (
            f"✅ 已导出：\n- Markdown：{md}\n- 网页版：{html}\n")
        report.export_pdf = slow_pdf

        # .env 配了 ACCESS_TOKEN 后鉴权会读 request.client，假请求得带上本机回环
        req = types.SimpleNamespace(state=types.SimpleNamespace(sid="s" * 12),
                                    cookies={"sid": "s" * 12},
                                    client=types.SimpleNamespace(host="127.0.0.1"))
        t0 = time.time()
        res = webapp.api_export(req)
        dt = time.time() - t0
        assert dt < 0.5, f"导出接口还在等 PDF：{dt:.2f}s"
        assert [f["kind"] for f in res["files"]] == ["html", "md"], res["files"]
        job = webapp._EXPORT_JOBS[res["pdf_job"]]
        assert job["done"] is False and not job["files"], "PDF 不该已经好了"

        deadline = time.time() + 5
        while not job["done"] and time.time() < deadline:
            time.sleep(0.05)
        assert job["done"] and job["files"][0]["kind"] == "pdf", job

        # 长连接：后台好了就吐一条 data，前端不用刷新
        resp = webapp.api_export_pdf(req, job=res["pdf_job"])

        async def drain():
            out = []
            async for chunk in resp.body_iterator:
                out.append(chunk)
            return out

        chunks = asyncio.run(drain())
        data = [c for c in chunks if str(c).startswith("data:")]
        assert data and '"type": "pdf"' in data[-1].replace("'type'", '"type"'), data

        # 别的会话拿任务号来要：不给
        other = types.SimpleNamespace(state=types.SimpleNamespace(sid="o" * 12),
                                      cookies={"sid": "o" * 12},
                                      client=types.SimpleNamespace(host="127.0.0.1"))
        assert webapp.api_export_pdf(other, job=res["pdf_job"]).status_code == 404
    finally:
        (webapp._session_agent, webapp._out_dir, webapp._EXPORT_JOBS,
         A.tool_export_report, report.export_pdf) = saved


def test_export_and_download_enforce_token_like_middleware():
    """中间件漏了也还有第二道：导出/PDF 推送/下载都按同一口径拦令牌。"""
    import os
    import types

    import webapp

    old = os.environ.get("ACCESS_TOKEN")
    os.environ["ACCESS_TOKEN"] = "tok-xyz789"

    def req(host, hdr=None, qs=None, sid="s" * 12):
        return types.SimpleNamespace(
            client=types.SimpleNamespace(host=host), headers=hdr or {},
            query_params=qs or {}, state=types.SimpleNamespace(sid=sid),
            cookies={"sid": sid})

    try:
        lan = req("192.168.1.23")
        assert webapp._token_ok(req("127.0.0.1")) is True, "本机不该被拦"
        assert webapp._token_ok(lan) is False
        assert webapp._token_ok(req("192.168.1.23", {"Authorization": "Bearer tok-xyz789"}))
        assert webapp._token_ok(req("192.168.1.23", qs={"token": "tok-xyz789"}))
        assert webapp._token_ok(req("192.168.1.23", {"Authorization": "Bearer tok-xyz78"})) is False
        assert webapp.api_export(lan).status_code == 401
        assert webapp.api_file(lan, path="x.md").status_code == 401
        assert webapp.api_export_pdf(lan, job="abc").status_code == 401
    finally:
        if old is None:
            os.environ.pop("ACCESS_TOKEN", None)
        else:
            os.environ["ACCESS_TOKEN"] = old


def test_kb_title_must_name_the_spot():
    """标题得点得出这个景点，词典/读音页不算；别的景点也不算。"""
    from gdt.rag_kb import _host_skip, title_matches_spot

    assert title_matches_spot("广东韶关丹霞山登山路线推荐- 广州本地宝", "丹霞山")
    assert title_matches_spot("肇庆七星岩一日游攻略 - 简书", "七星岩")
    assert not title_matches_spot("丹霞山的意思_丹霞山的解释_汉语词典", "丹霞山")
    assert not title_matches_spot("鼎湖山游玩攻略", "七星岩")
    assert not title_matches_spot("", "七星岩")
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


def _load_kb_eval():
    """scripts/kb_eval.py 不在包内，按文件路径加载。"""
    import importlib.util
    import pathlib

    p = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "kb_eval.py"
    spec = importlib.util.spec_from_file_location("kb_eval", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def _load_e2e():
    """scripts/e2e_eval.py 不在包内，按文件路径加载。"""
    import importlib.util
    import pathlib

    p = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "e2e_eval.py"
    spec = importlib.util.spec_from_file_location("e2e_eval", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeChunk:
    def __init__(self, text, spot="陈家祠", title="陈家祠开放时间", url="https://k.sina.com.cn/a"):
        self.text, self.spot, self.title, self.url = text, spot, title, url
        self.platform, self.score = "新浪", 1.0


class _FakeLLM:
    """available 可选、回答或异常可控，用来把生成段的三种状态都走一遍。"""

    model = "fake"

    def __init__(self, answer="", exc=None, available=True):
        self.answer, self.exc, self.available = answer, exc, available
        self.seen: list[dict] = []

    def chat(self, messages, **kw):
        self.seen.append({"messages": messages, **kw})
        if self.exc:
            raise self.exc
        return {"content": self.answer}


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


def test_frontend_asks_origin_and_offers_entry():
    """前端欢迎语/示例/快捷按钮都要体现从哪出发与人群入口。"""
    from pathlib import Path
    page = (Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(encoding="utf-8")
    assert "从哪出发" in page and "广州出发 规划 广州塔 沙面 珠江夜游 2天" in page
    assert "亲子游" in page and "情侣游" in page and "同学游" in page
    assert "optchips" in page and "【点选】" in page


# -*- coding: utf-8 -*-
"""测试：人群识别（隐式推断为主 + 显式入口优先）与后续对话修正。"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gdt.agent as A
import gdt.companion as C
import gdt.report as report
import webapp
from gdt.agent import TOOL_SPECS, _dispatch, tool_plan_options


def _offline_agent():
    ag = TripAgent()
    ag.llm = SimpleNamespace(available=False)
    return ag


def _spots(it):
    return [v.spot.name for d in it.days for v in d.visits]


def test_comp_detect_explicit_words():
    assert C.detect_explicit("带孩子和爸妈")[0] == ["elders", "family"]
    assert C.detect_explicit("带娃")[0] == ["family"]
    assert C.detect_explicit("和女朋友一起")[0] == ["couple"]
    assert C.detect_explicit("和室友去毕业旅行")[0] == ["friends"]
    assert C.detect_explicit("带爸妈")[0] == ["elders"]
    assert C.detect_explicit("一个人去")[0] == ["solo"]
    # 否定改口：不跟朋友了 → 只剩亲子
    assert C.detect_explicit("不跟朋友了，带小孩")[0] == ["family"]
    # 景点名“情侣路”不是人群说法
    assert C.detect_explicit("情侣路 怎么玩")[0] == []
    assert C.detect_explicit("规划 情侣路 欢乐港湾 1天")[0] == []


def test_comp_infer_from_spots_and_tags():
    def names(*ns):
        return [match_spot(n)[0] for n in ns]

    f = C.infer(names("长隆野生动物世界", "珠海长隆海洋王国"))
    assert f["mode"] == "inferred" and f["primary"] == "family" and f["confidence"] >= 0.9
    assert any("长隆野生动物世界" in e for e in f["members"][0]["evidence"])
    c = C.infer(names("情侣路", "欢乐港湾"))
    assert c["primary"] == "couple" and c["confidence"] >= 0.9
    fr = C.infer(names("长隆欢乐世界"))
    assert fr["primary"] == "friends"
    e = C.infer(names("清晖园", "沙湾古镇"))
    assert e["primary"] == "elders" and 0.3 <= e["confidence"] <= 0.9
    # 复合画像：亲子 + 带老人
    comp = C.infer(names("长隆野生动物世界", "清晖园", "沙湾古镇"))
    assert comp["primary"] == "family" and len(comp["members"]) == 2
    assert "elders" in [m["key"] for m in comp["members"]]
    # 只有玩法标签也能推断
    assert C.infer([], extra_text="亲子乐园 动物园")["primary"] == "family"
    assert C.infer([], extra_text="夜景 摩天轮 海滨")["primary"] == "couple"
    assert C.infer([], extra_text="滑雪 漂流 刺激")["primary"] == "friends"
    # 没线索不硬贴标签
    assert C.infer(names("陈家祠"))["mode"] in ("none", "inferred")


def test_comp_inferred_adjusts_itinerary_and_books():
    ag = _offline_agent()
    out = ag.handle("广州出发 规划 长隆野生动物世界 珠海长隆海洋王国 2天")
    it = ag.ctx.itinerary
    assert it and it.companion == "family" and it.companion_info["mode"] == "inferred"
    assert "已按亲子出行调整" in out and "推断" in out and "置信度" in out
    assert it.pace == "relaxed", it.pace
    assert any("💡" in w for w in it.warnings)
    assert "已按亲子出行调整" in format_itinerary(it)
    md = report.build_markdown(report.ReportBundle(it))
    html = report.build_html(report.ReportBundle(it))
    assert "已按亲子出行调整" in md and "已按亲子出行调整" in html
    assert any("儿童" in x for x in report.packing_list(it))
    # 情侣：标准节奏 + 夜景/观景提示，跟亲子明显不同
    ag2 = _offline_agent()
    ag2.handle("广州出发 规划 情侣路 欢乐港湾 2天")
    it2 = ag2.ctx.itinerary
    assert it2.companion == "couple" and it2.pace == "standard"
    assert any("夜景" in w for w in it2.warnings)
    assert it2.companion_note != it.companion_note


def test_comp_explicit_beats_inference():
    ag = _offline_agent()
    ag.handle("广州出发 情侣游 规划 长隆野生动物世界 1天")
    it = ag.ctx.itinerary
    assert it.companion == "couple" and it.companion_info["mode"] == "explicit"
    assert "你明确说的" in it.companion_note
    # 规划里点名的“情侣路”不应被当成说“情侣”
    ag2 = _offline_agent()
    ag2.handle("广州出发 规划 情侣路 欢乐港湾 1天")
    assert ag2.ctx.itinerary.companion == "couple"
    assert ag2.ctx.itinerary.companion_info["mode"] == "inferred"


def test_comp_inferred_profile_follows_add_remove_spots():
    ag = _offline_agent()
    ag.handle("广州出发 规划 长隆欢乐世界 长隆野生动物世界 2天")
    it = ag.ctx.itinerary
    assert it.companion in ("friends", "family")
    mode0 = it.companion_info["mode"]
    assert mode0 == "inferred"
    ag.handle("把长隆欢乐世界撤掉")
    it = ag.ctx.itinerary
    assert it.companion == "family" and it.companion_info["mode"] == "inferred"
    # 加情侣路 → 复合画像（亲子 + 情侣），主画像仍是亲子
    ag.handle("加上情侣路")
    it = ag.ctx.itinerary
    assert it.companion == "family" and len(it.companion_info["members"]) == 2
    # 撤掉动物世界只剩情侣路 → 重算为情侣
    ag.handle("把长隆野生动物世界撤掉")
    it = ag.ctx.itinerary
    assert it.companion == "couple", (it.companion, _spots(it))
    assert "已按情侣出行调整" in it.companion_note


def test_comp_switch_group_rewrites_and_clears_old():
    ag = _offline_agent()
    ag.handle("广州出发 同学游 规划 长隆欢乐世界 广州塔 1天")
    it = ag.ctx.itinerary
    assert it.companion == "friends" and it.companion_info["mode"] == "explicit"
    old_note = it.companion_note
    reply = ag.handle("其实有人带娃")
    it = ag.ctx.itinerary
    assert it.companion == "family" and it.companion_info["mode"] == "explicit"
    assert "长隆欢乐世界" not in _spots(it) and "长隆野生动物世界" in _spots(it)
    assert it.pace == "relaxed"
    assert "已按亲子出行重排：" in reply and "去掉长隆欢乐世界" in reply
    assert "）：" not in reply.split("重排：", 1)[1].split("；", 1)[0]
    assert "同学朋友" not in it.companion_note and old_note != it.companion_note
    # 旧人群的提示不残留
    assert not any("夜市" in w or "宵夜" in w for w in it.warnings)
    assert any("亲子" in w or "儿童" in w or "推车" in w for w in it.warnings)
    # 再改成情侣：同学/亲子偏好都不残留
    reply2 = ag.handle("改成情侣游")
    it = ag.ctx.itinerary
    assert it.companion == "couple" and "已按情侣出行重排：" in reply2
    assert "亲子" not in it.companion_note and "同学" not in it.companion_note
    assert it.pace == "standard"
    assert format_itinerary(it).count("已按") == 1


def test_comp_pref_tweaks_keep_explicit_group():
    # 不想去主题乐园：换掉长隆欢乐世界，保持同学朋友（别被推断冲掉）
    ag = _offline_agent()
    ag.handle("广州出发 同学游 规划 长隆欢乐世界 广州塔 1天")
    r = ag.handle("不想去主题乐园")
    it = ag.ctx.itinerary
    assert it.companion == "friends" and it.companion_info["mode"] == "explicit"
    assert "长隆欢乐世界" not in _spots(it) and "避开主题乐园" in r
    assert "已按同学朋友出行重排：" in r
    # 多安排夜景：换进夜游类点位并说改了什么
    ag2 = _offline_agent()
    ag2.handle("广州出发 同学游 规划 陈家祠 沙面岛 1天")
    r2 = ag2.handle("多安排夜景")
    it2 = ag2.ctx.itinerary
    assert it2.companion == "friends"
    assert "多安排夜景" in r2 and "换成" in r2
    assert "陈家祠" not in _spots(it2)
    # 预算省点：付费景点换成免费同契合景点
    ag3 = _offline_agent()
    ag3.handle("广州出发 同学游 规划 长隆欢乐世界 1天")
    r3 = ag3.handle("预算再省点")
    it3 = ag3.ctx.itinerary
    assert "长隆欢乐世界" not in _spots(it3) and "免费" in r3 and "预算" in r3 or "省预算" in r3
    assert it3.ticket_total == 0 and it3.companion == "friends"
    # 老人腿脚不好别爬台阶：去掉白云山，保留显式带老人
    ag4 = _offline_agent()
    ag4.handle("广州出发 带爸妈 规划 陈家祠 沙湾古镇 1天")
    ag4.handle("把白云山加到第1天")
    r4 = ag4.handle("老人腿脚不好别爬台阶")
    it4 = ag4.ctx.itinerary
    assert it4.companion == "elders" and it4.companion_info["mode"] == "explicit"
    assert "白云山" not in _spots(it4) and "已按带老人出行重排：" in r4
    assert "爬" in r4


def test_comp_llm_path_tools_and_dispatch():
    names = [s["function"]["name"] for s in TOOL_SPECS]
    assert "set_companion" in names
    pt = next(s for s in TOOL_SPECS if s["function"]["name"] == "plan_trip")
    assert "companion" in pt["function"]["parameters"]["properties"]
    ctx = A.TripContext()
    out = _dispatch(ctx, "plan_trip", {"spots": "长隆欢乐世界 广州塔", "days": 1,
                                       "origin": "广州", "companion": "同学出游"})
    assert ctx.itinerary.companion == "friends" and "已按同学朋友出行调整" in out
    assert "你明确说的" in ctx.itinerary.companion_note
    out2 = _dispatch(ctx, "set_companion", {"text": "这次带爸妈", "companion": "带爸妈"})
    assert ctx.itinerary.companion == "elders" and "已按带老人出行重排：" in out2
    out3 = _dispatch(ctx, "set_companion", {"prefer": "", "avoid": "主题乐园", "text": "不想去主题乐园"})
    assert "避开主题乐园" in out3
    # 标签推断路径：只给玩法标签也能推
    ctx2 = A.TripContext()
    o = tool_plan_options(ctx2, "三水区", tags="漂流 爬山 刺激")
    assert ctx2.companion == "friends" and "已按同学朋友出行调整" in o
    # 显式参数优先于标签推断
    ctx3 = A.TripContext()
    o3 = tool_plan_options(ctx3, "三水区", tags="漂流 爬山", companion_arg="亲子游")
    assert ctx3.companion == "family" and "你明确说的" in o3


def test_comp_direct_does_not_hijack_other_branches():
    ag = _offline_agent()
    assert ag._direct_companion("广州塔 门票 多少钱") is None
    assert ag._direct_companion("带娃去长隆野生动物世界适合吗") is None
    assert ag._direct_companion("长隆野生动物世界怎么样") is None
    # 无行程时纯陈述只记下，不报错
    ag2 = _offline_agent()
    msg = ag2.handle("这次带娃")
    assert "已记下" in msg and ag2.ctx.companion == "family" and ag2.ctx.companion_explicit
    # 记下后再规划直接生效
    ag2.handle("广州出发 规划 长隆欢乐世界 1天")
    assert ag2.ctx.itinerary.companion == "family"
    assert "长隆欢乐世界" not in _spots(ag2.ctx.itinerary)


def test_comp_webapp_payload_roundtrip():
    ag = _offline_agent()
    ag.handle("广州出发 规划 长隆野生动物世界 珠海长隆海洋王国 2天")
    it = ag.ctx.itinerary
    d = webapp._itinerary_payload(it)
    assert d["companion"] == "family" and d["companion_note"] == it.companion_note
    assert d["companion_info"] and d["companion_info"]["mode"] == "inferred"
    it2 = webapp._itinerary_from_payload(d)
    assert it2.companion == "family" and it2.companion_info["mode"] == "inferred"
    assert "已按亲子出行调整" in it2.companion_note
    assert it2.pace == it.pace



# -*- coding: utf-8 -*-
"""聊天内完整导出 + 比价链接保留 + 导出并发优化。"""
import pathlib
import threading
import time
import types

import gdt.booking as B


def _fake_export_env(tmp):
    """替身导出：写一份 md/html 到 tmp，返回固定文本（含完整 URL）。"""
    md = tmp / "行程规划书_x.md"
    htmlp = tmp / "行程规划书_x.html"
    md.write_text("# hi", encoding="utf-8")
    htmlp.write_text("<h1>hi</h1>", encoding="utf-8")
    full = ("# 🌏 广东行程规划书\n**2 天 · 2 个景点**\n"
            "# 💰 门票比价（实时联网参考）\n"
            "- 广州塔｜¥150（本地宝）｜携程 https://you.ctrip.com/tickets/107540.html ｜美团 https://i.meituan.com/x\n"
            "本地路径 C:\\Users\\a\\output\\行程规划书_x.html")
    return (md, htmlp), full


def test_chat_export_rule_mode_returns_full_text_with_files():
    """规则模式：说“导出”直接回完整文本行程书，并带 files/pdf_job。"""
    import tempfile
    tmp = pathlib.Path(tempfile.mkdtemp())
    saved = (A.tool_export_report, B.compare_data, report.export_report,
             webapp._session_agent, webapp._out_dir, B.resolve_direct_links)
    try:
        B.compare_data = lambda name, ask="": {"spot": name, "price": None, "source": "",
                                              "checked_at": "", "links": {}}
        B.resolve_direct_links = lambda name: {}
        # 用真实 tool_export_report（只替身 report.export_report 不落盘），验证完整文本来自 _chat_report_text
        def fake_export(bundle, with_pdf=True):
            md = tmp / "行程规划书_r.md"
            htmlp = tmp / "行程规划书_r.html"
            md.write_text("# hi", encoding="utf-8")
            htmlp.write_text("<h1>hi</h1>", encoding="utf-8")
            return (md, htmlp)
        report.export_report = fake_export

        ag = TripAgent()
        ag.llm = SimpleNamespace(available=False)
        ag.ctx.defer_pdf = True
        ag.ctx.origin_city = "广州"
        tool_plan_trip(ag.ctx, "广州塔 沙面岛 陈家祠", 2, origin="广州")
        # 直接走真实工具把前面规划时可能残留的缓存清掉
        ag.ctx.bundle = None
        calls = {"llm": 0}

        class _LLM:
            available = True

            def chat(self, *a, **k):
                calls["llm"] += 1
                return {"content": "摘要：这是 258 字的压缩版"}

        ag.llm = _LLM()

        class _Req:
            state = SimpleNamespace(sid="s" * 12)
            cookies = {"sid": "s" * 12}

        webapp._session_agent = lambda req: ag
        webapp._out_dir = lambda: tmp
        res = webapp.api_chat(webapp.ChatReq(text="导出"), _Req())
        assert calls["llm"] == 0, "导出不该绕模型，否则会被压缩成摘要"
        assert res["reply"].startswith("# 🌏 广东行程规划书"), res["reply"][:60]
        assert "逐日安排" in res["reply"] and "门票比价" in res["reply"]
        assert "已导出文件" in res["reply"]
        assert [f["kind"] for f in res.get("files", [])] == ["html", "md"], res.get("files")
        assert all(f["url"].startswith("/api/file?path=") for f in res["files"])
        assert res.get("pdf_job"), "md/html 已出，PDF 应丢后台生成"
        # 直接调 agent.handle（规则模式）同样返回完整文本
        ag2 = TripAgent()
        ag2.llm = SimpleNamespace(available=False)
        ag2.ctx.origin_city = "广州"
        tool_plan_trip(ag2.ctx, "广州塔 陈家祠", 1, origin="广州")
        out = ag2.handle("出计划书")
        assert out.startswith("# 🌏 广东行程规划书") and "逐日安排" in out
    finally:
        (A.tool_export_report, B.compare_data, report.export_report,
         webapp._session_agent, webapp._out_dir, B.resolve_direct_links) = saved


def test_chat_export_stream_emits_files_event():
    """流式：说“导出”输出完整文本 + 末尾 files 事件（带 pdf_job）。"""
    import json
    import tempfile
    tmp = pathlib.Path(tempfile.mkdtemp())
    saved = (B.compare_data, report.export_report, webapp._session_agent,
             webapp._out_dir, B.resolve_direct_links)
    try:
        B.compare_data = lambda name, ask="": {"spot": name, "price": None, "source": "",
                                              "checked_at": "", "links": {}}
        B.resolve_direct_links = lambda name: {}

        def fake_export(bundle, with_pdf=True):
            md = tmp / "行程规划书_s.md"
            htmlp = tmp / "行程规划书_s.html"
            md.write_text("# hi", encoding="utf-8")
            htmlp.write_text("<h1>hi</h1>", encoding="utf-8")
            return (md, htmlp)
        report.export_report = fake_export
        ag = TripAgent()
        ag.llm = SimpleNamespace(available=False)
        ag.ctx.defer_pdf = True
        ag.ctx.origin_city = "广州"
        tool_plan_trip(ag.ctx, "广州塔 陈家祠", 1, origin="广州")
        ag.ctx.bundle = None
        webapp._session_agent = lambda req: ag
        webapp._out_dir = lambda: tmp

        class _Req:
            state = SimpleNamespace(sid="s" * 12)
            cookies = {"sid": "s" * 12}

        resp = webapp.api_chat_stream(webapp.ChatReq(text="导出行程书"), _Req())
        import asyncio

        async def _collect(it):
            out = []
            async for part in it:
                out.append(part.decode("utf-8") if isinstance(part, bytes) else part)
            return out
        chunks = asyncio.run(_collect(resp.body_iterator))
        events = []
        for ln in "".join(chunks).splitlines():
            if ln.startswith("data:"):
                events.append(json.loads(ln[5:].strip()))
        text = "".join(e.get("delta", "") for e in events if e.get("type") == "text")
        assert text.startswith("# 🌏 广东行程规划书") and "逐日安排" in text
        fe = [e for e in events if e.get("type") == "files"]
        assert len(fe) == 1, events[-3:]
        assert [f["kind"] for f in fe[0]["files"]] == ["html", "md"]
        assert fe[0].get("pdf_job")
        idx = (pathlib.Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(encoding="utf-8")
        assert "ev.type==='files'" in idx and "fileBtns(filesEv.files)" in idx
        assert "if(j.files&&j.files.length)d.insertAdjacentHTML('beforeend',fileBtns(j.files))" in idx
    finally:
        (B.compare_data, report.export_report, webapp._session_agent,
         webapp._out_dir, B.resolve_direct_links) = saved


def test_chat_export_llm_tool_call_not_summarized():
    """LLM 自己调 export_report 时也直接返回完整行程书，不再让模型二次压缩。"""
    ag = TripAgent()
    ag.ctx.origin_city = "广州"
    orig = (B.compare_data, report.export_report, B.resolve_direct_links, A.tool_export_report)
    saved = orig
    try:
        B.compare_data = lambda name, ask="": {"spot": name, "price": None, "source": "",
                                              "checked_at": "", "links": {}}
        B.resolve_direct_links = lambda name: {}
        report.export_report = lambda b, with_pdf=True: ("a.md", "a.html", None)
        A.tool_export_report = lambda ctx, with_pdf=True: "# 🌏 广东行程规划书\n**1 天**\n# 🗺 逐日安排\n- 广州塔"
        tool_plan_trip(ag.ctx, "广州塔", 1, origin="广州")
        n = {"chat": 0}

        class _LLM:
            available = True

            def chat(self, messages, **kw):
                n["chat"] += 1
                return {"role": "assistant", "content": "",
                        "tool_calls": [{"id": "t1", "type": "function",
                                        "function": {"name": "export_report", "arguments": "{}"}}]}

            def chat_stream(self, messages, **kw):
                yield ("tool_calls", [{"id": "t1", "name": "export_report", "args": "{}"}])
                yield ("final", "")

        ag.llm = _LLM()
        out = ag._llm_turn("帮我整理一下")
        assert out.startswith("# 🌏 广东行程规划书") and "逐日安排" in out
        assert n["chat"] == 1, "工具已给出成品，不该再进模型被压缩"
        ag2 = TripAgent()
        ag2.ctx.origin_city = "广州"
        ag2.ctx.defer_pdf = True
        tool_plan_trip(ag2.ctx, "广州塔", 1, origin="广州")
        ag2.llm = _LLM()
        evs = list(ag2._handle_stream("把刚才这些写出来"))
        text = "".join(p for k, p in evs if k == "text")
        assert text.startswith("# 🌏 广东行程规划书") and "逐日安排" in text, text[:80]
    finally:
        (B.compare_data, report.export_report, B.resolve_direct_links, A.tool_export_report) = saved


def test_export_strip_local_paths_keeps_urls():
    """本地路径只留文件名，http(s):// 链接（携程/美团比价）一个字符都不动。"""
    raw = ("- 广州塔｜¥150（本地宝）｜携程 https://you.ctrip.com/tickets/107540.html ｜"
           "大众点评 https://www.dianping.com/shop/123?utm=x.html\n"
           "网页版： C:\\Users\\62402\\Desktop\\gd-travel-agent\\output\\行程规划书_20261216.html\n"
           "PDF版：/Users/me/output/行程规划书_20261216.pdf\n"
           "裸文件名 行程规划书_20261216.md")
    out = webapp._strip_local_paths(raw)
    assert "https://you.ctrip.com/tickets/107540.html" in out
    assert "https://www.dianping.com/shop/123?utm=x.html" in out
    assert "https:/107540" not in out and "https:/you" not in out
    assert out.count("https://") == 2
    assert "C:\\Users" not in out and "/Users/me" not in out
    assert out.count("行程规划书_20261216.html") == 1
    assert "行程规划书_20261216.pdf" in out and "行程规划书_20261216.md" in out


def test_export_api_text_keeps_compare_link_intact():
    """/api/export 返回文本里的携程比价链接保持完整（旧 re.sub 会剥成 https:/107540.html）。"""
    import tempfile
    tmp = pathlib.Path(tempfile.mkdtemp())
    md, htmlp = tmp / "行程规划书_c.md", tmp / "行程规划书_c.html"
    md.write_text("# hi", encoding="utf-8")
    htmlp.write_text("<h1>hi</h1>", encoding="utf-8")
    link = "https://you.ctrip.com/tickets/107540.html"
    text = (f"# 🌏 广东行程规划书\n**2 天**\n- 广州塔｜¥150（本地宝）｜携程 {link}\n"
            "网页版： C:\\Users\\62402\\Desktop\\gd-travel-agent\\output\\行程规划书_c.html")

    class _Ag:
        lock = threading.RLock()
        ctx = SimpleNamespace(bundle=None, last_export=(md, htmlp))

    saved = (webapp._session_agent, webapp._out_dir, A.tool_export_report)
    try:
        webapp._session_agent = lambda req: _Ag()
        webapp._out_dir = lambda: tmp
        A.tool_export_report = lambda ctx, with_pdf=True: text
        req = types.SimpleNamespace(state=types.SimpleNamespace(sid="s" * 12),
                                    cookies={"sid": "s" * 12},
                                    client=types.SimpleNamespace(host="127.0.0.1"))
        res = webapp.api_export(req)
        assert link in res["text"], res["text"]
        assert "https:/107540" not in res["text"]
        assert "C:\\Users" not in res["text"]
        assert [f["kind"] for f in res["files"]] == ["html", "md"]
    finally:
        (webapp._session_agent, webapp._out_dir, A.tool_export_report) = saved


def test_export_hotel_cities_parallel_and_llm_timeout():
    """两城过夜住宿并发查，且住宿总结 LLM 有短超时兜底（上游单次 10~18 秒）。"""
    import gdt.hotels as H
    import inspect
    src = inspect.getsource(H._build_hotels)
    assert "timeout=3.5" in src and "retries=0" in src
    ag = TripAgent()
    tool_plan_trip(ag.ctx, "广州塔 广州白云山 潮州古城 广济桥", 2, origin="广州")
    ag.ctx.bundle = None
    seen = []
    lock = threading.Lock()

    def fake_hotel(city, scope="", **kw):
        with lock:
            seen.append((city, time.time()))
        time.sleep(0.45)
        return f"🏨 {city} 住宿建议"

    saved = (A.suggest_hotels, A.cached_weather, A.query_trains, A.spot_images, B.compare_data,
             report.export_report, report.export_pdf, A.overnight_cities)
    try:
        A.overnight_cities = lambda it: ["广州", "潮州"]
        A.suggest_hotels = fake_hotel
        A.cached_weather = lambda c, d: "晴"
        A.query_trains = lambda a, b, d=None: "无车次数据"
        A.spot_images = lambda s, n=1: []
        B.compare_data = lambda name, ask="": {"spot": name, "price": None, "source": "",
                                              "checked_at": "", "links": {}}
        written = []
        report.export_report = lambda b, with_pdf=False: (
            written.append(1) or ('/tmp/a.md', '/tmp/a.html'))
        # 还原 report 以免影响别的测试
        t = time.time()
        A.tool_export_report(ag.ctx, with_pdf=False)
        elapsed = time.time() - t
        assert len(seen) == 2, seen
        assert elapsed < 0.85, f"两城住宿应并发（串行要 0.9s+），实际 {elapsed:.2f}s"
    finally:
        (A.suggest_hotels, A.cached_weather, A.query_trains, A.spot_images, B.compare_data,
         report.export_report, report.export_pdf, A.overnight_cities) = saved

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


def test_city_days_direct_plan_chaozhou_elders():
    """城市+天数且未点名景点：规则直通排行程，不走 LLM，只出目的地城市景点。"""
    from types import SimpleNamespace
    import gdt.agent as A

    q = ("下周末从广州出发，带爸妈去潮州玩两天，不想爬山、不想太赶，"
         "预算别太高，帮我排个行程")
    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=True)
    called = {"llm": 0}

    def no_llm(*a, **k):
        called["llm"] += 1
        raise AssertionError("城市+天数应规则直通，不该调用 LLM")

    ag._llm_turn = no_llm
    evs = list(ag._handle_stream(q))
    txt = "".join(p for k, p in evs if k == "text")
    it = ag.ctx.itinerary
    assert called["llm"] == 0
    assert any(k == "plan" for k, _ in evs), "直通排完要推 plan 事件"
    assert evs[0][0] == "status" and "规则直通" in evs[0][1], evs[:3]
    assert "规划 2 天行程" in txt and "从 广州 出发" in txt, txt[:120]
    assert "惠州西湖" not in txt and "凤凰山天池" not in txt, txt
    assert it and it.origin_city == "广州" and it.companion == "elders"
    assert it.pace == "relaxed", it.pace
    assert ag.ctx.companion_prefs.get("save_money") is True
    names = [v.spot.name for d in it.days for v in d.visits]
    assert names and all(v.spot.city == "潮州" for d in it.days for v in d.visits), names
    assert "潮州古城" in names and "广济桥" in names, names


def test_city_days_direct_plan_couple_guangzhou_and_family_foshan():
    """情侣广州两天、带娃佛山一天都走同一条确定性直通链路，目的地城市不串。"""
    from types import SimpleNamespace
    import gdt.agent as A

    for q, origin, city, comp in [
        ("从深圳出发，情侣广州两天", "深圳", "广州", "couple"),
        ("从广州出发，带娃佛山一天", "广州", "佛山", "family"),
    ]:
        ag = A.TripAgent()
        ag.llm = SimpleNamespace(available=True)
        ag._llm_turn = lambda *a, **k: (_ for _ in ()).throw(AssertionError("不该调 LLM"))
        evs = list(ag._handle_stream(q))
        txt = "".join(p for k, p in evs if k == "text")
        it = ag.ctx.itinerary
        assert it and any(k == "plan" for k, _ in evs), (q, evs)
        assert it.origin_city == origin and it.companion == comp, (q, it.origin_city, it.companion)
        cities = {v.spot.city for d in it.days for v in d.visits}
        assert cities == {city}, (q, cities, txt[:100])
        assert f"从 {origin} 出发" in txt, txt[:120]


def test_city_days_without_origin_asks_then_resolves_pending():
    """只给城市+天数、没给起点时仍先问起点，回答后按已选景点直接排。"""
    from types import SimpleNamespace
    import gdt.agent as A

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=True)
    ag._llm_turn = lambda *a, **k: (_ for _ in ()).throw(AssertionError("不该调 LLM"))
    out = ag.handle("情侣广州两天")
    assert "从哪个城市出发" in out and ag.ctx.itinerary is None, out[:100]
    assert ag.ctx.pending_plan and ag.ctx.pending_plan["days"] == 2
    out2 = ag.handle("深圳出发")
    it = ag.ctx.itinerary
    assert it and it.origin_city == "深圳" and it.companion == "couple", (out2[:80], it)
    assert all(v.spot.city == "广州" for d in it.days for v in d.visits)
    assert ag.ctx.pending_plan is None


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


def test_frontend_has_collapsed_thinking_and_status_heartbeat_ui():
    """前端能消费 thinking 事件并折叠显示，状态行不丢思考块。"""
    from pathlib import Path
    html = (Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(encoding="utf-8")
    assert "ev.type==='thinking'" in html and "<details class=\"think-box\"" in html
    assert "renderReply(full)+thinkBox()" in html
    assert "if(ev.type==='text'){full+=ev.delta;ok=true;schedule()}" in html


def test_origin_pick_offline_landmarks_districts_and_spots():
    """出发地离线解析：高校/简称、区县、机场、景点，且不依赖外网。"""
    import gdt.agent as A

    orig = A.geocode_city
    A.geocode_city = lambda *a, **k: (_ for _ in ()).throw(AssertionError("离线命中不该走地理编码"))
    try:
        cases = {
            "华南农业大学出发": "广州",
            "从华农出发": "广州",
            "我在华南农业大学出发": "广州",
            "广州市天河区华南农业大学出发": "广州",
            "天河区出发": "广州",
            "天河出发": "广州",
            "南方科技大学出发": "深圳",
            "白云机场出发": "广州",
            "潮汕站出发": "潮州",
            "广州塔出发": "广州",
            "中山大学出发": "广州",   # 不能被“中山”误判成中山市
            "大学城出发": "广州",
            "南山出发": "深圳",
        }
        for text, want in cases.items():
            got = A._origin_pick(text)
            assert got == (want, False), (text, got, want)
        # 原有显式城市出发 / 城市名 / 就在当地行为不变
        assert A._origin_pick("广州出发") == ("广州", False)
        assert A._origin_pick("从佛山出发") == ("佛山", False)
        assert A._origin_pick("中山") == ("中山", False)
        assert A._origin_pick("就在当地") == ("", True)
    finally:
        A.geocode_city = orig


def test_origin_pick_geocode_fallback_caches_and_cleans_address():
    """离线认不出的陌生地址走高德地理编码；只认省内，结果入缓存，第二次不联网。"""
    import tempfile
    import gdt.agent as A
    import gdt.geo as G

    tmp = Path(tempfile.mkdtemp()) / "amap_geocode.json"
    calls = []

    class Resp:
        def json(self):
            return {"status": "1", "geocodes": [
                {"city": "广州市", "province": "广东省", "district": "天河区"}]}

    orig = (G.requests.get, G.AMAP_CACHE, G.get)
    try:
        G.AMAP_CACHE = tmp
        G.get = lambda key, default="": "fake-key"

        def fake_get(url, params=None, timeout=None, **kw):
            calls.append((url, dict(params or {}), timeout))
            return Resp()

        G.requests.get = fake_get
        assert A._origin_pick("广东金融学院出发") == ("广州", False)
        assert len(calls) == 1, calls
        url, params, timeout = calls[0]
        assert url.endswith("/v3/geocode/geo") and params["address"] == "广东金融学院", calls[0]
        assert timeout is not None and 1.5 <= timeout <= 2.0, timeout
        assert params["key"] == "fake-key"
        raw = tmp.read_text(encoding="utf-8")
        assert "geocode:广东金融学院出发" in raw and "广州" in raw, raw
        # 第二次命中缓存，不再联网
        assert A._origin_pick("广东金融学院出发") == ("广州", False)
        assert len(calls) == 1, calls
    finally:
        G.requests.get, G.AMAP_CACHE, G.get = orig


def test_origin_pick_geocode_rejects_outside_province_and_quiet_failures():
    """高德返回外省不通过；超时/异常/无 key/空结果安静回落为没认出。"""
    import tempfile
    import gdt.agent as A
    import gdt.geo as G

    class Resp:
        def __init__(self, body):
            self.body = body

        def json(self):
            return self.body

    orig = (G.requests.get, G.AMAP_CACHE, G.get)
    try:
        G.AMAP_CACHE = Path(tempfile.mkdtemp()) / "amap_geocode_ext.json"
        G.get = lambda key, default="": "fake-key"
        G.requests.get = lambda *a, **k: Resp({"status": "1", "geocodes": [
            {"city": "北京市", "province": "北京市", "district": "海淀区"}]})
        assert A._origin_pick("某陌生学院出发") == ("", False)
        assert not G.AMAP_CACHE.exists() or "geocode:某陌生学院出发" not in G.AMAP_CACHE.read_text(encoding="utf-8")

        G.AMAP_CACHE = Path(tempfile.mkdtemp()) / "amap_geocode_empty.json"
        G.requests.get = lambda *a, **k: Resp({"status": "1", "geocodes": []})
        assert A._origin_pick("某陌生学院出发") == ("", False)

        G.AMAP_CACHE = Path(tempfile.mkdtemp()) / "amap_geocode_err.json"

        def _timeout(*a, **k):
            raise TimeoutError("timed out")

        G.requests.get = _timeout
        assert A._origin_pick("某陌生学院出发") == ("", False)

        calls = []
        G.get = lambda key, default="": ""
        G.requests.get = lambda *a, **k: calls.append(1) or Resp({"status": "1", "geocodes": []})
        assert A._origin_pick("某陌生学院出发") == ("", False)
        assert not calls, "无 key 时不该发起请求"
    finally:
        G.requests.get, G.AMAP_CACHE, G.get = orig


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


def test_frontend_map_collapsed_by_default_with_toggle_and_lazy_init():
    """地图默认折叠，小按钮切换，第一次展开才懒创建 Leaflet。"""
    html = (pathlib.Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(encoding="utf-8")
    assert 'id="maptoggle"' in html and "toggleMap()" in html
    assert "🗺 地图" in html
    assert 'id="mapcollapse"' in html and "收起地图" in html
    assert "body:not(.map-open) #map,body:not(.map-open) #splitbar{display:none!important}" in html
    assert "let map=null" in html
    assert "const map=L.map" not in html
    assert "function initMap()" in html and "map=L.map('map'" in html
    assert "MAP_OPEN_KEY='yt_map_open'" in html
    assert "localStorage.getItem(MAP_OPEN_KEY)==='1'" in html
    assert "localStorage.setItem(MAP_OPEN_KEY" in html
    assert "function toggleMap()" in html and "function setMapOpen(" in html
    assert "aria-expanded" in html and "classList.toggle('active'" in html


def test_frontend_mobile_tabs_and_focus_add_auto_expand_map():
    """手机 mtabs 独立控制展开/折叠；定位/加景点先自动展开再定位。"""
    html = (pathlib.Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(encoding="utf-8")
    assert "function setMobileTab(t)" in html
    assert "setMapOpen(!days,{save:false})" in html
    assert "function revealMapForSpot(lat,lng,sid)" in html
    assert "revealMapForSpot(lat,lng,sid)" in html
    assert "revealMapForSpot(added.lat,added.lng,id)" in html
    assert "if(!isMapOpen())return" in html   # splitbar 只在展开时允许拖拽
    assert "if(map)map.invalidateSize()" in html
    assert "window.matchMedia('(max-width:820px)')" in html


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


def test_city_plan_status_asks_origin_not_completed_then_plans():
    """起点补问状态不能写“已完成排程”；真排出行程且 rev 变化才发。"""
    from types import SimpleNamespace
    import gdt.agent as A

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=True)
    ag._llm_turn = lambda *a, **k: (_ for _ in ()).throw(AssertionError("不该调 LLM"))
    evs = list(ag._handle_stream("这周六想和女朋友在广州玩一天，晚上想去江边看看夜景"))
    statuses = [p for k, p in evs if k == "status"]
    txt = "".join(p for k, p in evs if k == "text")
    assert "从哪个城市出发" in txt, txt[:120]
    assert any("⚡ 先确认出发地" in s for s in statuses), statuses
    assert not any("已完成排程" in s for s in statuses), statuses
    assert not any(k == "plan" for k, _ in evs), "补问起点没有新行程，不该推 plan"
    assert ag.ctx.pending_plan and ag.ctx.rev == 0

    # 带起点真正排程：才发“已完成排程”并推 plan
    ag2 = A.TripAgent()
    ag2.llm = SimpleNamespace(available=True)
    ag2._llm_turn = lambda *a, **k: (_ for _ in ()).throw(AssertionError("不该调 LLM"))
    evs2 = list(ag2._handle_stream("从深圳出发，情侣广州两天"))
    statuses2 = [p for k, p in evs2 if k == "status"]
    assert any("⚡ 规则直通：已在目的地城市内完成排程" in s for s in statuses2), statuses2
    assert any(k == "plan" for k, _ in evs2)
    assert ag2.ctx.itinerary and ag2.ctx.rev > 0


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


def test_city_days_couple_guangzhou_one_day_relaxed_two_spots():
    """情侣广州一天+别太赶：只排 2 个点（含明说的珠江夜游），空档留白不再补第 3 个。"""
    from types import SimpleNamespace
    import gdt.agent as A

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    orig = A.geocode_city
    A.geocode_city = lambda *a, **k: (_ for _ in ()).throw(AssertionError("离线地标不该联网"))
    try:
        out = ag.handle("这周六想和女朋友在广州玩一天，别太赶也别太贵，"
                        "晚上想去江边看看夜景，帮我排个行程")
        assert "从哪个城市出发" in out, out[:80]
        out2 = ag.handle("华南农业大学出发")
    finally:
        A.geocode_city = orig
    it = ag.ctx.itinerary
    assert it and len(it.days) == 1, out2[:120]
    visits = it.days[0].visits
    names = [v.spot.name for v in visits]
    assert len(visits) == 2, names
    assert all(v.spot.city == "广州" for v in visits), names
    assert "珠江夜游" in names, names
    # 从容节奏主动留白：不列“可加：xxx”，空档写自由活动/午餐休息/附近歇脚
    assert "可加：" not in out2 and "补点" not in out2, out2
    assert "附近歇脚" in out2 and "自由活动" in out2, out2[-500:]


def test_city_days_no_climb_filters_mountains_and_keeps_supplement():
    """带“不想爬山”的从容版：白云山类仍被过滤，明说的珠江夜游保留，2 个点不补第 3 个。"""
    from types import SimpleNamespace
    import gdt.agent as A

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    ag.handle("这周六想和女朋友在广州玩一天，别太赶，不想爬山，"
              "晚上想去江边看看夜景，帮我排个行程")
    out = ag.handle("广州出发")
    it = ag.ctx.itinerary
    names = _spots(it)
    assert it and len(names) == 2, (out[:120], names)
    assert "白云山" not in names and "帽峰山" not in names and "白水寨风景名胜区" not in names, names
    assert all(v.spot.city == "广州" for d in it.days for v in d.visits), names
    assert "珠江夜游" in names, names
    assert "可加：" not in out, out[-400:]


def test_city_days_elders_one_day_strength_stays_relaxed():
    """带老人：节奏仍从容，不爬山、不去远郊森林公园，补点后一天也不超过 3 个。"""
    from types import SimpleNamespace
    import gdt.agent as A

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    ag.handle("带爸妈在广州玩一天，不想太赶，帮我排个行程")
    ag.handle("广州出发")
    it = ag.ctx.itinerary
    names = _spots(it)
    assert it.companion == "elders" and it.pace == "relaxed", (it.companion, it.pace)
    assert 1 <= len(names) <= 3, names
    assert "白云山" not in names and "流溪河森林公园" not in names, names
    assert all(v.spot.city == "广州" for d in it.days for v in d.visits), names
    assert all(v.leave_min <= 20 * 60 for d in it.days for v in d.visits), \
        [(v.spot.name, v.leave) for d in it.days for v in d.visits]


def test_direct_companion_budget_amount_replans_and_shows_budget_line():
    """带金额的追问：itinerary.budget 落成 400，回复开头和行程书都带预算核查口径。"""
    from types import SimpleNamespace
    import gdt.agent as A
    import gdt.report as report

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    ag.handle("这周六想和女朋友在广州玩一天，别太赶也别太贵，"
              "晚上想去江边看看夜景，帮我排个行程")
    ag.handle("华南农业大学出发")
    before = _spots(ag.ctx.itinerary)
    reply = ag.handle("预算再省一点吧，收费的项目能免就免，帮我压到 400 以内")
    it = ag.ctx.itinerary
    assert it.budget == 400, it.budget
    assert "已按预算 ¥400/人 重排：" in reply, reply[:100]
    assert "预算核查" in reply and "在预算内" in reply, reply[-300:]
    # 不超预算时保留原景点，只在预算核查行注明“在预算内”
    assert _spots(it) == before, (before, _spots(it))
    text = format_itinerary(it)
    assert "预算 ¥400/人" in text and "预计人均" in text, text[:160]
    md = report.build_markdown(report.ReportBundle(it))
    html = report.build_html(report.ReportBundle(it))
    assert "预算 ¥400/人" in md and "预算 ¥400/人" in html


def test_direct_companion_budget_over_limit_suggests_free_alternative():
    """预算不够：输出“超出 ¥X”并保留免费替代建议。"""
    from types import SimpleNamespace
    import gdt.agent as A

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    ag.handle("广州出发 规划 长隆野生动物世界 1天")
    reply = ag.handle("预算压到100以内")
    it = ag.ctx.itinerary
    assert it.budget == 100, it.budget
    assert "已按预算 ¥100/人 重排：" in reply, reply[:100]
    assert "超出 ¥" in reply, reply[-300:]
    assert "省钱方案" in reply and "免费" in reply, reply[-300:]


def test_direct_companion_non_amount_save_money_keeps_budget_zero():
    """“预算再省点”没有金额：只走省预算偏好，不产生数字预算，也不出预算核查行。"""
    from types import SimpleNamespace
    import gdt.agent as A

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    ag.handle("广州出发 同学游 规划 长隆欢乐世界 1天")
    reply = ag.handle("预算再省点")
    it = ag.ctx.itinerary
    assert it.budget == 0, it.budget
    assert "预算核查" not in reply and "预算核查" not in format_itinerary(it)
    assert "长隆欢乐世界" not in _spots(it), _spots(it)


def test_amap_transit_parses_route_and_hits_cache():
    """高德公交响应解析：分钟/换乘/步行/票价/线路摘要正确，落盘后第二次不再联网。"""
    import json
    import gdt.geo as G

    tmp = Path(tempfile.mkdtemp()) / "amap_transit.json"
    calls = []

    class Resp:
        def json(self):
            return {"status": "1", "route": {"transits": [{
                "duration": "2100",
                "walking_distance": "400",
                "cost": "4",
                "segments": [
                    {"bus": {"buslines": [{
                        "name": "地铁3号线(番禺广场--天河客运站)",
                        "departure_stop": {"name": "体育西路"},
                        "arrival_stop": {"name": "广州塔"}}]}},
                    {"bus": {"buslines": [{
                        "name": "公交12路(赤岗--珠江新城)",
                        "departure_stop": {"name": "广州塔"},
                        "arrival_stop": {"name": "珠江新城"}}]}},
                ],
            }]}}

    a = G.GeoPoint("沙面岛", "广州", 23.1099, 113.2398)
    b = G.GeoPoint("广州塔", "广州", 23.1066, 113.3245)
    orig = (G.requests.get, G.AMAP_CACHE, G.get)
    try:
        G.AMAP_CACHE = tmp
        G.get = lambda key, default="": "fake-key"

        def fake_get(url, params=None, timeout=None, **kw):
            calls.append((url, dict(params or {}), timeout))
            return Resp()

        G.requests.get = fake_get
        t = G.amap_transit(a, b, "广州")
        assert t is not None, "应解析出公交方案"
        assert t["minutes"] == 35, t
        assert t["walk_m"] == 400, t
        assert t["cost"] == 4, t
        assert t["transfers"] == 1, t
        assert t["lines"] == ["地铁3号线", "公交12路"], t
        assert "地铁3号线→公交12路" in t["summary"], t
        assert "约35分钟" in t["summary"] and "换乘1次" in t["summary"], t
        assert "步行400米" in t["summary"] and "约¥4" in t["summary"], t
        assert len(calls) == 1
        url, params, timeout = calls[0]
        assert url.endswith("/v3/direction/transit/integrated"), url
        assert params["city"] == "广州" and params["cityd"] == "广州", params
        assert params["strategy"] == 0 or params["strategy"] == "0", params
        assert timeout is not None and 1.5 <= timeout <= 2.0, timeout
        raw = json.loads(tmp.read_text(encoding="utf-8"))
        ck = "transit:23.110,113.240->23.107,113.325"
        assert ck in raw, list(raw)
        assert raw[ck]["minutes"] == 35 and raw[ck]["walk_m"] == 400, raw[ck]
        assert raw[ck]["cost"] == 4 and "ts" in raw[ck], raw[ck]
        # 第二次命中缓存，不再联网
        t2 = G.amap_transit(a, b, "广州")
        assert t2 and t2["summary"] == t["summary"], t2
        assert len(calls) == 1, f"缓存命中不该再请求，实际 {len(calls)} 次"
        # 超过 7 天的缓存视为过期，重新发起一次查询
        import time as _time
        raw[ck]["ts"] = _time.time() - 8 * 24 * 3600
        tmp.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        t3 = G.amap_transit(a, b, "广州")
        assert t3 and len(calls) == 2, f"过期缓存应重查，实际 {len(calls)} 次"
    finally:
        G.requests.get, G.AMAP_CACHE, G.get = orig


def test_amap_transit_quiet_failures_and_no_key():
    """超时/异常/无 key/空结果都安静返回 None，不写坏缓存。"""
    import gdt.geo as G

    class Resp:
        def __init__(self, body):
            self.body = body

        def json(self):
            return self.body

    a = G.GeoPoint("甲", "广州", 23.1111, 113.1111)
    b = G.GeoPoint("乙", "广州", 23.2222, 113.2222)
    tmp = Path(tempfile.mkdtemp()) / "amap_transit_fail.json"
    orig = (G.requests.get, G.AMAP_CACHE, G.get)
    try:
        G.AMAP_CACHE = tmp
        calls = []

        def no_net(*args, **kw):
            calls.append(1)
            raise AssertionError("无 key 不该联网")

        G.get = lambda key, default="": ""
        G.requests.get = no_net
        assert G.amap_transit(a, b, "广州") is None
        assert not calls, calls

        G.get = lambda key, default="": "fake-key"
        G.requests.get = lambda *a, **k: (_ for _ in ()).throw(TimeoutError("timed out"))
        assert G.amap_transit(a, b, "广州") is None

        G.requests.get = lambda *a, **k: Resp({"status": "0", "info": "INVALID"})
        assert G.amap_transit(a, b, "广州") is None

        G.requests.get = lambda *a, **k: Resp({"status": "1", "route": {"transits": []}})
        assert G.amap_transit(a, b, "广州") is None
        assert not tmp.exists() or "transit:" not in tmp.read_text(encoding="utf-8")
    finally:
        G.requests.get, G.AMAP_CACHE, G.get = orig


def test_taxi_cost_from_driving_response_is_cached_and_shown():
    """驾车响应里的 taxi_cost 顺手缓存；展示为“🚕 打车约N分·约¥X”。"""
    import json
    import gdt.geo as G
    from gdt.planner import transport_line

    tmp = Path(tempfile.mkdtemp()) / "amap_taxi.json"

    class Resp:
        def json(self):
            return {"status": "1", "route": {"paths": [{"duration": 1320, "taxi_cost": "28"}]}}

    a = G.GeoPoint("沙面岛", "广州", 23.1099, 113.2398)
    b = G.GeoPoint("广州塔", "广州", 23.1066, 113.3245)
    orig = (G.requests.get, G.AMAP_CACHE, G.get)
    try:
        G.AMAP_CACHE = tmp
        G.get = lambda key, default="": "fake-key"
        G.requests.get = lambda *a, **k: Resp()
        assert G._amap_driving_min(a, b, est_min=25) == 27
        raw = json.loads(tmp.read_text(encoding="utf-8"))
        tk = "taxi:23.110,113.240->23.107,113.325"
        assert raw.get(tk) == 28.0, raw
        assert G.cached_taxi_cost(a, b) == 28.0
        seg = G.road_segment(a, b)
        assert seg.taxi_cost == 28.0, seg
        line = transport_line(seg)
        assert "🚕 打车约" in line and "约¥28" in line, line
    finally:
        G.requests.get, G.AMAP_CACHE, G.get = orig


def test_transit_enrichment_reaches_text_report_payload_and_frontend():
    """同城段补全 🚇/🚕/🚶：对话文本、MD/HTML、结构化 payload 与前端渲染口径一致。"""
    from gdt import report
    from gdt.agent import _chat_report_text
    import webapp
    import gdt.geo as G

    orig = (G.amap_transit, G.AMAP_CACHE)
    calls = []

    def fake_transit(a, b, city):
        calls.append((a.name, b.name, city))
        return {"minutes": 35, "walk_m": 400, "cost": 4, "transfers": 1,
                "lines": ["地铁3号线", "公交12路"],
                "summary": "地铁3号线→公交12路，约35分钟，换乘1次，步行400米，约¥4",
                "ts": 0}

    try:
        G.AMAP_CACHE = Path(tempfile.mkdtemp()) / "amap_enrich.json"
        G.amap_transit = fake_transit
        spots = [match_spot(n)[0] for n in ("沙面岛", "永庆坊", "广州塔")]
        it = plan_route(spots, days=1, start_city="广州", pace="standard")
        visits = [v for d in it.days for v in d.visits]
        assert any(v.seg and v.seg.transit for v in visits), "应有段补到公交方案"
        assert any(v.seg and v.seg.walk_min for v in visits), "沙面—永庆坊应给步行时间"
        assert calls and all(c[2] == "广州" for c in calls), calls

        text = format_itinerary(it)
        assert "🚇" in text and "🚕" in text and "🚶" in text, text
        md = report.build_markdown(report.ReportBundle(it))
        html = report.build_html(report.ReportBundle(it))
        assert "🚇" in md and "🚕" in md and "🚶" in md, md
        assert "🚇" in html and "🚕" in html and "🚶" in html, html
        chat = _chat_report_text(it, report.ReportBundle(it), ())
        assert "🚇" in chat and "🚕" in chat and "🚶" in chat, chat

        days_payload = webapp._days_payload(it)
        pv = [v for d in days_payload for v in d["visits"]]
        assert any((v.get("seg") or {}).get("transit") for v in pv), pv
        assert any((v.get("transport") or "").find("🚇") >= 0 for v in pv), pv
        assert any((v.get("seg") or {}).get("walk_min") for v in pv), pv
        assert any(v.get("taxi_cost") is not None or v.get("seg", {}).get("minutes", 0) > 0
                   for v in pv), pv
    finally:
        G.amap_transit, G.AMAP_CACHE = orig


def test_no_key_keeps_driving_line_without_subway_line():
    """无 key：不发起任何公交查询，行程文本不出现 🚇，原“车程”行照旧。"""
    import gdt.geo as G

    orig = (G.AMAP_CACHE, G.get, G.requests.get)
    calls = []

    def no_net(*args, **kw):
        calls.append(1)
        raise AssertionError("无 key 不该联网查公交")

    try:
        G.AMAP_CACHE = Path(tempfile.mkdtemp()) / "amap_nokey.json"
        G.get = lambda key, default="": ""
        G.requests.get = no_net   # 若代码误联网，这里会直接炸
        spots = [match_spot(n)[0] for n in ("沙面岛", "广州塔")]
        it = plan_route(spots, days=1, start_city="广州", pace="standard")
        text = format_itinerary(it)
        assert "🚇" not in text, text
        assert "车程" in text, text
        assert not calls, calls
        assert all(v.seg and v.seg.transit is None for d in it.days for v in d.visits)
    finally:
        G.AMAP_CACHE, G.get, G.requests.get = orig


def test_transit_only_same_city_and_capped_at_six_segments():
    """跨城段不查公交；同城段一次最多查 6 段。"""
    from gdt.data_spots import SPOTS
    import gdt.geo as G
    import gdt.planner as P

    orig = (G.amap_transit, G.AMAP_CACHE)
    calls = []

    def fake_transit(a, b, city):
        calls.append((a, b, city))
        return {"minutes": 20, "walk_m": 100, "cost": 2, "transfers": 0,
                "lines": ["地铁1号线"], "summary": "地铁1号线，约20分钟", "ts": 0}

    try:
        G.AMAP_CACHE = Path(tempfile.mkdtemp()) / "amap_cap.json"
        G.amap_transit = fake_transit
        # 跨城：广州景点 + 深圳景点
        gz = match_spot("广州塔")[0]
        sz = match_spot("世界之窗")[0]
        it = plan_route([gz, sz], days=2, start_city="广州")
        assert all(a.city == b.city for a, b, _ in calls), \
            [(a.city, b.city) for a, b, _ in calls]
        assert any(d.transfer_to for d in it.days), "跨城应走转场提示"
        inter = [v for d in it.days for v in d.visits if v.seg and v.seg.intercity]
        assert all(v.seg.transit is None for v in inter), inter
        # 构造一段明确的 intercity Segment：_enrich_transit 也必须跳过不查
        from gdt.geo import GeoPoint, Segment
        from gdt.planner import DayPlan, Itinerary, Visit
        before = len(calls)
        syn = Itinerary(origin_city="广州", days=[DayPlan(index=1, cities=["深圳"], visits=[
            Visit(spot=sz, arrive_min=600, leave_min=700,
                  seg=Segment(km=100, minutes=90, intercity=True))])])
        P._enrich_transit(syn)
        assert len(calls) == before, calls[before:]
        assert syn.days[0].visits[0].seg.transit is None

        # 同城 8 个景点 → 最多 6 段查公交
        calls.clear()
        gz_spots = [s for s in SPOTS if s.city == "广州"][:8]
        assert len(gz_spots) == 8
        it2 = plan_route(gz_spots, days=2, start_city="广州")
        assert 1 <= len(calls) <= P.TRANSIT_MAX_SEGMENTS, len(calls)
        assert len(calls) == P.TRANSIT_MAX_SEGMENTS, len(calls)
        assert len([v for d in it2.days for v in d.visits]) >= P.TRANSIT_MAX_SEGMENTS
    finally:
        G.amap_transit, G.AMAP_CACHE = orig


def test_transit_enrichment_returns_before_slow_requests():
    """整体等待有上限：慢接口不拖住排程，超时先出结果、transit 留空。"""
    import time as _time
    import gdt.geo as G
    import gdt.planner as P

    orig = (G.amap_transit, G.AMAP_CACHE, P.TRANSIT_WAIT_SECONDS)

    def slow_transit(a, b, city):
        _time.sleep(0.8)
        return {"minutes": 10, "walk_m": 0, "cost": 2, "transfers": 0,
                "lines": ["地铁1号线"], "summary": "地铁1号线，约10分钟", "ts": 0}

    try:
        G.AMAP_CACHE = Path(tempfile.mkdtemp()) / "amap_slow.json"
        G.amap_transit = slow_transit
        P.TRANSIT_WAIT_SECONDS = 0.15
        spots = [match_spot(n)[0] for n in ("沙面岛", "广州塔")]
        t0 = _time.monotonic()
        it = plan_route(spots, days=1, start_city="广州")
        cost = _time.monotonic() - t0
        assert cost < 1.2, f"慢公交请求拖住了规划：{cost:.2f}s"
        assert it.days and it.days[0].visits, "超时也要先出结果"
        assert all(v.seg and v.seg.transit is None for v in it.days[0].visits)
        assert "车程" in format_itinerary(it)
    finally:
        G.amap_transit, G.AMAP_CACHE, P.TRANSIT_WAIT_SECONDS = orig


def test_relaxed_never_says_hurry_in_same_reply():
    """“别太赶”识别为 relaxed 后，不能一边说从容一边说会比这个节奏更赶。"""
    import re as _re
    from types import SimpleNamespace
    import gdt.agent as A

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    ag.handle("这周六想和女朋友在广州玩一天，别太赶也别太贵，"
              "晚上想去江边看看夜景，帮我排个行程")
    out = ag.handle("华南农业大学出发")
    it = ag.ctx.itinerary
    assert it and it.pace == "relaxed", it.pace if it else None
    assert not _re.search(r"会比.*更赶", out), out
    assert "更赶" not in out, out
    assert "从容" in out, out
    # 如果触发了容量提示，只能是柔和建议而不是“更赶”
    if "建议排" in out:
        assert ("想更松" in out or "撤掉一个点" in out), out[-400:]
    # 不能跨过 23:00；当天结束时间合理；从容节奏收敛为 2 个点并留白
    assert all(v.leave_min < 23 * 60 for d in it.days for v in d.visits)
    assert len([v for d in it.days for v in d.visits]) == 2, _spots(it)
    assert "可加：" not in out and "附近歇脚" in out, out[-400:]


def test_default_food_budget_is_zero_and_budget_scope_excludes_dining():
    """默认不再拍脑袋算餐饮 ¥100/人：food_budget=0，预算口径明确不含餐饮。"""
    from types import SimpleNamespace
    import gdt.agent as A
    import gdt.report as report
    from gdt.planner import budget_overview, budget_total

    spots = [match_spot(n)[0] for n in ("广州塔", "沙面岛", "珠江夜游")]
    it = plan_route(spots, days=1, start_city="广州", budget=400)
    assert it.food_budget == 0, it.food_budget
    ov = budget_overview(it)
    assert "餐饮¥" not in ov and "餐饮预估" not in ov, ov
    assert "门票+交通" in ov and "不含餐饮" in ov and "在预算内" in ov, ov
    line = [w for w in it.warnings if "预算核查" in w][0]
    assert "餐饮¥" not in line and "门票¥" in line and "不含餐饮" in line, line
    assert "≈ 人均 ¥" in line
    text = format_itinerary(it)
    assert "餐饮预估" not in text and "餐饮¥" not in text, text[:300]
    assert "不含餐饮" in text, text[:300]
    md = report.build_markdown(report.ReportBundle(it))
    html = report.build_html(report.ReportBundle(it))
    chat = A._chat_report_text(it, report.ReportBundle(it), ())
    for out in (md, html, chat):
        assert "餐饮预估" not in out and "餐饮¥" not in out, out[:300]
        assert "不含餐饮" in out, out[:300]
    assert "🍜" in text and "🍚" in text, "美食推荐保留但不带金额"

    # 无预算行程：不出现任何餐饮金额，也不打扰（不强行塞预算总览）
    it0 = plan_route(spots, days=1, start_city="广州")
    assert it0.food_budget == 0
    assert budget_overview(it0) == ""
    t0 = format_itinerary(it0)
    assert "餐饮预估" not in t0 and "餐饮¥" not in t0
    assert "预算核查" not in t0 and "不含餐饮" not in t0

    payload = webapp._itinerary_payload(it)
    assert payload["food_budget"] == 0
    assert "不含餐饮" in payload["budget_overview"]
    assert abs(payload["budget_total"] - round(budget_total(it), 1)) < 0.01


def test_dining_ask_only_once_after_numeric_budget_and_reply_recalculates():
    """首次给数字预算只问一次餐饮；先按不含餐饮核查，回“餐饮 100”后计入并重算。"""
    from types import SimpleNamespace
    import gdt.agent as A
    import gdt.report as report
    from gdt.planner import budget_total, transport_cost_info, TICKET_PRICE_NOTE

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    r1 = ag.handle("这周六想和女朋友在广州玩一天，别太赶也别太贵，"
                   "晚上想去江边看看夜景，帮我排个行程")
    r2 = ag.handle("华南农业大学出发")
    it = ag.ctx.itinerary
    assert it and it.budget == 0 and it.food_budget == 0
    assert "餐饮预估" not in r2 and "餐饮¥" not in r2
    assert "餐饮还没算进预算" not in r2 and "餐饮还没算进预算" not in r1, "没给数字预算不该追问"
    # 首次明确数字预算：先按不含餐饮出核查，末尾补询问句（仅一次）
    r3 = ag.handle("预算压到 400 以内")
    it = ag.ctx.itinerary
    assert it.budget == 400 and it.food_budget == 0, (it.budget, it.food_budget)
    assert r3.count("餐饮还没算进预算") == 1, r3[-400:]
    assert "门票+交通，不含餐饮住宿" in r3, r3[:260]
    assert "预算核查" in r3 and "不含餐饮" in r3 and "餐饮¥" not in r3, r3[-400:]
    assert "餐饮还没算进预算" in r3.rstrip().splitlines()[-1], "询问句应在回复末尾"
    # 再改一次预算也不重复追问
    r3b = ag.handle("预算再压到 380 以内")
    assert "餐饮还没算进预算" not in r3b, r3b[-300:]
    ag.handle("预算压到 400 以内")
    # 回“餐饮 100”：按人均每天计入，重算门票+餐饮+交通
    r4 = ag.handle("餐饮 100")
    it = ag.ctx.itinerary
    assert it.food_budget == 100, it.food_budget
    assert "餐饮还没算进预算" not in r4, r4
    assert "已按餐饮 ¥100/人/天 计入：" in r4, r4
    total = budget_total(it)
    info = transport_cost_info(it)
    assert abs(total - (it.ticket_total + 100 + info["cost"])) < 1e-6, total
    assert "餐饮¥100" in r4, r4
    assert f"门票¥{it.ticket_total:g}（{TICKET_PRICE_NOTE}） + 餐饮¥100 + 交通约¥{info['cost']:g}（" in r4, r4
    assert f"≈ 人均 ¥{total:g}（预算 ¥400" in r4, r4
    assert "预算核查" in format_itinerary(it) or "预算 ¥400/人" in format_itinerary(it)
    assert "餐饮¥100" in format_itinerary(it), format_itinerary(it)[:260]
    md = report.build_markdown(report.ReportBundle(it))
    assert "餐饮¥100" in md and "门票+餐饮+交通" in md, md[:400]
    # 已计入后换话题/再规划也不重复问餐饮
    r5 = ag.handle("预算再省点")
    assert "餐饮还没算进预算" not in r5, r5[-300:]
    assert ag.ctx.itinerary.food_budget == 100, "换偏好重建应保留已填餐饮预算"


def test_dining_decline_never_asks_again_and_unrelated_not_misread():
    """回“不含餐饮/不用”后不再追问；答非所问不误当餐饮回答，也不重复追问。"""
    from types import SimpleNamespace
    import gdt.agent as A

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    ag.handle("这周六想和女朋友在广州玩一天，帮我排个行程")
    ag.handle("华南农业大学出发")
    r = ag.handle("预算压到 400 以内")
    assert r.count("餐饮还没算进预算") == 1, r[-300:]
    # 回别的句子：不误判成餐饮回答，也不重复追问
    before = _spots(ag.ctx.itinerary)
    r_other = ag.handle("把沙面撤掉")
    assert "已按餐饮" not in r_other and "不含餐饮" not in r_other, r_other[:200]
    assert "餐饮还没算进预算" not in r_other, r_other[-300:]
    assert ag.ctx.itinerary.food_budget == 0
    assert len(_spots(ag.ctx.itinerary)) < len(before), "无关句应走原有路由（撤景点）"
    # 再提预算也不重复追问
    r2 = ag.handle("预算压到 420 以内")
    assert "餐饮还没算进预算" not in r2, r2[-300:]
    # 新会话：回“不含餐饮”后明确不再追问，后续重排也不问
    ag2 = A.TripAgent()
    ag2.llm = SimpleNamespace(available=False)
    ag2.handle("广州出发 规划 广州塔 沙面 珠江夜游 1天")
    r = ag2.handle("预算压到 400 以内")
    assert "餐饮还没算进预算" in r, r[-300:]
    d = ag2.handle("不含餐饮")
    assert "不含餐饮" in d and "餐饮还没算进预算" not in d, d
    assert ag2.ctx.itinerary.food_budget == 0
    r2 = ag2.handle("预算压到 380 以内")
    assert "餐饮还没算进预算" not in r2, r2[-300:]
    r3 = ag2.handle("把节奏改成从容")
    assert "餐饮还没算进预算" not in r3, r3[-300:]
    # 短句“不用”紧跟在询问后也算明确拒绝
    ag3 = A.TripAgent()
    ag3.llm = SimpleNamespace(available=False)
    ag3.handle("广州出发 规划 广州塔 沙面 1天")
    ag3.handle("预算压到 400 以内")
    d3 = ag3.handle("不用")
    assert "不含餐饮" in d3 and "餐饮还没算进预算" not in d3, d3


def test_parse_dining_budget_amounts_and_total():
    """餐饮金额口径：默认人均每天；“总共”按 总/人数/天数 折算；无关句返回 None。"""
    import gdt.agent as A

    assert A._parse_dining_budget("餐饮 100", 1, 1) == (100.0, 100.0, 1, False)
    assert A._parse_dining_budget("吃饭 100", 2, 1) == (100.0, 200.0, 1, False)
    assert A._parse_dining_budget("餐饮预算 150", 1, 1) == (150.0, 150.0, 1, False)
    assert A._parse_dining_budget("餐饮人均 80", 1, 1) == (80.0, 80.0, 1, False)
    per_day, total_pp, people, is_total = A._parse_dining_budget("餐饮总共 600 两个人玩2天", 2, 1)
    assert (per_day, total_pp, people, is_total) == (150.0, 300.0, 2, True)
    assert A._parse_dining_budget("预算压到 400 以内", 1, 1) is None
    assert A._parse_dining_budget("把沙面撤掉", 1, 1) is None
    assert A._parse_dining_budget("餐饮推荐一下", 1, 1) is None


def test_static_and_report_use_new_budget_scope():
    """前端总览条同步新口径：门票预估 + 后端下发的预算口径短句。"""
    html = (Path(__file__).resolve().parents[1] / "static" / "index.html").read_text(encoding="utf-8")
    assert "门票预估" in html and "budget_overview" in html, "前端总览条应读 budget_overview"
    assert "餐饮预估" not in html


def _r38_it(segs, total_km=None, food=0.0, budget=400.0):
    """测试辅助：用若干 Segment 拼一份单日行程。"""
    from gdt.geo import Segment
    from gdt.planner import DayPlan, Itinerary, Visit

    spot, _ = match_spot("广州塔")
    visits = [Visit(spot=spot, arrive_min=600 + i * 60, leave_min=650 + i * 60, seg=s)
              for i, s in enumerate(segs)]
    km = round(sum(float(s.km or 0) for s in segs), 2) if total_km is None else total_km
    day = DayPlan(index=1, visits=visits, km=km, cities=[spot.city])
    return Itinerary(days=[day], total_km=km, ticket_total=250, budget=budget,
                     food_budget=food)


def test_transport_cost_transit_mixed_rough_and_taxi_reference():
    """交通费按段汇总：公交票价 + 缺数据段自驾粗估 + 全缺回退 km×0.8，打车仅参考。"""
    from gdt.geo import Segment
    from gdt.planner import (budget_check_line, budget_overview, budget_total,
                             transport_cost_info, TICKET_PRICE_NOTE)

    bus = Segment(km=2.0, minutes=10, intercity=False, taxi_cost=18.0,
                  transit={"cost": 4.0, "minutes": 20, "lines": ["地铁1号线"]})
    inter = Segment(km=10.0, minutes=20, intercity=True)
    it = _r38_it([bus, inter])
    info = transport_cost_info(it)
    assert info["mode"] == "mixed" and info["cost"] == 12 and info["taxi"] == 18, info
    assert abs(budget_total(it) - 262) < 1e-6
    line = budget_check_line(it)
    assert f"门票¥250（{TICKET_PRICE_NOTE}） + 交通约¥12" in line, line
    assert "公交地铁票价，含自驾粗估 ¥8" in line, line
    assert "≈ 人均 ¥262（预算 ¥400，✓ 在预算内；不含餐饮、住宿）" in line, line
    assert "打车约 ¥18（参考，未计入预算）" in line, line
    assert "交通含自驾粗估 ¥8" in budget_overview(it)

    # 全部段都有公交票价：只用公交票价，不出现粗估
    it_bus = _r38_it([bus])
    info_bus = transport_cost_info(it_bus)
    assert info_bus["mode"] == "transit" and info_bus["cost"] == 4, info_bus
    line_bus = budget_check_line(it_bus)
    assert "交通约¥4（公交地铁票价）" in line_bus and "自驾粗估" not in line_bus, line_bus
    assert "交通按公交地铁票价" in budget_overview(it_bus)

    # 全部段都没有公交数据：整体退回 total_km×0.8，并写明“交通为粗估”
    it_rough = _r38_it([Segment(km=3.0, minutes=10, intercity=False),
                        Segment(km=7.0, minutes=15, intercity=True)])
    info_rough = transport_cost_info(it_rough)
    assert info_rough["mode"] == "rough" and info_rough["cost"] == 8, info_rough
    assert abs(budget_total(it_rough) - 258) < 1e-6
    line_rough = budget_check_line(it_rough)
    assert "交通约¥8（交通为粗估）" in line_rough and "公交地铁票价" not in line_rough, line_rough
    assert "交通为粗估" in budget_overview(it_rough)

    # 保持餐饮口径：默认 0 不计；给了餐饮预算才进公式
    assert "餐饮¥" not in line and "餐饮¥" not in line_rough
    it_food = _r38_it([bus], food=100.0)
    line_food = budget_check_line(it_food)
    assert f"门票¥250（{TICKET_PRICE_NOTE}） + 餐饮¥100 + 交通约¥4（公交地铁票价）" in line_food, line_food
    assert abs(budget_total(it_food) - 354) < 1e-6


def test_short_segment_transport_prefers_walking_over_transit():
    """≤1.5km 且步行≤20 分：优先步行+打车，不显示公交；长段仍保留公交。"""
    from gdt.geo import Segment
    from gdt.planner import transport_line

    short = Segment(km=0.6, minutes=7, intercity=False, taxi_cost=12.0, walk_min=8,
                    transit={"cost": 2.0, "minutes": 37, "lines": ["公交12路"]})
    out = transport_line(short)
    assert out == "🚶 步行约8分（0.6km）｜🚕 打车约7分·约¥12", out
    assert "🚇" not in out

    edge = Segment(km=1.5, minutes=5, intercity=False, walk_min=20,
                   transit={"cost": 2.0, "minutes": 25, "lines": ["公交"]})
    out_edge = transport_line(edge)
    assert out_edge.startswith("🚶 步行约20分（1.5km）") and "🚇" not in out_edge, out_edge

    # 超过 1.5km：即使步行时间不长也不抢公交，保持原多方式展示
    long1 = Segment(km=1.6, minutes=8, intercity=False, walk_min=10,
                    transit={"cost": 2.0, "minutes": 20, "lines": ["公交"]})
    out_long1 = transport_line(long1)
    assert "🚇 公交地铁" in out_long1 and "🚶" in out_long1 and "🚕" in out_long1, out_long1

    # 步行超过 20 分钟：仍保持公交方式
    long2 = Segment(km=1.2, minutes=6, intercity=False, walk_min=25,
                    transit={"cost": 2.0, "minutes": 15, "lines": ["公交"]})
    out_long2 = transport_line(long2)
    assert "🚇 公交地铁" in out_long2 and "🚶" in out_long2, out_long2


def test_origin_point_offline_cache_geocode_and_first_leg():
    """起点坐标：离线地标/缓存/高德地理编码，三种来源都能落到首日首段。"""
    import gdt.geo as G
    from gdt.geo import GeoPoint, _wgs84_to_gcj02
    from gdt.planner import plan_route, rebuild_itinerary

    tmp = Path(tempfile.mkdtemp(prefix="yyt_geo_")) / "amap_cache.json"
    calls = []
    orig = (G.requests.get, G.AMAP_CACHE, G.get)
    try:
        G.AMAP_CACHE = tmp
        G.get = lambda key, default="": ""

        def no_net(*a, **kw):
            calls.append("net")
            raise AssertionError("离线地标/缓存命中不该联网")

        G.requests.get = no_net
        p = G.resolve_origin_point("华南农业大学出发")
        assert p and p["city"] == "广州", p
        assert abs(p["lat"] - 23.156) < 0.02 and abs(p["lng"] - 113.354) < 0.02, p
        glat, glng = _wgs84_to_gcj02(p["lat"], p["lng"])
        assert abs(glat - 23.158017) < 2e-3 and abs(glng - 113.357553) < 2e-3, (glat, glng)
        cache = G._read_cache(tmp)
        ck = "geocode_point:华南农业大学出发"
        assert ck in cache and cache[ck]["city"] == "广州", cache.keys()
        assert calls == []

        # 缓存命中不联网，按 geocode_point:原文本 键取坐标
        G._cache_put(tmp, "geocode_point:缓存点", {"city": "广州", "lat": 23.1, "lng": 113.2})
        p_cache = G.resolve_origin_point("缓存点")
        assert p_cache == {"city": "广州", "lat": 23.1, "lng": 113.2}, p_cache

        # 非离线地标：走地理编码，location(GCJ02) 转 WGS84，并缓存；第二次不联网
        class Resp:
            def json(self):
                return {"status": "1", "geocodes": [{
                    "province": "广东省", "city": "广州市",
                    "location": "113.357553,23.158017"}]}

        def fake_get(url, params=None, timeout=None, **kw):
            calls.append((url, dict(params or {})))
            return Resp()

        G.get = lambda key, default="": "fake-key"
        G.requests.get = fake_get
        p2 = G.resolve_origin_point("新地标")
        assert p2 and p2["city"] == "广州" and len(calls) == 1, (p2, calls)
        assert abs(p2["lat"] - p["lat"]) < 0.005 and abs(p2["lng"] - p["lng"]) < 0.005, p2
        p3 = G.resolve_origin_point("新地标")
        assert p3 == p2 and len(calls) == 1, "第二次应命中缓存"
        assert "geocode_point:新地标" in G._read_cache(tmp)

        # 无 key 且非离线地标/无缓存：安静返回 None，由调用方回退市中心
        G.get = lambda key, default="": ""
        assert G.resolve_origin_point("陌生地点") is None

        # planner：给 start_point 后首段按华农坐标算；不给则回退市中心
        s1, _ = match_spot("沙面岛")
        s2, _ = match_spot("广州塔")
        pt = GeoPoint("华农", "广州", p["lat"], p["lng"])
        itp = plan_route([s1, s2], days=1, start_city="广州", start_point=pt,
                         enrich_transit=False)
        first = itp.days[0].visits[0].seg
        assert first is not None and first.km > 10, first.km
        assert itp.origin_point and itp.origin_point["city"] == "广州"
        itc = plan_route([s1, s2], days=1, start_city="广州", enrich_transit=False)
        assert itc.days[0].visits[0].seg.km < 8, itc.days[0].visits[0].seg.km
        assert not itc.origin_point
        # 重排/恢复带上 origin_point 后，首段锚点与里程不回退到市中心
        groups = [[v.spot for v in itp.days[0].visits]]
        itr = rebuild_itinerary(groups, origin_city="广州", origin_point=itp.origin_point,
                                enrich_transit=False)
        assert itr.origin_point == itp.origin_point
        assert abs(itr.days[0].visits[0].seg.km - first.km) < 0.2, \
            (itr.days[0].visits[0].seg.km, first.km)
    finally:
        G.requests.get, G.AMAP_CACHE, G.get = orig


def test_agent_landmark_origin_first_leg_budget_and_no_lodging():
    """对话链路：华农出发→首段按真实坐标；一日游无住宿建议；预算保持口径。"""
    import gdt.geo as G
    import gdt.agent as A
    from types import SimpleNamespace

    tmp = Path(tempfile.mkdtemp(prefix="yyt_agent_geo_")) / "amap_cache.json"
    orig = (G.requests.get, G.AMAP_CACHE, G.get)
    try:
        G.AMAP_CACHE = tmp
        G.get = lambda key, default="": ""

        def no_net(*a, **kw):
            raise AssertionError("单测不应联网")

        G.requests.get = no_net
        ag = A.TripAgent()
        ag.llm = SimpleNamespace(available=False)
        r = ag.handle("华南农业大学出发 情侣广州一天")
        it = ag.ctx.itinerary
        assert it and it.origin_point and it.origin_point["city"] == "广州", it
        assert ag.ctx.origin_point == it.origin_point
        assert it.days[0].visits[0].seg.km > 10, it.days[0].visits[0].seg.km
        assert "住宿建议" not in r and "🏠" not in r, r[-300:]
        assert "餐饮预估" not in r and "餐饮¥" not in r

        r2 = ag.handle("预算 400")
        it2 = ag.ctx.itinerary
        assert it2.budget == 400 and it2.food_budget == 0, (it2.budget, it2.food_budget)
        assert "餐饮还没算进预算" in r2, r2[-300:]
        assert "门票+交通，不含餐饮住宿" in r2, r2[:300]
        assert "预算核查" in r2 and "交通约¥" in r2, r2[-400:]
        assert "公交地铁票价" in r2 or "交通为粗估" in r2, r2[-400:]

        r3 = ag.handle("餐饮 100")
        it3 = ag.ctx.itinerary
        assert it3.food_budget == 100, it3.food_budget
        assert "已按餐饮 ¥100/人/天 计入" in r3, r3
        # 预算/餐饮重排不能把华农起点坐标弄丢
        assert it3.origin_point == it.origin_point, it3.origin_point
        assert it3.days[0].visits[0].seg.km > 10, it3.days[0].visits[0].seg.km
    finally:
        G.requests.get, G.AMAP_CACHE, G.get = orig


def test_one_day_no_lodging_advice_multi_day_keeps():
    """一日游不输出住宿建议（文本/行程书 MD/HTML/前端 payload）；多日保留。"""
    from gdt import report
    from gdt.planner import format_itinerary, plan_route
    from webapp import _itinerary_payload

    s1, _ = match_spot("沙面岛")
    s2, _ = match_spot("广州塔")
    s3, _ = match_spot("陈家祠")
    it1 = plan_route([s1, s2], days=1, start_city="广州", enrich_transit=False)
    assert len(it1.days) == 1
    assert not any("住宿建议" in w for w in it1.warnings), it1.warnings
    text1 = format_itinerary(it1)
    assert "住宿建议" not in text1 and "🏠" not in text1, text1
    b1 = report.ReportBundle(itinerary=it1, hotel_blocks=[("广州", "建议住北京路附近")])
    md1 = report.build_markdown(b1)
    html1 = report.build_html(b1)
    assert "住宿建议" not in md1 and "住宿建议" not in html1
    payload = _itinerary_payload(it1)
    assert all(not d.get("stay") for d in payload["days"]), payload["days"][0].get("stay")

    it2 = plan_route([s2, s3], days=2, start_city="广州", enrich_transit=False)
    assert len(it2.days) == 2, len(it2.days)
    assert any("住宿建议" in w for w in it2.warnings), it2.warnings
    assert "住宿建议" in format_itinerary(it2)
    b2 = report.ReportBundle(itinerary=it2, hotel_blocks=[("广州", "建议住天河附近")])
    md2 = report.build_markdown(b2)
    html2 = report.build_html(b2)
    assert "🏨 住宿建议" in md2 and "🏨 住宿建议" in html2


def test_ticket_note_system_prompt_and_frontend_short_transport():
    """门票参考价注记同步各出口；系统提示禁止编造客流；前端 short 规则同步。"""
    import gdt.agent as A
    from gdt import report
    from gdt.planner import (budget_check_line, format_itinerary, plan_route,
                             TICKET_PRICE_NOTE)

    s1, _ = match_spot("沙面岛")
    it = plan_route([s1], days=1, start_city="广州", budget=400, enrich_transit=False)
    text = format_itinerary(it)
    assert TICKET_PRICE_NOTE in text, text[:240]
    assert TICKET_PRICE_NOTE in budget_check_line(it)
    md = report.build_markdown(report.ReportBundle(itinerary=it))
    html = report.build_html(report.ReportBundle(itinerary=it))
    assert TICKET_PRICE_NOTE in md and TICKET_PRICE_NOTE in html
    sys_prompt = A.build_system_prompt()
    assert "天气/客流/排队" in sys_prompt and "不要编造" in sys_prompt
    assert "周末建议提前订/到现场看" in sys_prompt
    static_html = (Path(__file__).resolve().parents[1] / "static" / "index.html").read_text(encoding="utf-8")
    assert TICKET_PRICE_NOTE in static_html
    assert "walk_min<=20" in static_html and "🚶 步行约" in static_html
    assert "origin_point" in static_html


def test_food_street_meta_coverage_and_route_based_meals():
    """觅食街区都有 district/坐标；午餐按上午最后一站、晚餐按傍晚/夜游就近选街区。"""
    from gdt.data_food import (CITY_FOOD, STREET_META, choose_food_street,
                               city_food_line, street_meta)

    for city, info in CITY_FOOD.items():
        for s in info["streets"]:
            m = info.get("street_meta", {}).get(s, {})
            assert m.get("district") or (m.get("lat") is not None and m.get("lng") is not None), \
                (city, s, m)
    gz = CITY_FOOD["广州"]["streets"]
    for require in ("上下九步行街", "北京路惠福东路美食街", "宝华路", "体育东商圈", "琶醍", "市桥"):
        assert require in gz, (require, gz)
    meta = street_meta("广州", "琶醍")
    assert meta["district"] == "海珠" and meta["lat"] and meta["lng"], meta

    # 沙面（荔湾）→广州塔（海珠）→珠江夜游：午餐不再是指北京的北京路，晚餐靠夜游/广州塔一侧
    s1, _ = match_spot("沙面岛")
    s2, _ = match_spot("广州塔")
    s3, _ = match_spot("珠江夜游")
    it = plan_route([s1, s2, s3], days=1, start_city="广州", enrich_transit=False)
    d = it.days[0]
    assert d.lunch and "北京路" not in d.lunch, d.lunch
    assert any(x in d.lunch for x in ("宝华路", "上下九步行街", "永庆坊·恩宁路")), d.lunch
    assert "（觅食去处：" in d.lunch, d.lunch
    assert d.dinner and "琶醍" in d.dinner and "北京路" not in d.dinner, d.dinner
    assert "（觅食去处：" in d.dinner, d.dinner

    # 没有同区街区时按坐标最近；纯城市默认（不传锚点）仍保留原推荐
    no_district = city_food_line("广州", district="黄埔", lat=23.1066, lng=113.3245)
    assert "琶醍" in no_district, no_district
    assert "北京路惠福东路美食街" in city_food_line("广州"), city_food_line("广州")
    assert "上下九步行街" in city_food_line("广州", 4, meal="dinner", skip=3)
    assert choose_food_street("广州", "lunch") == "北京路惠福东路美食街"
    # 另一座城市的纯规划仍能出午晚餐推荐
    cz = plan_route([match_spot("广济桥")[0], match_spot("韩文公祠")[0]], days=1,
                    start_city="潮州", enrich_transit=False)
    assert cz.days[0].lunch and "觅食去处" in cz.days[0].lunch, cz.days[0].lunch
    assert cz.days[0].dinner and "觅食去处" in cz.days[0].dinner, cz.days[0].dinner


def test_relaxed_two_spots_with_preference_and_blank_space():
    """“别太赶”直通：最多 2 个点、含明说的珠江夜游、留白不列可加、无更赶，预算交通照算。"""
    from types import SimpleNamespace
    import gdt.agent as A
    from gdt.planner import fmt_hm

    # 带偏好：必须选中珠江夜游，且只有 2 个点
    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    out = ag.handle("华南农业大学出发 情侣广州一天 别太赶 晚上想去江边看夜景 预算 400")
    it = ag.ctx.itinerary
    assert it and it.pace == "relaxed", it.pace if it else None
    names = _spots(it)
    assert len(names) == 2, names
    assert "珠江夜游" in names, names
    assert "可加：" not in out and "更赶" not in out, out[-500:]
    assert "附近歇脚" in out and "自由活动" in out, out[-500:]
    assert all(not x.picks for d in it.days for x in d.idles), [x.picks for d in it.days for x in d.idles]
    assert it.budget == 400 and "预算核查" in out and "交通约¥" in out, out[-600:]

    # 不带夜景偏好：默认不排纯夜游，2 个点 19:30 前收工
    ag2 = A.TripAgent()
    ag2.llm = SimpleNamespace(available=False)
    out2 = ag2.handle("华南农业大学出发 情侣广州一天 别太赶")
    it2 = ag2.ctx.itinerary
    names2 = _spots(it2)
    assert it2 and it2.pace == "relaxed" and len(names2) == 2, names2
    assert "珠江夜游" not in names2, names2
    assert it2.days[0].end_min <= 19 * 60 + 30, fmt_hm(it2.days[0].end_min)
    assert "可加：" not in out2 and "附近歇脚" in out2, out2[-500:]
    from webapp import _itinerary_payload
    payload = _itinerary_payload(it2)
    assert payload["days"][0]["pace"] == "relaxed", payload["days"][0].get("pace")
    assert all(not x["picks"] for x in payload["days"][0]["idles"])
    static_html = (Path(__file__).resolve().parents[1] / "static" / "index.html").read_text(encoding="utf-8")
    assert "d.pace==='relaxed'" in static_html and "自由活动/午餐休息/附近歇脚" in static_html

    # 标准节奏仍 3 个点；紧凑节奏不受影响
    ag3 = A.TripAgent()
    ag3.llm = SimpleNamespace(available=False)
    out3 = ag3.handle("华南农业大学出发 情侣广州一天 晚上想去江边看夜景")
    it3 = ag3.ctx.itinerary
    names3 = _spots(it3)
    assert it3 and it3.pace == "standard" and len(names3) >= 3, (it3.pace if it3 else None, names3)
    ag4 = A.TripAgent()
    ag4.llm = SimpleNamespace(available=False)
    out4 = ag4.handle("华南农业大学出发 广州一天 紧凑")
    it4 = ag4.ctx.itinerary
    names4 = _spots(it4)
    assert it4 and it4.pace == "compact" and len(names4) >= 3, (it4.pace if it4 else None, names4)


def test_one_day_tips_filter_out_lodging_and_multi_day_keeps():
    """一日游不清掉“住宿”提示：情侣/独自单日 warnings 不含住宿，两日保留住宿建议条。"""
    from types import SimpleNamespace
    import gdt.agent as A
    from gdt import companion

    assert companion._tips_for_days(["住宿选地铁沿线", "夜景时段注意安全"], 1) == ["夜景时段注意安全"]
    assert companion._tips_for_days(["住宿选地铁沿线", "夜景时段注意安全"], 2) == \
        ["住宿选地铁沿线", "夜景时段注意安全"]

    # 情侣单日：带“别太贵”（省预算）也不出现任何含“住宿”的提示
    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    r = ag.handle("华南农业大学出发 情侣广州一天 别太贵")
    it = ag.ctx.itinerary
    assert it and len(it.days) == 1
    assert not any("住宿" in w for w in it.warnings), it.warnings
    assert "住宿选" not in r and "住宿" not in r, r[-400:]
    # 分成独立结果提示后，可用半句保留：傍晚可订景观位、热门观景位提前预约
    assert any("景观位" in w for w in it.warnings), it.warnings

    # 情侣两日：保留住宿条
    ag2 = A.TripAgent()
    ag2.llm = SimpleNamespace(available=False)
    ag2.handle("广州出发 情侣游 规划 广州塔 沙面岛 2天")
    it2 = ag2.ctx.itinerary
    assert len(it2.days) == 2
    assert any("住宿选夜景或海滨一带" in w for w in it2.warnings), it2.warnings

    # 独自单日：不出现住宿条；独自两日保留
    ag3 = A.TripAgent()
    ag3.llm = SimpleNamespace(available=False)
    ag3.handle("广州出发 一个人 规划 沙面岛 1天")
    it3 = ag3.ctx.itinerary
    assert it3.companion == "solo" and len(it3.days) == 1
    assert not any("住宿" in w for w in it3.warnings), it3.warnings
    assert any("回路安全" in w for w in it3.warnings), it3.warnings
    ag4 = A.TripAgent()
    ag4.llm = SimpleNamespace(available=False)
    ag4.handle("广州出发 一个人 规划 沙面岛 陈家祠 2天")
    it4 = ag4.ctx.itinerary
    assert len(it4.days) == 2
    assert any("住宿选地铁沿线或青旅" in w for w in it4.warnings), it4.warnings


def test_first_round_swap_hides_process_but_later_replan_shows_it():
    """首轮内部换点只写结果（已选XX），不写“去掉X换成Y”；之后真实重排仍给前后对比。"""
    from types import SimpleNamespace
    import gdt.agent as A

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    ag.handle("这周六想和女朋友在广州玩一天，别太赶也别太贵，"
              "晚上想去江边看看夜景，帮我排个行程")
    out = ag.handle("华南农业大学出发")
    it = ag.ctx.itinerary
    assert it and it.days
    assert "去掉广州塔" not in out and "换成" not in out, out[:400]
    assert "已按情侣出行调整" in out and "你明确说的" in out, out[:400]
    assert "省预算" in out, out[:400]
    assert "已选" in it.companion_note, it.companion_note
    assert "去掉" not in it.companion_note and "换成" not in it.companion_note, it.companion_note

    # 已有行程后触发真实换点（省预算把广州塔换免费点）：仍输出“去掉X，换成Y”
    ag2 = A.TripAgent()
    ag2.llm = SimpleNamespace(available=False)
    ag2.handle("广州出发 情侣游 规划 广州塔 陈家祠 1天")
    assert "去掉" not in ag2.ctx.itinerary.companion_note
    reply = ag2.handle("预算再省点，压到 400")
    it2 = ag2.ctx.itinerary
    assert it2.budget == 400 and "广州塔" not in _spots(it2), _spots(it2)
    assert "已按预算 ¥400/人 重排：" in reply, reply[:120]
    assert "去掉广州塔" in reply and "换成" in reply and "免费" in reply, reply[:260]


def test_transit_line_name_cleans_dirty_suffixes_and_old_cache():
    """高德线路名去掉不成对括号/破折号站名尾巴；旧脏缓存读取时自动重建干净摘要。"""
    import json
    import time as _time
    import gdt.geo as G

    cases = {
        "地铁3号线(番禺广场--海傍)": "地铁3号线",
        "地铁3号线（番禺广场--海傍）": "地铁3号线",
        "地铁3号线(番禺广场--海傍": "地铁3号线",
        "地铁3号线--海傍)": "地铁3号线",
        "地铁3号线）--海傍）": "地铁3号线",
        "公交12路(广州南站--XX)": "公交12路",
        "海珠有轨电车1号线(广州塔--万胜围)": "海珠有轨电车1号线",
        "APM线": "APM线",
        "  地铁 1   号线  ": "地铁 1 号线",
    }
    for raw, want in cases.items():
        got = G._transit_line_name(raw)
        assert got == want, (raw, got, want)
        assert not any(ch in got for ch in "()（）—–"), got
        assert "--" not in got and "海傍" not in got and "万胜围" not in got, got

    # 旧缓存里的脏线路名 + 脏摘要：命中缓存不联网，但返回前必须清理并重写缓存
    tmp = Path(tempfile.mkdtemp()) / "amap_dirty_transit.json"
    a = G.GeoPoint("沙面岛", "广州", 23.1099, 113.2398)
    b = G.GeoPoint("广州塔", "广州", 23.1066, 113.3245)
    ck = "transit:23.110,113.240->23.107,113.325"
    dirty = {
        "minutes": 35, "walk_m": 400, "cost": 4, "transfers": 1,
        "lines": ["地铁3号线(番禺广场--海傍）", "地铁 1 号线--海傍）"],
        "summary": "地铁3号线(番禺广场--海傍）→地铁 1 号线--海傍），约35分钟，换乘1次，步行400米，约¥4",
        "ts": _time.time(),
    }
    tmp.write_text(json.dumps({ck: dirty}, ensure_ascii=False), encoding="utf-8")
    orig = (G.requests.get, G.AMAP_CACHE, G.get)
    try:
        G.AMAP_CACHE = tmp
        G.get = lambda key, default="": "fake-key"

        def no_net(*a, **kw):
            raise AssertionError("缓存命中不该联网")

        G.requests.get = no_net
        t = G.amap_transit(a, b, "广州")
        assert t is not None
        assert t["lines"] == ["地铁3号线", "地铁 1 号线"], t["lines"]
        assert "--" not in t["summary"] and "海傍" not in t["summary"], t["summary"]
        assert "(" not in t["summary"] and "）" not in t["summary"], t["summary"]
        assert "地铁3号线→地铁 1 号线" in t["summary"], t["summary"]
        assert "约35分钟" in t["summary"] and "换乘1次" in t["summary"], t["summary"]
        saved = json.loads(tmp.read_text(encoding="utf-8"))[ck]
        assert saved["lines"] == ["地铁3号线", "地铁 1 号线"], saved
        assert "海傍" not in saved["summary"], saved
    finally:
        G.requests.get, G.AMAP_CACHE, G.get = orig


def test_weather_crowd_copy_has_no_unsourced_rating():
    """天气/客流文案只用日期事实提示，不出现“客流中等偏高”这类无出处评价。"""
    from datetime import date
    import gdt.weather as W
    import gdt.agent as A

    wk = W.crowd_level(date(2026, 12, 26))       # 周六
    assert "周末" in wk and "提前订票" in wk and "中等偏高" not in wk, wk
    assert "中等偏高" not in W.crowd_level(date(2026, 12, 25))
    assert "人流较少" in W.crowd_level(date(2026, 12, 25))
    assert "人流高峰" in W.crowd_level(date(2026, 10, 2)) and "提前订票" in W.crowd_level(date(2026, 10, 2))

    orig = W._forecast
    try:
        W._forecast = lambda city, lat, lng: (
            {"2026-12-26": {"code": 61, "tmax": 25, "tmin": 18, "rain": 70}}, "")
        wx = W.city_weather("广州", "2026-12-26")
    finally:
        W._forecast = orig
    assert "周末（出行高峰，建议提前订票、早点到）" in wx, wx
    assert "中等偏高" not in wx and "客流中等偏高" not in wx, wx
    # 系统提示仍保留“不要编造天气/客流/排队”的约束
    assert "不要编造" in A.build_system_prompt()


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as e:
                fails += 1
                print(f"FAIL {name}: {e}")
            except Exception as e:
                fails += 1
                print(f"ERROR {name}: {type(e).__name__} {e}")
    print("\n全部通过 ✅" if fails == 0 else f"\n{fails} 个失败 ❌")
    sys.exit(1 if fails else 0)

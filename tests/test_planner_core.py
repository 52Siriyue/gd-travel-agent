# 测试：核心排程算法、景点数据与行程编辑
"""核心排程、景点数据与行程编辑测试。"""
from __future__ import annotations

from gdt.planner import GAP_MIN, plan_route, format_itinerary
from gdt.geo import haversine_km, road_segment, GeoPoint
from gdt.data_spots import match_spot, match_spots_in_text, recommend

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


def test_recommend():
    spots = recommend(city="惠州", tag="海滩")
    assert spots and any("湾" in s.name for s in spots)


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


def test_no_idle_when_full_day():
    """排满的一天不该误报空档。"""
    spots = [match_spot(x)[0] for x in ("沙面岛", "陈家祠", "北京路步行街", "越秀公园")]
    it = plan_route(spots, days=1, start_date="2026-11-01")
    assert not it.days[0].idles, [(i.span, i.minutes) for i in it.days[0].idles]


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

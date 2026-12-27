# 测试：地理编码、高铁、公交打车与天气
"""地理编码、高铁/公交/打车与天气测试。"""
from __future__ import annotations

from gdt.geo import haversine_km, road_segment, GeoPoint
from pathlib import Path
from gdt.planner import GAP_MIN, plan_route, format_itinerary
from gdt.data_spots import match_spot, match_spots_in_text, recommend
import tempfile

from helpers import _r38_it

def test_haversine():
    # 广州→深圳 直线约 100km
    d = haversine_km(23.1291, 113.2644, 22.5431, 114.0579)
    assert 90 < d < 115, d


def test_road_segment():
    a = GeoPoint("广州市中心", "广州", 23.1291, 113.2644)
    b = GeoPoint("陈家祠", "广州", 23.1148, 113.2457)
    seg = road_segment(a, b)
    assert 0 < seg.km < 10 and seg.minutes > 0 and not seg.intercity


def test_weather_code_map():
    from gdt.weather import WEATHER_CN, holiday_of, crowd_level
    from datetime import date
    assert "雨" in WEATHER_CN[61] and "晴" in WEATHER_CN[0]
    assert holiday_of(date(2026, 10, 2))  # 国庆段
    wk = crowd_level(date(2026, 10, 24))
    assert "周末" in wk and "提前订票" in wk and "中等偏高" not in wk, wk
    assert "人流较少" in crowd_level(date(2026, 10, 20))


def test_wgs_to_gcj():
    from gdt.geo import _wgs84_to_gcj02
    lat, lng = _wgs84_to_gcj02(23.1066, 113.3245)   # 广州塔
    # GCJ02 相对 WGS84 偏移约 0.002~0.006 度
    assert 0.001 < abs(lat - 23.1066) < 0.008
    assert 0.001 < abs(lng - 113.3245) < 0.008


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


def test_route_geometry_rejects_too_many_points():
    """点数超上限直接退回直线示意：每段都要打高德，不设限等于开放配额刷取。"""
    import webapp
    many = ";".join(f"{23.1+i * 0.01},{113.1+i * 0.01}" for i in range(20))
    r = webapp.api_route_geometry(many)
    assert r["ok"] is False and r["paths"] == []
    ok_pts = ";".join(f"{23.1+i * 0.01},{113.1+i * 0.01}" for i in range(3))
    r2 = webapp.api_route_geometry(ok_pts)
    assert "paths" in r2 and len(r2["paths"]) == 2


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

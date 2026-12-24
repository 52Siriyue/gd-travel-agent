"""地理计算：球面距离、公路里程与交通耗时估算（可选高德实时驾车时间）。"""
from __future__ import annotations

import json
import math
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import requests

from .config import get
from .data_spots import CITY_CENTER

EARTH_R_KM = 6371.0
# 直线距离 → 公路距离的经验放大系数
ROAD_FACTOR = 1.3
URBAN_SPEED_KMH = 30.0      # 市内均速（含堵车）
INTERCITY_SPEED_KMH = 75.0  # 跨城均速（高速）

AMAP_CACHE = Path(__file__).resolve().parent.parent / "kb" / "amap_cache.json"

# 缓存文件的进程内镜像：一次规划要算几十段车程，每次都去读 100 多 KB 的
# JSON，读盘和解码开销较高。按路径记
# (mtime, 内容)，文件被别人改过（mtime 变了）才重新读。
_CACHE_MEM: dict[str, tuple[int, dict]] = {}
# 地图折线是并发拉的（一段一条高德请求），同一个缓存文件会被几个线程同时读写
_CACHE_LOCK = threading.RLock()


def _read_cache(path: Path) -> dict:
    with _CACHE_LOCK:
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            return {}
        hit = _CACHE_MEM.get(str(path))
        if hit and hit[0] == mtime:
            return hit[1]
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        except Exception:
            data = {}
        _CACHE_MEM[str(path)] = (mtime, data)
        return data


def _cache_put(path: Path, key: str, value) -> None:
    """写一个键并落盘。读-改-写整段加锁，别让两个线程各写半份。"""
    with _CACHE_LOCK:
        data = _read_cache(path)
        data[key] = value
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            _CACHE_MEM[str(path)] = (path.stat().st_mtime_ns, data)
        except Exception:
            pass


_AMAP_GEOCODE_URL = "https://restapi.amap.com/v3/geocode/geo"
_GEOCODE_TIMEOUT = 1.8
# 离线地标坐标（GCJ02，来自高德地理编码兴趣点）；用时转回 WGS84。
# 只收高频起点，认不出的地址仍走上面 geocode 接口兜底。
_ORIGIN_LANDMARK_GCJ02: dict[str, tuple[str, float, float]] = {
    "华南农业大学": ("广州", 23.158017, 113.357553),
    "华农": ("广州", 23.158017, 113.357553),
    "广州白云国际机场": ("广州", 23.377894, 113.304651),
    "白云机场": ("广州", 23.377894, 113.304651),
    "广州机场": ("广州", 23.377894, 113.304651),
}
_ORIGIN_LANDMARK_KEYS = sorted(_ORIGIN_LANDMARK_GCJ02, key=len, reverse=True)
_AMAP_TRANSIT_URL = "https://restapi.amap.com/v3/direction/transit/integrated"
_TRANSIT_TIMEOUT = 1.6
# 公交/地铁方案 7 天内可直接复用；线路调整不频繁，过期再重查。
_TRANSIT_TTL_SECONDS = 7 * 24 * 3600


def clean_origin_address(text: str) -> str:
    """把“我在华南农业大学出发”洗成地理编码能认的“华南农业大学”。

    只去口语前后缀，保留校区/地名主体；清洗失败时返回空串。
    """
    t = (text or "").strip()
    t = re.sub(r"^[\s，。,.!?！？~]+", "", t)
    t = re.sub(r"^(?:我)?(?:现在)?(?:在|从|由|于)?\s*", "", t)
    t = re.sub(r"\s*(?:出发|开始|启程|动身).*$", "", t)
    t = re.sub(r"[，。,.!?！？；;~]+", " ", t).strip()
    return t


def geocode_city(address: str) -> str | None:
    """高德地理编码兜底：地名/校区/车站 → 广东省内城市（认不出返回 None）。

    - 先查 kb/amap_cache.json（键 ``geocode:原地址文本``），命中不联网；
    - 只认广东省内结果，省外/空结果/超时/异常/无 key 一律安静回落为 None；
    - 超时 1.8 秒，失败不抛错、不阻塞规划。
    """
    raw = (address or "").strip()
    if not raw:
        return None
    ck = f"geocode:{raw}"
    cache = _read_cache(AMAP_CACHE)
    if ck in cache:
        hit = cache.get(ck)
        return hit if isinstance(hit, str) and hit in CITY_CENTER else None
    key = get("AMAP_API_KEY")
    if not key:
        return None
    addr = clean_origin_address(raw)
    if not addr:
        return None
    try:
        r = requests.get(
            _AMAP_GEOCODE_URL,
            params={"key": key, "address": addr},
            timeout=_GEOCODE_TIMEOUT,
        )
        data = r.json()
        if str(data.get("status")) != "1":
            return None
        geocodes = data.get("geocodes") or []
        if not geocodes:
            return None
        top = geocodes[0] or {}
        province = top.get("province") or ""
        city_raw = top.get("city") or ""
        if not isinstance(province, str):
            province = ""
        if not isinstance(city_raw, str):
            city_raw = ""
        province = province.strip()
        city = city_raw.strip()
        if city.endswith("市"):
            city = city[:-1]
        # 省外结果不采信；city 必须在广东 21 市内
        if not city or city not in CITY_CENTER:
            return None
        if province and province != "广东省":
            return None
        _cache_put(AMAP_CACHE, ck, city)
        return city
    except Exception:
        return None


def _gcj02_to_wgs84(lat: float, lng: float) -> tuple[float, float]:
    """GCJ02 → WGS84（高德地理编码坐标转回内部统一 WGS84）。"""
    if not (72.0 < lng < 138.0 and 18.0 < lat < 54.0):
        return lat, lng
    wlat, wlng = lat, lng
    for _ in range(4):
        glat, glng = _wgs84_to_gcj02(wlat, wlng)
        wlat -= (glat - lat)
        wlng -= (glng - lng)
    return wlat, wlng


def _origin_landmark_point(raw: str) -> tuple[str, float, float] | None:
    """离线地标坐标匹配：返回 (city, wgs_lat, wgs_lng)；认不出返回 None。"""
    addr = clean_origin_address(raw)
    if not addr:
        return None
    for k in _ORIGIN_LANDMARK_KEYS:
        if k in addr:
            city, glat, glng = _ORIGIN_LANDMARK_GCJ02[k]
            lat, lng = _gcj02_to_wgs84(glat, glng)
            return city, lat, lng
    return None


def resolve_origin_point(address: str) -> dict | None:
    """解析出发地地标坐标，返回 {"city", "lat", "lng"}（WGS84）；失败返回 None。

    - 先查 kb/amap_cache.json（键 ``geocode_point:原文本``），命中不联网；
    - 离线地标表（高校/机场等，GCJ02 存表）直接转 WGS84 返回；
    - 其余地址走高德地理编码（1.8s 超时），取 geocodes[0].location（GCJ02）转 WGS84；
    - 无 key / 省外 / 解析失败安静返回 None，由调用方回退市中心。
    """
    raw = (address or "").strip()
    if not raw:
        return None
    ck = f"geocode_point:{raw}"
    cache = _read_cache(AMAP_CACHE)
    hit = cache.get(ck)
    if isinstance(hit, dict):
        try:
            city = str(hit.get("city") or "")
            lat = float(hit["lat"])
            lng = float(hit["lng"])
        except (KeyError, TypeError, ValueError):
            pass
        else:
            if city in CITY_CENTER and -90 <= lat <= 90 and -180 <= lng <= 180:
                return {"city": city, "lat": lat, "lng": lng}
    lm = _origin_landmark_point(raw)
    if lm:
        city, lat, lng = lm
        lat, lng = round(lat, 6), round(lng, 6)
        _cache_put(AMAP_CACHE, ck, {"city": city, "lat": lat, "lng": lng,
                                    "ts": time.time()})
        return {"city": city, "lat": lat, "lng": lng}
    key = get("AMAP_API_KEY")
    if not key:
        return None
    addr = clean_origin_address(raw) or raw
    try:
        r = requests.get(
            _AMAP_GEOCODE_URL,
            params={"key": key, "address": addr},
            timeout=_GEOCODE_TIMEOUT,
        )
        data = r.json()
        if str(data.get("status")) != "1":
            return None
        geocodes = data.get("geocodes") or []
        if not geocodes:
            return None
        top = geocodes[0] or {}
        province = top.get("province") or ""
        city_raw = top.get("city") or ""
        if not isinstance(province, str):
            province = ""
        if not isinstance(city_raw, str):
            city_raw = ""
        province, city = province.strip(), city_raw.strip()
        if city.endswith("市"):
            city = city[:-1]
        if not city or city not in CITY_CENTER:
            return None
        if province and province != "广东省":
            return None
        loc = str(top.get("location") or "").strip()
        if "," not in loc:
            return None
        lng_s, lat_s = loc.split(",", 1)
        glat, glng = float(lat_s), float(lng_s)
        lat, lng = _gcj02_to_wgs84(glat, glng)
        res = {"city": city, "lat": round(lat, 6), "lng": round(lng, 6)}
        _cache_put(AMAP_CACHE, ck, {**res, "ts": time.time()})
        return res
    except Exception:
        return None


# 兼容更直观的别名
geocode_point = resolve_origin_point


@dataclass
class GeoPoint:
    name: str
    city: str
    lat: float
    lng: float


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R_KM * math.asin(math.sqrt(a))


@dataclass
class Segment:
    km: float          # 公路里程
    minutes: int       # 行车分钟（含市内接驳缓冲）
    intercity: bool    # 是否跨城
    source: str = "est"   # est=估算 / amap=高德实测
    transit: dict | None = None   # 高德公交/地铁方案（同城段，懒加载）
    taxi_cost: float | None = None  # 高德驾车响应里的打车参考价（元）
    walk_min: int | None = None     # ≤1.5km 同城段的步行分钟（5km/h 估算）


def _pair_key(a: "GeoPoint", b: "GeoPoint") -> str:
    """坐标缓存键：3 位小数，约 100m 精度，避免同一段路重复请求。"""
    return f"{a.lat:.3f},{a.lng:.3f}->{b.lat:.3f},{b.lng:.3f}"


def _wgs84_to_gcj02(lat: float, lng: float) -> tuple[float, float]:
    """WGS84 → GCJ02（火星坐标）。标准简化算法，偏差<1m 量级。"""
    if not (72.0 < lng < 138.0 and 18.0 < lat < 54.0):
        return lat, lng
    a = 6378245.0
    ee = 0.00669342162296594323
    dlat = _transform(lat - 35.0, lng - 105.0)
    dlng = _transform(lat, lng - 105.0)
    radlat = lat / 180.0 * math.pi
    magic = math.sin(radlat)
    magic = 1 - ee * magic * magic
    sqrtmagic = math.sqrt(magic)
    dlat = (dlat * 180.0) / ((a * (1 - ee)) / (magic * sqrtmagic) * math.pi)
    dlng = (dlng * 180.0) / (a / sqrtmagic * math.cos(radlat) * math.pi)
    return lat + dlat, lng + dlng


def _transform(x: float, y: float) -> float:
    ret = -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * math.sqrt(abs(x))
    ret += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
    ret += (20.0 * math.sin(y * math.pi) + 40.0 * math.sin(y / 3.0 * math.pi)) * 2.0 / 3.0
    ret += (160.0 * math.sin(y / 12.0 * math.pi) + 320 * math.sin(y * math.pi / 30.0)) * 2.0 / 3.0
    return ret


def _cache_taxi_from_path(path: dict | None, a: GeoPoint, b: GeoPoint) -> None:
    """从高德驾车响应顺手缓存 paths[0].taxi_cost（元），没有就什么都不做。

    只采信高德实际返回的金额，绝不按公里数硬凑一个“打车价”冒充实测。
    """
    if not isinstance(path, dict):
        return
    raw = path.get("taxi_cost")
    if raw in (None, "", [], {}):
        return
    try:
        cost = float(raw)
    except (TypeError, ValueError):
        return
    if cost <= 0:
        return
    _cache_put(AMAP_CACHE, f"taxi:{_pair_key(a, b)}", round(cost, 2))


def cached_taxi_cost(a: GeoPoint, b: GeoPoint) -> float | None:
    """读已缓存的打车参考价（元）；没有/格式不对返回 None，不联网。"""
    hit = _read_cache(AMAP_CACHE).get(f"taxi:{_pair_key(a, b)}")
    if isinstance(hit, (int, float)) and not isinstance(hit, bool) and hit > 0:
        return float(hit)
    return None


def _amap_driving_min(a: GeoPoint, b: GeoPoint, est_min: int = 0) -> int | None:
    """高德驾车路线 API（需 .env 配 AMAP_API_KEY），返回分钟；失败/无key 返回 None。

    est_min 是几何估算值，用来兜住高德的离谱返回：跨海、跨江或者目的地不通车时，
    它会把几十公里的路算成十几小时（长隆到外伶仃岛 76km 报 678 分钟），
    这种值一旦进缓存就永久污染排程，所以不合常理的不采信也不落盘。
    """
    cache: dict = _read_cache(AMAP_CACHE)
    ka = f"{a.lat:.3f},{a.lng:.3f}"
    kb = f"{b.lat:.3f},{b.lng:.3f}"
    ck = f"{ka}->{kb}"
    if ck in cache and isinstance(cache[ck], int):
        return cache[ck]
    key = get("AMAP_API_KEY")
    if not key:
        return None
    try:
        ga = _wgs84_to_gcj02(a.lat, a.lng)
        gb = _wgs84_to_gcj02(b.lat, b.lng)
        r = requests.get(
            "https://restapi.amap.com/v3/direction/driving",
            params={"origin": f"{ga[1]:.6f},{ga[0]:.6f}",
                    "destination": f"{gb[1]:.6f},{gb[0]:.6f}",
                    "key": key, "strategy": 32},
            timeout=8)
        data = r.json()
        if data.get("status") == "1":
            paths = data.get("route", {}).get("paths") or []
            if paths:
                _cache_taxi_from_path(paths[0], a, b)
                minutes = round(int(paths[0].get("duration", 0)) / 60) + 5  # 接驳缓冲
                if est_min and not (0.4 * est_min <= minutes <= 2 * est_min + 30):
                    return None
                cache[ck] = minutes
                _cache_put(AMAP_CACHE, ck, minutes)
                return minutes
    except Exception:
        pass
    return None


def amap_driving_polyline(lat1: float, lng1: float, lat2: float, lng2: float) -> list[list[float]] | None:
    """高德驾车路径的折线点序列（GCJ02，[lat,lng] 列表），用于地图画真实道路路线。

    需 .env 配 AMAP_API_KEY；失败/无 key 返回 None。
    """
    key = get("AMAP_API_KEY")
    if not key:
        return None
    cache: dict = _read_cache(AMAP_CACHE)
    ck = f"geo:{lat1:.3f},{lng1:.3f}->{lat2:.3f},{lng2:.3f}"
    if ck in cache:
        return cache[ck] or None
    try:
        ga = _wgs84_to_gcj02(lat1, lng1)
        gb = _wgs84_to_gcj02(lat2, lng2)
        r = requests.get(
            "https://restapi.amap.com/v3/direction/driving",
            params={"origin": f"{ga[1]:.6f},{ga[0]:.6f}",
                    "destination": f"{gb[1]:.6f},{gb[0]:.6f}",
                    "key": key, "strategy": 32},
            timeout=8)
        data = r.json()
        if data.get("status") != "1":
            return None
        paths = data.get("route", {}).get("paths") or []
        if not paths:
            return None
        # 折线接口只关心几何，但高德响应里若顺带给了 taxi_cost 也可以留用
        if isinstance(paths[0], dict) and paths[0].get("taxi_cost") not in (None, "", [], {}):
            try:
                tc = float(paths[0]["taxi_cost"])
                if tc > 0:
                    _cache_put(AMAP_CACHE, f"taxi:{lat1:.3f},{lng1:.3f}->{lat2:.3f},{lng2:.3f}", round(tc, 2))
            except (TypeError, ValueError):
                pass
        pts: list[list[float]] = []
        for step in paths[0].get("steps", []):
            for pair in (step.get("polyline") or "").split(";"):
                if "," not in pair:
                    continue
                lng_s, lat_s = pair.split(",")[:2]
                p = [round(float(lat_s), 6), round(float(lng_s), 6)]
                if not pts or pts[-1] != p:
                    pts.append(p)
        result = pts or None
        cache[ck] = result
        _cache_put(AMAP_CACHE, ck, result)
        return result
    except Exception:
        return None


def _as_float(value, default: float | None = None) -> float | None:
    if value in (None, "", [], {}):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _transit_line_name(raw) -> str:
    """高德线路名清洗成“地铁3号线 / 公交12路 / 海珠有轨电车1号线 / APM线”。

    高德 line name 会带起讫站：正常是成对括号“地铁3号线(番禺广场--海傍)”，
    但也有不成对/嵌套/只剩尾段的（“地铁3号线--海傍)”“地铁3号线(番禺广场--海傍”）。
    先截掉第一个左括号及之后所有内容（不管闭没闭合），再去掉 --/—/- 后的站名尾巴，
    最后清掉残留右括号、压缩空白。
    """
    name = str(raw or "").strip()
    if not name:
        return ""
    name = re.split(r"[（(]", name, maxsplit=1)[0]
    name = re.sub(r"[-—–]{1,2}.*$", "", name)
    name = re.sub(r"[)）]", "", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name


def _rebuild_transit_summary(p: dict) -> dict:
    """按 lines/数字字段重拼公交摘要；用于清掉旧缓存里残留的脏线路名。"""
    raw_lines = list(p.get("lines") or [])
    lines = [_transit_line_name(x) for x in raw_lines]
    lines = [x for x in lines if x]
    summary = str(p.get("summary") or "")
    dirty = any(str(a) != b for a, b in zip(raw_lines, lines)) or len(lines) != len(raw_lines)
    dirty = dirty or bool(re.search(r"[（(）)]|--|—|–", summary))
    if not dirty:
        return p
    minutes = int(p.get("minutes") or 0)
    walk_m = p.get("walk_m") or 0
    cost = p.get("cost")
    transfers = max(0, len(lines) - 1) if lines else int(p.get("transfers") or 0)
    if not lines:
        # 没存 lines 的旧条目：至少把 summary 里的括号段和破折号尾巴清掉
        head, sep, rest = summary.partition("，")
        cleaned = _transit_line_name(head) if head else ""
        summary = (cleaned + (sep + rest if sep else "")) if cleaned else summary
        fixed = {**p, "lines": [], "summary": summary}
        return fixed
    bits: list[str] = ["→".join(lines), f"约{minutes}分钟", f"换乘{transfers}次"]
    if walk_m:
        bits.append(f"步行{int(round(float(walk_m)))}米")
    if cost is not None:
        bits.append(f"约¥{float(cost):g}")
    return {**p, "lines": lines, "transfers": transfers, "summary": "，".join(bits)}


def _parse_transit(first: dict) -> dict | None:
    """把高德 transits[0] 解析成紧凑结构；缺关键字段返回 None。"""
    if not isinstance(first, dict):
        return None
    try:
        minutes = int(round(float(first.get("duration") or 0) / 60))
    except (TypeError, ValueError):
        return None
    if minutes <= 0:
        return None
    walk_m = _as_float(first.get("walking_distance"), None)
    cost = _as_float(first.get("cost"), None)
    lines: list[str] = []
    for sg in first.get("segments") or []:
        if not isinstance(sg, dict):
            continue
        bus = sg.get("bus") if isinstance(sg.get("bus"), dict) else {}
        buslines = bus.get("buslines") if isinstance(bus.get("buslines"), list) else []
        if buslines:
            nm = _transit_line_name((buslines[0] or {}).get("name"))
            if nm:
                lines.append(nm)
            continue
        rw = sg.get("railway")
        if isinstance(rw, dict):
            nm = _transit_line_name(rw.get("name"))
            if nm:
                lines.append(nm)
        elif isinstance(rw, list) and rw:
            nm = _transit_line_name((rw[0] or {}).get("name") if isinstance(rw[0], dict) else "")
            if nm:
                lines.append(nm)
    if walk_m is None:
        # 部分响应只在各段 walking 里给距离，兜底累加
        total = 0.0
        for sg in first.get("segments") or []:
            if isinstance(sg, dict) and isinstance(sg.get("walking"), dict):
                total += _as_float(sg["walking"].get("distance"), 0.0) or 0.0
        walk_m = total or None
    transfers = max(0, len(lines) - 1)
    bits: list[str] = []
    if lines:
        bits.append("→".join(lines))
    bits.append(f"约{minutes}分钟")
    bits.append(f"换乘{transfers}次")
    if walk_m:
        bits.append(f"步行{int(round(walk_m))}米")
    if cost is not None:
        bits.append(f"约¥{cost:g}")
    summary = "，".join(bits)
    return {
        "minutes": minutes,
        "walk_m": int(round(walk_m)) if walk_m else 0,
        "cost": cost,
        "transfers": transfers,
        "lines": lines,
        "summary": summary,
        "ts": time.time(),
    }


def amap_transit(a: GeoPoint, b: GeoPoint, city: str) -> dict | None:
    """高德公交/地铁一体化规划（同城段）。

    - 命中 7 天内缓存直接返回，不联网；缓存键 ``transit:<lat,lng->lat,lng>``；
    - 无 key / 超时 / 状态异常 / 解析失败一律安静返回 None；
    - 只发起一次 1.6s 超时的请求，绝不让公交查询拖住整次规划。
    """
    ck = f"transit:{_pair_key(a, b)}"
    cache = _read_cache(AMAP_CACHE)
    hit = cache.get(ck)
    if isinstance(hit, dict):
        ts = hit.get("ts")
        try:
            fresh = ts is None or (time.time() - float(ts)) <= _TRANSIT_TTL_SECONDS
        except (TypeError, ValueError):
            fresh = False
        if fresh:
            fixed = _rebuild_transit_summary(hit)
            if fixed is not hit:
                _cache_put(AMAP_CACHE, ck, fixed)
            return fixed
    key = get("AMAP_API_KEY")
    if not key:
        return None
    try:
        ga = _wgs84_to_gcj02(a.lat, a.lng)
        gb = _wgs84_to_gcj02(b.lat, b.lng)
        r = requests.get(
            _AMAP_TRANSIT_URL,
            params={
                "key": key,
                "origin": f"{ga[1]:.6f},{ga[0]:.6f}",
                "destination": f"{gb[1]:.6f},{gb[0]:.6f}",
                "city": city or a.city or "",
                "cityd": city or b.city or "",
                "strategy": 0,
            },
            timeout=_TRANSIT_TIMEOUT,
        )
        data = r.json()
        if str(data.get("status")) != "1":
            return None
        transits = (data.get("route") or {}).get("transits") or []
        if not transits:
            return None
        parsed = _parse_transit(transits[0])
        if not parsed:
            return None
        _cache_put(AMAP_CACHE, ck, parsed)
        return parsed
    except Exception:
        return None


def road_segment(a: GeoPoint, b: GeoPoint) -> Segment:
    straight = haversine_km(a.lat, a.lng, b.lat, b.lng)
    km = straight * ROAD_FACTOR
    intercity = (a.city != b.city) and straight >= 25
    speed = INTERCITY_SPEED_KMH if intercity else URBAN_SPEED_KMH
    minutes = int(km / speed * 60) + (5 if not intercity else 25)
    walk_min = max(1, int(round(km / 5.0 * 60))) if (not intercity and km <= 1.5) else None
    seg = Segment(km=round(km, 1), minutes=minutes, intercity=intercity, walk_min=walk_min)
    real = _amap_driving_min(a, b, minutes)   # 配了高德key则用真实驾车时间（离谱值会被挡掉）
    if real:
        seg.minutes = real
        seg.source = "amap"
    seg.taxi_cost = cached_taxi_cost(a, b)
    return seg

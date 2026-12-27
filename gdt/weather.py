# 天气查询（open-meteo）与节假日出行提示
"""天气（open-meteo 免费无key）+ 法定节假日/客流预警。"""
from __future__ import annotations

import time
from datetime import date as date_cls, datetime

import requests

from .data_spots import CITY_CENTER

WEATHER_CN = {
    0: "晴 ☀️", 1: "多云 ⛅", 2: "局部多云 🌤", 3: "阴 ☁️",
    45: "雾 🌫", 48: "雾凇 🌫", 51: "小毛毛雨 🌦", 53: "毛毛雨 🌦", 55: "浓毛毛雨 🌦",
    61: "小雨 🌧", 63: "中雨 🌧", 65: "大雨 ⛈", 66: "冻雨 🌧", 67: "强冻雨 🌧",
    71: "小雪 ❄️", 73: "中雪 ❄️", 75: "大雪 ❄️", 77: "雪粒 ❄️",
    80: "阵雨 🌦", 81: "强阵雨 🌧", 82: "暴雨 ⛈",
    85: "阵雪 ❄️", 86: "强阵雪 ❄️", 95: "雷暴 ⛈", 96: "雷暴+冰雹 ⛈", 99: "强雷暴+冰雹 ⛈",
}

# 2026 年主要假期（预测口径，以国务院办公厅通知为准）
HOLIDAYS_2026: list[tuple[str, str, str]] = [
    ("2026-01-01", "2026-01-03", "元旦"),
    ("2026-02-15", "2026-02-23", "春节（预测）"),
    ("2026-04-04", "2026-04-06", "清明"),
    ("2026-05-01", "2026-05-05", "五一"),
    ("2026-06-19", "2026-06-21", "端午"),
    ("2026-09-25", "2026-09-27", "中秋"),
    ("2026-10-01", "2026-10-08", "国庆"),
    ("2027-01-01", "2027-01-03", "元旦"),
    ("2027-02-05", "2027-02-13", "春节（预测）"),
    ("2027-05-01", "2027-05-05", "五一"),
    ("2027-10-01", "2027-10-07", "国庆"),
]


def holiday_of(day: date_cls) -> str | None:
    for start, end, name in HOLIDAYS_2026:
        if start <= day.isoformat() <= end:
            return name
    return None


def crowd_level(day: date_cls) -> str:
    """只给基于日期的事实提示（节假日/周末/工作日），不做没有接口出处的客流评价。"""
    h = holiday_of(day)
    if h:
        return f"节假日·{h}（人流高峰，建议提前订票）"
    if day.weekday() >= 5:
        return "周末（出行高峰，建议提前订票、早点到）"
    return "工作日（人流较少）"


_FORECAST_TTL = 30 * 60      # 秒：一次抓 16 天，同城多日都用这一份
_CITY_FORECAST: dict[str, tuple[float, dict[str, dict]]] = {}


def _forecast(city: str, lat: float, lng: float) -> tuple[dict[str, dict] | None, str]:
    """抓某城未来 16 天的逐日预报，返回 ({日期: 指标}, 错误原因)。

    行程排 3 天，原来一天一次请求、每次都把 16 天预报重抓一遍（单次往返
    实测 3 秒级，4 天就是 13 秒）。一次抓齐再按日期取，天数再多也只有一次往返。
    """
    hit = _CITY_FORECAST.get(city)
    if hit and time.time() - hit[0] < _FORECAST_TTL:
        return hit[1], ""
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={"latitude": lat, "longitude": lng,
                    "daily": "weather_code,temperature_2m_max,temperature_2m_min,"
                             "precipitation_probability_max",
                    "timezone": "Asia/Shanghai", "forecast_days": 16},
            timeout=10)
        r.raise_for_status()
        d = r.json()["daily"]
        rows = {
            day: {"code": d["weather_code"][i],
                  "tmax": d["temperature_2m_max"][i],
                  "tmin": d["temperature_2m_min"][i],
                  "rain": d["precipitation_probability_max"][i] or 0}
            for i, day in enumerate(d["time"])
        }
        if not rows:
            return None, "接口没返回逐日数据"
        _CITY_FORECAST[city] = (time.time(), rows)
        return rows, ""
    except Exception as e:
        return None, str(e)[:60]


def city_weather(city: str, date_str: str | None = None) -> str:
    """某城市某日的天气预报文本（16 天内可用）。"""
    if city not in CITY_CENTER:
        return f"未收录城市“{city}”的坐标"
    lat, lng = CITY_CENTER[city]
    # 日期来自前端/模型，格式不对时给一句人话，别让 ValueError 冒到接口层
    try:
        target = datetime.strptime(date_str, "%Y-%m-%d").date() if date_str else datetime.now().date()
    except (TypeError, ValueError):
        return f"日期“{date_str}”看不懂，按 YYYY-MM-DD 说就行，例如 2026-11-01"
    days_needed = (target - datetime.now().date()).days + 1
    if days_needed > 16:
        return (f"📅 {city} {target}：超出16天预报范围（可临近出行再问我）。"
                f"当前时段 {target.month}月 广东普遍{'湿热多雨，留意台风' if target.month in (6,7,8,9) else '宜人'}。")
    rows, err = _forecast(city, lat, lng)
    if rows is None:
        return f"⚠ 天气查询失败（{err}），出行请查看天气 App"
    row = rows.get(target.isoformat())
    if row is None:
        # 过去的日期 / 接口没覆盖到的末尾：不要拿别的日子的天气冒充
        return (f"📅 {city} {target}：这一天不在当前预报范围内"
                "（只看未来 16 天，过去的日期请查天气 App）")
    code, tmax, tmin = row["code"], row["tmax"], row["tmin"]
    if tmax is None or tmin is None:
        return f"📅 {city} {target}：这一天的气温还没出预报，临近再看一次"
    wx = WEATHER_CN.get(code, f"天气代码{code}")
    rain = row["rain"]
    crowd = crowd_level(target)
    tips = []
    if rain >= 60:
        tips.append("降雨概率高：带伞，户外景点（海滩/登山）建议换成室内备选")
    if tmax >= 33:
        tips.append("高温：防晒补水，正午安排室内项目")
    if tmax <= 12:
        tips.append("偏冷：带外套")
    if code in (65, 80, 81, 82, 95, 96, 99):
        tips.append("有较强降雨/雷暴：关注景区临时闭园通知")
    tip = "；".join(tips)
    return (f"🌦 {city} {target}：{wx}，{tmin:g}~{tmax:g}℃，降雨概率 {rain}%\n"
            f"   客流：{crowd}" + (f"\n   建议：{tip}" if tip else ""))


# 天气要走一次 HTTP 往返（0.5~2s）。一次规划里 agent 的回复文本和右侧卡片
# 都要用同一份天气，各查一次等于白等一倍时间，所以缓存放在数据源这一层。
_CACHE: dict[tuple[str, str], tuple[float, str]] = {}
_TTL = 30 * 60          # 秒；半小时内天气数值不会变


def cached_weather(city: str, date_str: str | None = None) -> str:
    """带缓存的 city_weather。查失败的结果不写缓存，下次还能重试。"""
    key = (city, date_str or "")
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < _TTL:
        return hit[1]
    text = city_weather(city, date_str)
    if "查询失败" in text or text.lstrip().startswith("⚠"):
        return text
    _CACHE[key] = (time.time(), text)
    return text


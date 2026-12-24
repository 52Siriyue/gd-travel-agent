"""路线规划引擎：TSP 排序（最近邻 + 2-opt） + 自适应多日拆分 + 时间轴编排。

思路：
1. 把所有景点连同出发锚点当成一条路径，用最近邻构造、2-opt 优化，
   得到总里程尽量短的游览顺序；
2. 沿这条顺序切成用户要的天数，切点用动态规划选，让最长那天尽量短
   （每天容量 = 游玩时长 + 车程）；
3. 逐日排时间轴：09:00 出发，游玩 + 车程推进，跨过 12:30 自动插入午餐，
   收尾给晚餐建议；并产出跨城/需订票等提醒。
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field

from . import geo as _geo
from .data_food import city_food_line
from .data_spots import (CITY_CENTER, SPOTS, Spot, _TAG_ALIAS,
                         recommend, spots_by_location)
from .geo import GeoPoint, Segment, haversine_km, road_segment

DAY_START_MIN = 9 * 60          # 09:00 出发
LUNCH_AT_MIN = 12 * 60 + 30     # 过 12:30 自动安排午餐
LUNCH_LEN_MIN = 60
DINNER_AT_MIN = 17 * 60         # 之后收尾给晚餐建议
AUTO_TARGET_MIN = 8 * 60        # 自动分天的日容量（游玩+车程）
MIN_TARGET_MIN, MAX_TARGET_MIN = 150, 16 * 60

# 空档治理：当天两段安排之间空闲太久就是在浪费行程，需要提示 + 补位建议。
# 门槛设 2 小时——像"傍晚项目要等日落"这类一小时上下的等待，游客喝杯咖啡就过去了，
# 不值得占用行程卡的位置；真正扎眼的是半天没人管那种。
GAP_MIN = 120
GAP_SUGGEST_MIN = 120

# "傍晚/晚上更佳"只是建议，不是硬约束。为了等光线把白天整段空出来，
# 比白天去一趟更难看——潮州三个景点一天，广济桥标了"傍晚"，就从 10:47
# 一直空到 17:00，中间五个多小时没人管。所以给等待设上限：
# 等得起才等（离傍晚不到 3 小时，喝杯咖啡就过去了）；等不起就按当下排。
EVENING_WAIT_MAX = 180
NIGHT_ONLY_WAIT_MAX = 12 * 60   # 夜游船这类白天不运营，等一整天也认

# 行程节奏：紧凑（特种兵）/ 标准 / 从容（度假感）
PACE_TARGET_MIN = {"compact": 10 * 60 + 30, "standard": AUTO_TARGET_MIN, "relaxed": 6 * 60}
# 节奏也管早上几点动身：从容就别逼人七点半起床赶车
PACE_START_MIN = {"compact": 8 * 60 + 10, "standard": DAY_START_MIN, "relaxed": 9 * 60 + 40}
PACE_CN = {"compact": "紧凑", "standard": "标准", "relaxed": "从容"}

# 交通方式补全：只对同城段并发查高德公交/地铁，一次规划最多补 6 段；
# 整体最多等 3 秒，超时先出结果，没查到的段保持 transit=None。
TRANSIT_MAX_SEGMENTS = 6
TRANSIT_WAIT_SECONDS = 3.0
TRANSIT_WORKERS = 4

# 玩法季节窗口（tag → (起始月, 结束月)），跨年用 (11,2) 形式
SEASON_RULES: dict[str, tuple[int, int]] = {
    "漂流": (4, 10), "银杏": (11, 12), "红叶": (11, 12),
}


def fmt_hm(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


@dataclass
class Visit:
    spot: Spot
    arrive_min: int
    leave_min: int
    seg: Segment | None = None   # 从上一点过来的路段

    @property
    def arrive(self) -> str:
        return fmt_hm(self.arrive_min)

    @property
    def leave(self) -> str:
        return fmt_hm(self.leave_min)


WEEKDAY_CN = "一二三四五六日"


@dataclass
class Idle:
    """当天的一段空档：从 start_min 到 end_min 没有任何安排。"""
    start_min: int
    end_min: int
    before: str = ""                                # 空档之后接的景点（空=收尾）
    picks: list[dict] = field(default_factory=list)  # 补位建议

    @property
    def minutes(self) -> int:
        return self.end_min - self.start_min

    @property
    def span(self) -> str:
        return f"{fmt_hm(self.start_min)}-{fmt_hm(self.end_min)}"

    @property
    def hours_cn(self) -> str:
        m = self.minutes
        if m < 60:
            return f"{m}分钟"
        return f"{m // 60}小时{m % 60}分" if m % 60 else f"{m // 60}小时"


@dataclass
class DayPlan:
    index: int
    visits: list[Visit] = field(default_factory=list)
    km: float = 0.0
    cities: list[str] = field(default_factory=list)
    lunch: str = ""              # 午餐建议
    dinner: str = ""             # 晚餐建议
    date: str = ""               # YYYY-MM-DD（给了 start_date 才有）
    idles: list[Idle] = field(default_factory=list)   # 当天空档
    # 跨城转场落在两天交界：当天下午或傍晚在路上，次日重新开始游玩。
    # 不标出来的话，第 1 天 12:13 就结束了，看着像排漏了一整个下午。
    transfer_to: str = ""
    transfer_min: int = 0
    transfer_km: float = 0.0
    transfer_same_day: bool = False   # 当天就动身，还是第二天一早再走
    depart_min: int = 0               # 第 1 天从出发城市动身的时刻（没有跨城出发段就是 0）
    depart_from: str = ""             # 第 1 天从哪座城出发

    @property
    def date_label(self) -> str:
        """如 "11-01 周日"；无日期返回空串。"""
        if not self.date:
            return ""
        from datetime import datetime
        try:
            d = datetime.strptime(self.date, "%Y-%m-%d")
            return f"{d.month:02d}-{d.day:02d} 周{WEEKDAY_CN[d.weekday()]}"
        except ValueError:
            return self.date

    @property
    def route_label(self) -> str:
        """如 "广州→潮州"：出发段和当天转场都算进当天的走向。"""
        citys = list(self.cities)
        if self.depart_from and (not citys or citys[0] != self.depart_from):
            citys.insert(0, self.depart_from)
        if self.transfer_to and self.transfer_to not in citys:
            citys.append(self.transfer_to)
        return "→".join(citys)

    @property
    def start_time(self) -> str:
        if not self.visits:
            return "-"
        if self.depart_min:      # 跨城出发的那天，从动身时刻算起
            return fmt_hm(self.depart_min)
        return self.visits[0].arrive

    @property
    def end_min(self) -> int:
        """当天结束时刻。当天动身的转场算进来，次日一早走的就不算——否则
        21:00 收工再加 5 小时车程，等于让用户半夜赶路。"""
        if not self.visits:
            return 0
        return self.visits[-1].leave_min + (self.transfer_min if self.transfer_same_day else 0)

    @property
    def end_time(self) -> str:
        return fmt_hm(self.end_min) if self.visits else "-"

    @property
    def transfer_span(self) -> str:
        """如 "12:13-16:47"；没有转场返回空串。"""
        if not self.visits or not self.transfer_min:
            return ""
        leave = self.visits[-1].leave_min
        return f"{fmt_hm(leave)}-{fmt_hm(leave + self.transfer_min)}"


@dataclass
class Itinerary:
    days: list[DayPlan] = field(default_factory=list)
    total_km: float = 0.0
    ticket_total: float = 0.0
    food_budget: float = 0.0     # 用户明确指定的餐饮预算（元/人，全程合计）；0=未指定、不计餐饮
    warnings: list[str] = field(default_factory=list)
    book_spots: list[str] = field(default_factory=list)
    spots_input: list[str] = field(default_factory=list)
    start_date: str = ""
    pace: str = "standard"
    budget: float = 0.0   # 人均预算（元），0=未设置
    origin_city: str = ""   # 出发城市：第 1 天那段跨城车程从这儿算起
    origin_local: bool = False  # 用户明说"就在当地/不用管起点"：起点按首站城市算，行程书要标明
    # 起点地标坐标（WGS84，{city, lat, lng}）：华农等出发地用于首日首段；无则回退市中心
    origin_point: dict | None = None
    # 出行人群画像（显式说法优先、否则从景点/玩法推断，见 gdt/companion.py）
    companion: str = ""
    companion_info: dict = field(default_factory=dict)
    companion_prefs: dict = field(default_factory=dict)
    companion_note: str = ""
    companion_auto_pace: bool = False   # 当前节奏是人群适配自动调的（换人群时跟着回正）
    pace_user_set: bool = False         # 用户明确指定过节奏（改人群不覆盖）

    def spot_list(self) -> list[Spot]:
        return [v.spot for d in self.days for v in d.visits]


def _tsp_order(spots: list[Spot], start: GeoPoint) -> list[Spot]:
    """路径 TSP：最近邻构造 + 2-opt 精修（起终点不固定成环）。"""
    nodes: list[GeoPoint] = [start] + [GeoPoint(s.name, s.city, s.lat, s.lng) for s in spots]
    n = len(nodes)
    dist = [[haversine_km(nodes[i].lat, nodes[i].lng, nodes[j].lat, nodes[j].lng)
             for j in range(n)] for i in range(n)]

    # 最近邻
    order = [0]
    unseen = set(range(1, n))
    while unseen:
        cur = order[-1]
        nxt = min(unseen, key=lambda j: dist[cur][j])
        order.append(nxt)
        unseen.remove(nxt)

    def path_len(seq: list[int]) -> float:
        return sum(dist[seq[i]][seq[i + 1]] for i in range(len(seq) - 1))

    # 2-opt
    improved = True
    guard = 0
    while improved and guard < 60:
        improved, guard = False, guard + 1
        for i in range(1, n - 1):
            for k in range(i + 1, n):
                new = order[:i] + order[i:k + 1][::-1] + order[k + 1:]
                if path_len(new) + 1e-9 < path_len(order):
                    order, improved = new, True
    return [spots[i - 1] for i in order[1:]]


def _partition(seq: list[Spot], start: GeoPoint, target_min: int) -> list[list[Spot]]:
    """按日容量 target_min（游玩+车程分钟）贪心切分有序景点列表。"""
    days: list[list[Spot]] = []
    cur: list[Spot] = []
    acc = 0
    prev: GeoPoint = start
    for spot in seq:
        seg = road_segment(prev, GeoPoint(spot.name, spot.city, spot.lat, spot.lng))
        cost = spot.duration_h * 60 + seg.minutes
        if cur and acc + cost > target_min:
            days.append(cur)
            cur, acc = [], 0
        cur.append(spot)
        acc += cost
        prev = GeoPoint(spot.name, spot.city, spot.lat, spot.lng)
    if cur:
        days.append(cur)
    return days


def _partition_for_days(seq: list[Spot], start: GeoPoint, days: int) -> list[list[Spot]]:
    """把有序景点序列切成恰好 days 段，让最满的那天尽量不满。

    以前是二分日容量 + 贪心前缀切分：为了凑够用户要的天数，容量会被一路抬高，
    于是第一天塞到 11 小时、最后一天只剩一个景点。跨城行程最典型——第 1 天
    上午逛完广州、下午坐车到潮州、晚上再塞一座古城，第 2 天就只剩一个祠堂。
    改成 DP 直接优化"最满那天"的时长，天数不变，各天松紧更接近。

    每一段的车程是以"前一天最后一个景点"为锚点算的，锚点只由下标决定，
    所以按前缀做 DP 不会算错。
    """
    n = len(seq)
    if n == 0:
        return []
    if days <= 1:
        return [list(seq)]
    if days >= n:               # 天数比景点还多：一天一个，剩下的天由调用方处理
        return [[s] for s in seq]

    def pt(i: int) -> GeoPoint:
        s = seq[i]
        return GeoPoint(s.name, s.city, s.lat, s.lng)

    # load[i][j]：第 i..j 个景点放在同一天要花多少分钟（车程 + 游玩）
    load = [[0] * n for _ in range(n)]
    for i in range(n):
        acc = road_segment(start if i == 0 else pt(i - 1), pt(i)).minutes + int(seq[i].duration_h * 60)
        load[i][i] = acc
        for j in range(i + 1, n):
            acc += road_segment(pt(j - 1), pt(j)).minutes + int(seq[j].duration_h * 60)
            load[i][j] = acc

    INF = float("inf")
    dp = [[INF] * n for _ in range(days)]     # dp[k][j]：前 j+1 个景点分 k+1 天的最小"最满那天"
    cut = [[-1] * n for _ in range(days)]
    for j in range(n):
        dp[0][j] = load[0][j]
    for k in range(1, days):
        for j in range(k, n):
            best, arg = INF, -1
            for i in range(k, j + 1):        # 最后一天是 i..j，前面还要分 k 天
                v = max(dp[k - 1][i - 1], load[i][j])
                if v < best:
                    best, arg = v, i
            dp[k][j], cut[k][j] = best, arg

    groups: list[list[Spot]] = []
    j, k = n - 1, days - 1
    while k >= 0:
        i = 0 if k == 0 else cut[k][j]
        groups.append(list(seq[i:j + 1]))
        j, k = i - 1, k - 1
    return groups[::-1]


def _build_days(groups: list[list[Spot]], start: GeoPoint,
                start_date: str | None, warnings: list[str],
                fix_closed: bool = True, pace: str = "standard",
                anchors: dict[int, GeoPoint] | None = None,
                prefs: dict | None = None) -> list[DayPlan]:
    """排日期 → 处理每周闭馆冲突（组间对调） → 逐日排时间轴。

    fix_closed=False 时只提示不挪动：恢复存档要原样还原用户看到的那份行程，
    不能自作主张把景点换到别的天去。
    """
    from datetime import datetime, timedelta
    dates: list[str] = []
    if start_date and re.match(r"^\d{4}-\d{2}-\d{2}$", start_date):
        try:
            base = datetime.strptime(start_date, "%Y-%m-%d")
            dates = [(base + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(len(groups))]
        except ValueError:
            dates = []
    if dates:
        _fix_closed_groups(groups, dates, warnings, move=fix_closed)
    taken = {s.id for g in groups for s in g}   # 补位建议要排除已选景点
    # 每天从"昨晚落脚点"出发，第一天从出发城市出发。不能每天都从市中心算：
    # 那样第 2 天等于凭空从酒店打车回市中心再出发，里程虚高；
    # 更要命的是 insert_spot/remove_spot 一直用的是链式锚点，两边口径不同，
    # 加一个景点再撤回来，第 2 天的时刻和里程会跟着漂。
    days: list[DayPlan] = []
    for i, g in enumerate(groups):
        if anchors and i in anchors:
            # 前一天已抵达下一城，今天从该城出发
            day_start = anchors[i]
        elif days and days[-1].visits:
            p = days[-1].visits[-1].spot
            day_start = GeoPoint(p.name, p.city, p.lat, p.lng)
        else:
            day_start = start
        d = _schedule_day(g, day_start, i + 1, taken,
                          dates[i] if i < len(dates) else "", pace, prefs)
        days.append(d)
    for d, gd in zip(days, dates):
        d.date = gd
    return days


def _fix_closed_groups(groups: list[list[Spot]], dates: list[str],
                       warnings: list[str], move: bool = True) -> None:
    """闭馆冲突处理：优先与其它天的景点对调（挑时长最接近的）；调不动则提示。"""
    from datetime import datetime
    weekdays = [datetime.strptime(x, "%Y-%m-%d").weekday() for x in dates]
    fixed_note: list[str] = []
    w_name = "一二三四五六日"
    for gi, group in enumerate(groups):
        for spot in list(group):
            if spot not in group or weekdays[gi] not in spot.closed:
                continue
            candidates: list[tuple[float, int, Spot]] = []
            for gj, other in enumerate(groups):
                if gj == gi or weekdays[gj] in spot.closed:
                    continue
                for cand in other:
                    if weekdays[gi] not in cand.closed:
                        candidates.append((abs(cand.duration_h - spot.duration_h), gj, cand))
            if candidates and move:
                _, gj, cand = min(candidates, key=lambda x: x[0])
                group.remove(spot)
                groups[gj].remove(cand)
                group.append(cand)
                groups[gj].append(spot)
                fixed_note.append(f"↔ “{spot.name}”({spot.closed_str})已从第{gi+1}天"
                                  f"(周{w_name[weekdays[gi]]})调到第{gj+1}天")
            elif candidates:
                # 恢复存档时不挪位置，把可选的替代天告诉用户，让他自己决定
                _, gj, _ = min(candidates, key=lambda x: x[0])
                warnings.append(f"⚠ “{spot.name}”{spot.closed_str}，却排在第{gi+1}天"
                                f"(周{w_name[weekdays[gi]]})；想避开闭馆可以和第{gj+1}天"
                                f"(周{w_name[weekdays[gj]]})的景点对调")
            else:
                warnings.append(f"⚠ “{spot.name}”{spot.closed_str}，落在第{gi+1}天"
                                f"(周{w_name[weekdays[gi]]})，请改出发日期或删掉该景点")
    warnings.extend(fixed_note)


def _evening_rank(spot: Spot) -> int:
    """0=全天皆可 1=傍晚佳 2=夜游项目。夜间项目排到当天最后。"""
    if "晚上" in spot.best_time or "夜" in spot.best_time:
        return 2
    if "傍" in spot.best_time:
        return 1
    return 0


def _night_only(spot: Spot) -> bool:
    """只能夜里玩的项目：夜游船、灯光秀。白天根本不运营，早排没有意义。

    其余"傍晚更佳"的只是光线好看——广州塔、情侣路、古城白天照样能去，
    就不该为了等日落把人晾一下午。
    """
    return "夜游" in spot.name or bool({"游船", "灯光秀"} & set(spot.tags))


def _fmt_duration(minutes: int) -> str:
    if minutes < 60:
        return f"{minutes}分钟"
    return f"{minutes // 60}小时{minutes % 60}分" if minutes % 60 else f"{minutes // 60}小时"


def _num_g(value) -> str:
    try:
        return f"{float(value):g}"
    except (TypeError, ValueError):
        return str(value)


def transport_line(seg: Segment | None) -> str:
    """一段路的可选交通方式（🚇 公交地铁｜🚕 打车｜🚶 步行）。

    只展示真实拿到的字段：没有公交方案就不写 🚇，没有打车价就只写时长，
    超过 1.5km 不写步行；跨城段保持原高铁/驾车提示，不输出这一行。
    """
    if not seg or seg.intercity:
        return ""
    # 短途优先步行：1.5km 内且步行 ≤20 分钟时，步行比公交/打车更直接，去掉 🚇
    if seg.km and seg.km <= 1.5 and seg.walk_min is not None \
            and 0 < int(seg.walk_min) <= 20:
        walk = f"🚶 步行约{int(seg.walk_min)}分（{_num_g(round(float(seg.km), 1))}km）"
        if seg.minutes and seg.minutes > 0:
            taxi = f"🚕 打车约{int(seg.minutes)}分"
            if seg.taxi_cost is not None:
                taxi += f"·约¥{_num_g(seg.taxi_cost)}"
            return f"{walk}｜{taxi}"
        return walk
    parts: list[str] = []
    tr = getattr(seg, "transit", None)
    if isinstance(tr, dict) and tr:
        mins = tr.get("minutes")
        lines = tr.get("lines")
        if isinstance(lines, list) and lines:
            detail_bits: list[str] = ["→".join(str(x) for x in lines if str(x).strip())]
            transfers = tr.get("transfers")
            if transfers is None and len(lines) > 1:
                transfers = len(lines) - 1
            if transfers is not None:
                try:
                    detail_bits.append(f"换乘{int(transfers)}次")
                except (TypeError, ValueError):
                    pass
            walk_m = tr.get("walk_m")
            try:
                if walk_m and float(walk_m) > 0:
                    detail_bits.append(f"步行{int(round(float(walk_m)))}m")
            except (TypeError, ValueError):
                pass
            cost = tr.get("cost")
            if cost not in (None, "", []):
                detail_bits.append(f"约¥{_num_g(cost)}")
            detail = "，".join(x for x in detail_bits if x)
            if detail:
                try:
                    parts.append(f"🚇 公交地铁约{int(mins)}分（{detail}）" if mins is not None
                                 else f"🚇 公交地铁（{detail}）")
                except (TypeError, ValueError):
                    parts.append(f"🚇 公交地铁（{detail}）")
        elif tr.get("summary"):
            summ = str(tr.get("summary")).strip()
            if mins is not None:
                try:
                    parts.append(f"🚇 公交地铁约{int(mins)}分（{summ}）")
                except (TypeError, ValueError):
                    parts.append(f"🚇 公交地铁{summ}")
            else:
                parts.append(f"🚇 公交地铁{summ}")
    if seg.minutes and seg.minutes > 0:
        taxi = f"🚕 打车约{seg.minutes}分"
        if seg.taxi_cost is not None:
            taxi += f"·约¥{_num_g(seg.taxi_cost)}"
        parts.append(taxi)
    if seg.walk_min:
        parts.append(f"🚶 步行约{seg.walk_min}分")
    return "｜".join(parts)


def _weekday_of(date: str) -> int | None:
    """YYYY-MM-DD → 0=周一…6=周日；空日期或格式不对返回 None。"""
    from datetime import datetime
    if not date:
        return None
    try:
        return datetime.strptime(date, "%Y-%m-%d").weekday()
    except ValueError:
        return None


def _pick_for_gap(city: str, gap_min: int, taken: set[str],
                  anchor: GeoPoint | None = None, limit: int = 2,
                  date: str = "", prefs: dict | None = None) -> list[dict]:
    """给空档挑候选景点：同城、白天可去、装得下、没选过、离当前落脚点不远。

    排序看三件事——能不能把空档填满（大头）、顺路程度（车程越短越优先）、
    人群/偏好的契合分（亲子多推园林湿地、避开雷点），避免给市区两小时的空档
    推荐 60 公里外的郊野公园。
    """
    usable = gap_min - 45          # 预留往返车程
    if gap_min < GAP_SUGGEST_MIN or usable < 60:
        return []
    wd = _weekday_of(date)         # 当天闭馆的别推荐，去了也是关门
    cands: list[tuple[float, dict]] = []
    for s in SPOTS:
        if s.city != city or s.id in taken or _evening_rank(s):
            continue          # 傍晚/夜间项目不适合填白天空档
        if wd is not None and wd in s.closed:
            continue
        dur = int(s.duration_h * 60)
        if dur > usable:
            continue
        km = 0.0
        if anchor is not None:
            km = haversine_km(anchor.lat, anchor.lng, s.lat, s.lng)
            if km > 30:           # 空档补位讲究顺路，30 公里外就不推荐了
                continue
        pscore = 0.0
        if prefs:
            from .companion import score_spot
            pscore = score_spot(s, prefs)
            if pscore <= -50:     # 踩了该人群/偏好的雷点，不往空档里推
                continue
        score = dur / usable - km / 120 + (0.12 if s.ticket == 0 else 0) + pscore * 0.06
        cands.append((score, {"name": s.name, "id": s.id, "duration_h": s.duration_h,
                              "ticket": s.ticket_str, "tags": list(s.tags[:2]),
                              "need_book": s.need_book, "km": round(km, 1)}))
    cands.sort(key=lambda x: -x[0])
    return [c[1] for c in cands[:limit]]


def _add_idle(day: DayPlan, start_min: int, end_min: int, before: str,
              taken: set[str], city: str, anchor: GeoPoint | None = None,
              date: str = "", prefs: dict | None = None,
              allow_picks: bool = True) -> None:
    """登记一段空档；结束时间不晚于 19:00 且允许时才推荐补景点。

    从容节奏（relaxed）允许留白，不生成“可加：xxx”候选。
    """
    gap = end_min - start_min
    if gap < GAP_MIN:
        return
    picks = (_pick_for_gap(city, gap, taken, anchor, date=date, prefs=prefs)
             if allow_picks and end_min <= 19 * 60 else [])
    day.idles.append(Idle(start_min=start_min, end_min=end_min, before=before, picks=picks))


def _lunch_food_line(anchor_spot: Spot, current_spot: Spot | None = None) -> str:
    """午餐按上午最后一站所在区/最近街区推荐；跨城到达新城市时以当前城市为准。"""
    a = anchor_spot
    if current_spot is not None and current_spot.city != a.city:
        a = current_spot
    return city_food_line(a.city, district=getattr(a, "district", ""),
                          lat=getattr(a, "lat", None), lng=getattr(a, "lng", None))


def _dinner_food_line(day: DayPlan) -> str:
    """晚餐按傍晚/夜游所在区或离它们最近的街区推荐（多个锚点取离最近街区的）。"""
    if not day.visits:
        return ""
    city = day.visits[-1].spot.city
    anchors: list[dict] = []
    for v in day.visits:
        sp = v.spot
        if sp.city != city:
            continue
        if v.leave_min >= DINNER_AT_MIN or _evening_rank(sp):
            anchors.append({"district": getattr(sp, "district", ""),
                            "lat": getattr(sp, "lat", None),
                            "lng": getattr(sp, "lng", None)})
    if not anchors:
        sp = day.visits[-1].spot
        anchors.append({"district": getattr(sp, "district", ""),
                        "lat": getattr(sp, "lat", None),
                        "lng": getattr(sp, "lng", None)})
    return city_food_line(city, 4, meal="dinner", skip=3, anchors=anchors)


def _schedule_day(day_spots: list[Spot], start: GeoPoint, index: int,
                  taken: set[str] | None = None, date: str = "",
                  pace: str = "standard", prefs: dict | None = None) -> DayPlan:
    day = DayPlan(index=index)
    taken = taken if taken is not None else {s.id for s in day_spots}
    # 夜间项目（珠江夜游/灯光秀等）稳定地挪到当天压轴
    day_spots = sorted(day_spots, key=_evening_rank)
    t = PACE_START_MIN.get(pace, DAY_START_MIN)   # 动身时间随节奏走
    lunch_done = False
    prev: GeoPoint = start
    prev_end = t
    for spot in day_spots:
        seg = road_segment(prev, GeoPoint(spot.name, spot.city, spot.lat, spot.lng))
        t += seg.minutes
        rank = _evening_rank(spot)
        if rank:  # 傍晚/夜游项目本来不早于 17:00 / 18:30 开始
            earliest = 17 * 60 if rank == 1 else 18 * 60 + 30
            wait = earliest - t
            # 但只等得起才等：夜游船等到天黑是必须的，其余只是光线更好。
            # 等太久就按当下排，把这段白天让给行程本身或空档补位。
            if 0 < wait <= (NIGHT_ONLY_WAIT_MAX if _night_only(spot) else EVENING_WAIT_MAX):
                t = earliest
        # 车程之外还空着的那段，就是真正的空档
        wait_from = prev_end
        wait_to = t - seg.minutes
        if wait_to - wait_from >= GAP_MIN:
            _add_idle(day, wait_from, wait_to, spot.name, taken, spot.city, prev, date, prefs,
                      allow_picks=(pace != "relaxed"))
        if not lunch_done and LUNCH_AT_MIN - 30 <= t <= 14 * 60 + 30 and not _night_only(spot):
            # 夜游船之前排午饭没意义；但"傍晚更佳"的项目现在可能白天就排了，
            # 饭点跨过去一样要给饭。提前半小时放行——12:11 到古城再逛三小时，
            # 饭点就整个被跳过去了。午餐按上午最后一站所在区/最近街区选。
            lunch_anchor = day.visits[-1].spot if day.visits else spot
            day.lunch = _lunch_food_line(lunch_anchor, spot)
            t += LUNCH_LEN_MIN
            lunch_done = True
        leave = t + int(spot.duration_h * 60)
        day.visits.append(Visit(spot=spot, arrive_min=t, leave_min=leave, seg=seg))
        day.km += seg.km
        t = leave
        prev_end = leave
        prev = GeoPoint(spot.name, spot.city, spot.lat, spot.lng)
    # 午餐兜底：白天被空档或夜游项目隔开时，前面那段逻辑会漏掉午餐。
    # 只有"上午已经有安排"才需要排午饭；下午才开玩的当天由空档提示自行解决。
    if not lunch_done and day.visits and day.visits[0].arrive_min <= LUNCH_AT_MIN:
        day.lunch = _lunch_food_line(day.visits[0].spot)
    if day.visits and day.visits[-1].leave_min >= DINNER_AT_MIN:
        day.dinner = _dinner_food_line(day)
    day.cities = list(dict.fromkeys(v.spot.city for v in day.visits))
    return day


def _decorate(it: Itinerary, groups: list[list[Spot]], start: GeoPoint,
              prefs: dict | None = None) -> None:
    """排完时间轴之后的收尾：跨城转场、出发段、收尾空档。

    plan_route、加景点、撤景点都走这一条，否则同一份行程加一个景点之后，
    转场那行会消失、当天的结束时间也跟着缩回去。
    """
    # 每次都从头算，先清掉上一轮的装饰：撤掉跨城那段之后旧标记不能还挂着
    for d in it.days:
        d.transfer_to, d.transfer_min, d.transfer_km = "", 0, 0.0
        d.transfer_same_day = False
        d.depart_min = 0
        d.depart_from = ""
        d.idles = [x for x in d.idles if x.before]     # 收尾空档待会儿重算
        if d.visits:
            d.dinner = _dinner_food_line(d)
            if d.lunch.startswith("路上解决"):
                d.lunch = _lunch_food_line(d.visits[0].spot)

    # 跨城转场有两种排法：当天下午就动身，或次日一早走。先按"次日一早"看每天
    # 收工时间：赶得上的情况改为当天转场，次日从新城出发。
    # 第 1 天写着"12:13 转场潮州"，第 2 天又从广州塔跑一遍 400 公里。
    trans = _plan_transfers(it.days)
    anchors = {i + 1: _city_point(t["to"]) for i, t in trans.items() if t["same_day"]}
    if anchors:
        it.days = _build_days(groups, start, it.start_date or None, [],
                              fix_closed=False, pace=it.pace, anchors=anchors, prefs=prefs)
    for i, t in trans.items():
        a = it.days[i]
        if not a.visits:
            continue
        a.transfer_to, a.transfer_min, a.transfer_km = t["to"], t["min"], t["km"]
        a.transfer_same_day = t["same_day"]
        if t["same_day"]:
            a.dinner = city_food_line(t["to"], 4, meal="dinner", skip=3)
            a.km = round(a.km + t["km"], 1)   # 次日那段已换成新城市内路，跨城这段记在今天
            leave = a.visits[-1].leave_min
            if a.lunch and leave <= 13 * 60 + 30 and leave + t["min"] >= 13 * 60:
                a.lunch = "路上解决，上车前在车站先吃"   # 饭点正卡在大巴/高铁上
    for d in it.days:
        leg = depart_leg(it, d)
        if leg:      # 第 1 天上午在路上：动身时刻纳入当天起止，午饭改成路上解决
            d.depart_min = max(d.visits[0].arrive_min - leg["minutes"], 0)
            d.depart_from = leg["from"]
            if d.lunch and d.visits[0].arrive_min >= 13 * 60 + 30:
                d.lunch = f"{leg['from']}出发前先吃，或车上解决"
    # 收尾空档：最后一个景点结束较早且不安排当天转场时，把 19:00 前剩余时间记为空档，
    # 并给出可补充的景点。before="" 表示当天最后一段。
    taken = {v.spot.id for d in it.days for v in d.visits}
    for d in it.days:
        if not d.visits or d.transfer_same_day:
            continue
        last = d.visits[-1]
        free_from = last.leave_min
        if free_from + GAP_SUGGEST_MIN > 19 * 60:
            continue
        _add_idle(d, free_from, 19 * 60, "", taken, last.spot.city,
                  GeoPoint(last.spot.name, last.spot.city, last.spot.lat, last.spot.lng),
                  d.date, prefs, allow_picks=(it.pace != "relaxed"))


def _gap_prefs(it: Itinerary) -> dict | None:
    """行程上的人群/偏好折算成空档补位的过滤与加分参数（没画像时返回 None）。"""
    if not getattr(it, "companion_info", None) and not getattr(it, "companion_prefs", None):
        return None
    from .companion import gap_prefs
    return gap_prefs(it)


def _enrich_transit(it: Itinerary, wait_seconds: float | None = None) -> None:
    """给最终行程的同城段并发补公交/打车信息（最多 6 段，整体最多等 3 秒）。

    纯几何计算（TSP/DP）不联网；只有这里对已经排好的 Visit.seg 补全：
    - 打车：读驾车响应顺手缓存的 taxi_cost，读不到就只保留驾车分钟；
    - 公交：ThreadPoolExecutor 并发调高德 amap_transit，单请求 1.6s 超时；
    - 超时先出结果，没来得及返回的段保持 transit=None，不影响行程。
    """
    if wait_seconds is None:
        wait_seconds = TRANSIT_WAIT_SECONDS
    cache = _geo._read_cache(_geo.AMAP_CACHE)
    tasks: list[tuple[Segment, GeoPoint, GeoPoint, str]] = []
    seen: set[str] = set()
    prev: GeoPoint | None = None
    for di, d in enumerate(it.days):
        if di == 0:
            city = it.origin_city if it.origin_city in CITY_CENTER else (
                d.cities[0] if d.cities else (d.visits[0].spot.city if d.visits else ""))
            if city in CITY_CENTER:
                op = getattr(it, "origin_point", None)
                if isinstance(op, dict) and op.get("city") == city:
                    try:
                        lat, lng = float(op["lat"]), float(op["lng"])
                        prev = GeoPoint(f"{city}出发地", city, lat, lng)
                    except (KeyError, TypeError, ValueError):
                        lat, lng = CITY_CENTER[city]
                        prev = GeoPoint(f"{city}市中心", city, lat, lng)
                else:
                    lat, lng = CITY_CENTER[city]
                    prev = GeoPoint(f"{city}市中心", city, lat, lng)
            elif d.visits:
                p = d.visits[0].spot
                prev = GeoPoint(p.name, p.city, p.lat, p.lng)
        else:
            pday = it.days[di - 1]
            if pday.visits:
                p = pday.visits[-1].spot
                prev = GeoPoint(p.name, p.city, p.lat, p.lng)
            elif d.visits:
                p = d.visits[0].spot
                prev = GeoPoint(p.name, p.city, p.lat, p.lng)
        for v in d.visits:
            b = GeoPoint(v.spot.name, v.spot.city, v.spot.lat, v.spot.lng)
            seg = v.seg
            if seg is not None and not seg.intercity:
                a = prev
                # 跨城当天转场后，次日第一段可能已从新城中心起算（seg 是市内段），
                # 但上一天的落脚点还在旧城；这里按新城中心对齐，避免拿错起点查公交。
                if a is not None and a.city != b.city and v.spot.city in CITY_CENTER:
                    lat, lng = CITY_CENTER[v.spot.city]
                    a = GeoPoint(f"{v.spot.city}市中心", v.spot.city, lat, lng)
                if a is not None:
                    pair = _geo._pair_key(a, b)
                    if seg.taxi_cost is None:
                        tc = cache.get(f"taxi:{pair}")
                        if isinstance(tc, (int, float)) and not isinstance(tc, bool) and tc > 0:
                            seg.taxi_cost = float(tc)
                    if seg.transit is None and pair not in seen \
                            and len(tasks) < TRANSIT_MAX_SEGMENTS:
                        seen.add(pair)
                        tasks.append((seg, a, b, v.spot.city))
            prev = b
    if not tasks:
        return
    ex = ThreadPoolExecutor(max_workers=min(TRANSIT_WORKERS, len(tasks)))
    futs = {ex.submit(_geo.amap_transit, a, b, city): seg for seg, a, b, city in tasks}
    done, not_done = wait(futs, timeout=max(0.01, float(wait_seconds)))
    for f in done:
        try:
            res = f.result()
        except Exception:
            res = None
        if isinstance(res, dict):
            futs[f].transit = res
    for f in not_done:
        f.cancel()
    ex.shutdown(wait=False)


def _finalize(it: Itinerary, day_groups: list[list[Spot]], start: GeoPoint,
              start_date: str | None, budget: float = 0.0,
              fix_closed: bool = True, enrich_transit: bool = True,
              food_budget: float = 0.0) -> Itinerary:
    """天数分组 → 排时间轴 → 23:00 硬上限 → 汇总 → 校验。

    plan_route 靠 TSP 加 DP 算出分组，rebuild_itinerary 直接拿到分组，
    两者的后半段完全一样，抽出来免得改一处漏一处。
    """
    if start_date and re.match(r"^\d{4}-\d{2}-\d{2}$", start_date):
        it.start_date = start_date
    it.origin_city = start.city
    prefs = _gap_prefs(it)
    it.days = _build_days(day_groups, start, start_date, it.warnings,
                          fix_closed=fix_closed, pace=it.pace, prefs=prefs)
    _decorate(it, day_groups, start, prefs=prefs)
    # 兜底：任何一天不允许排过 23:00 —— 放不下的景点移出并说明
    hard_cap = 23 * 60
    dropped_any = False
    for d in it.days:
        over = [v for v in d.visits if v.leave_min > hard_cap]
        if over:
            keep = [v for v in d.visits if v.leave_min <= hard_cap]
            dropped = [v.spot.name for v in over]
            d.visits = keep
            if not keep:
                d.visits = over[:1]     # 至少保留一个，避免空天
                dropped = dropped[1:]
            if dropped:
                dropped_any = True
                it.warnings.append(
                    f"⚠ 一天塞不下：“{'、'.join(dropped)}”已移出行程"
                    f"（想全玩请增加天数，或让我换个组合）")
            d.km = round(sum((v.seg.km if v.seg else 0) for v in d.visits), 1)
    if dropped_any:      # 移走了景点，转场和空档得按剩下的重新算一遍
        _decorate(it, [[v.spot for v in d.visits] for d in it.days], start, prefs=prefs)
    it.total_km = round(sum(d.km for d in it.days), 1)
    it.ticket_total = sum(v.spot.ticket for d in it.days for v in d.visits)
    # 餐饮只在用户明确给出预算时计入
    it.food_budget = round(float(food_budget or 0.0), 2)
    it.book_spots = [v.spot.name for d in it.days for v in d.visits if v.spot.need_book]

    for d in it.days:
        if len(d.cities) > 1:
            it.warnings.append(
                f"⚠ 第{d.index}天跨城（{'→'.join(d.cities)}）：建议当晚住 {d.cities[-1]}，"
                f"次日行程更顺。")
    all_cities = list(dict.fromkeys(c for d in it.days for c in d.cities))
    if len(it.days) > 1:
        if len(all_cities) > 1:
            it.warnings.append(
                f"🏠 多城联游（{'→'.join(all_cities)}）：建议每晚住当天最后一站所在城市；"
                f"跨城大段优先高铁/城际，比自驾省时。")
        elif all_cities:
            it.warnings.append(f"🏠 住宿建议：全程可固定住 {all_cities[0]}，往返更省心。")
    _validate(it, budget)
    if enrich_transit:
        _enrich_transit(it)
        if it.budget > 0:
            # 公交票价/打车参考是补全后才拿到的，核查行要按真实交通口径重算
            refresh_budget_check(it)
    return it


def rebuild_itinerary(groups: list[list[Spot]], start_date: str = "",
                      pace: str = "standard", budget: float = 0.0,
                      origin_city: str = "", origin_local: bool = False,
                      origin_point: dict | None = None,
                      companion: str = "", companion_info: dict | None = None,
                      companion_prefs: dict | None = None, companion_note: str = "",
                      companion_auto_pace: bool = False,
                      pace_user_set: bool = False,
                      enrich_transit: bool = True,
                      food_budget: float = 0.0) -> Itinerary:
    """按"第几天有哪些景点"的明确分组重建行程，用于从存档恢复。

    恢复时不能跑 TSP、也不能重新分天：用户已经看过、也已经手动加过撤过的
    行程，一重新排序就变样了，那等于把人家改过的东西覆盖掉。这里只重算
    时间轴、里程、门票这些派生数据。
    """

    groups = [list(g) for g in groups]
    flat = [s for g in groups for s in g]
    if not flat:
        raise ValueError("行程是空的，没有可恢复的景点")
    pace = pace if pace in PACE_TARGET_MIN else "standard"
    # 出发锚点沿用 plan_route 的默认口径（第 1 天第一个景点所在城市中心），
    # 这样恢复出来的时间轴和最初规划时一致。存档里带了出发城市就照存档走——
    # "从广州出发去潮州"这种行程，第 1 天第一个景点在潮州，光看景点会以为
    # 从潮州起手，第 1 天早上那段跨城车程就凭空消失了。
    city_count: dict[str, int] = {}
    for s in flat:
        city_count[s.city] = city_count.get(s.city, 0) + 1
    if origin_city in CITY_CENTER:
        major = origin_city
    else:
        major = flat[0].city if flat[0].city in CITY_CENTER else max(city_count, key=city_count.get)
    lat, lng = CITY_CENTER.get(major, (23.13, 113.26))
    start = GeoPoint(f"{major}市中心", major, lat, lng)
    saved_point: dict | None = None
    if isinstance(origin_point, dict):
        try:
            plat, plng = float(origin_point["lat"]), float(origin_point["lng"])
            pcity = str(origin_point.get("city") or major)
        except (KeyError, TypeError, ValueError):
            plat = plng = None
            pcity = ""
        if plat is not None and plng is not None and pcity in CITY_CENTER \
                and (not origin_city or origin_city not in CITY_CENTER or origin_city == pcity):
            major = pcity
            start = GeoPoint(f"{major}出发地", major, plat, plng)
            saved_point = {"city": pcity, "lat": plat, "lng": plng}

    it = Itinerary(spots_input=[s.name for s in flat], pace=pace, budget=budget,
                   food_budget=float(food_budget or 0.0), origin_point=saved_point)
    # 存档里 origin_local=True 时 origin 字段存的就是首站城市，两者可以同时有
    it.origin_local = bool(origin_local)
    # 人群画像元数据要在 _finalize 之前挂上：空档补位会按它挑候选
    it.companion = companion
    it.companion_info = dict(companion_info or {})
    it.companion_prefs = dict(companion_prefs or {})
    it.companion_note = companion_note
    it.companion_auto_pace = bool(companion_auto_pace)
    it.pace_user_set = bool(pace_user_set)
    return _finalize(it, groups, start, start_date or "", budget, fix_closed=False,
                     enrich_transit=enrich_transit, food_budget=food_budget)


def plan_route(spots: list[Spot], days: int | None = None,
               start_city: str | None = None, start_date: str | None = None,
               pace: str = "standard", start_point: GeoPoint | None = None,
               budget: float = 0.0, companion: str = "",
               companion_info: dict | None = None,
               companion_prefs: dict | None = None,
               enrich_transit: bool = True,
               food_budget: float = 0.0) -> Itinerary:
    """主入口：输入去重后的景点列表，输出多日行程。

    days: 指定天数；None 时按日容量自动估算。
    start_city: 出发城市（默认取景点数量最多的城市中心）。
    start_date: 出发日期 YYYY-MM-DD（可选，用于每日日期/天气/车次联动）。
    pace: 节奏 compact(紧凑10.5h/天) / standard(8h) / relaxed(从容6h)。
    start_point: 显式出发锚点（如区县质心），优先于 start_city。
    """
    if not spots:
        raise ValueError("景点列表为空")
    pace = pace if pace in PACE_TARGET_MIN else "standard"
    # 去重
    uniq: dict[str, Spot] = {}
    for s in spots:
        uniq.setdefault(s.id, s)
    spots = list(uniq.values())

    city_count: dict[str, int] = {}
    for s in spots:
        city_count[s.city] = city_count.get(s.city, 0) + 1
    # 出发城市默认取"最先点名的那个景点所在市"，而不是景点最多的市。
    # 按数量定的话，"广州塔 + 潮州三个景点"会从潮州起手，第 1 天 09:17 人还在
    # 广州就被排到韩文公祠门口；数量多只说明那城玩得细，不说明从哪出发。
    major_city = (spots[0].city if spots[0].city in CITY_CENTER
                  else max(city_count, key=city_count.get))
    if start_city and start_city in CITY_CENTER:
        major_city = start_city
    if start_point is not None:
        start = start_point
        major_city = start_point.city
    else:
        start = _city_point(major_city)

    it = Itinerary(spots_input=[s.name for s in spots], pace=pace,
                   food_budget=float(food_budget or 0.0))
    if start_point is not None:
        it.origin_point = {"city": start_point.city, "lat": float(start_point.lat),
                           "lng": float(start_point.lng)}
    it.companion = companion
    it.companion_info = dict(companion_info or {})
    it.companion_prefs = dict(companion_prefs or {})
    seq = _tsp_order(spots, start)

    if days and days > 0:
        day_groups = _partition_for_days(seq, start, days)
        # 天数被用户锁死之后，节奏只剩下"每天排多满"这一个出口。
        # 从容节奏装不下时得明说，否则用户把下拉框从标准拨到从容，行程一点没变。
        pace_cap = PACE_TARGET_MIN[pace]
        need_days = len(_partition(seq, start, pace_cap))
        if need_days > days and pace != "compact":
            if pace == "relaxed":
                # “从容节奏”和“会更赶”不能同框：从容装不下时给柔和建议，
                # 让用户自己决定撤点或加天，而不是一边说从容一边催着赶路。
                it.warnings.append(
                    f"💡 按从容节奏（每天约 {pace_cap // 60} 小时）这 {len(spots)} 个景点"
                    f"建议排 {need_days} 天；你定了 {days} 天，想更松可以撤掉一个点，"
                    f"或者增加一天。")
            else:
                it.warnings.append(
                    f"⚠ 按{PACE_CN[pace]}节奏（每天约 {pace_cap // 60} 小时）这 {len(spots)} 个景点"
                    f"要 {need_days} 天，你定了 {days} 天，所以每天会比这个节奏更赶。")
        if len(day_groups) > days:
            it.warnings.append(
                f"⚠ 行程偏满：{len(spots)} 个景点至少需要 {len(day_groups)} 天，"
                f"已按 {days} 天硬排（每天较赶），建议删减景点或增加天数。")
            # 硬压成 days 天：把最后多出来的天并进前一天
            merged: list[list[Spot]] = []
            for g in day_groups:
                if len(merged) < days:
                    merged.append(g)
                else:
                    merged[-1].extend(g)
            day_groups = merged
        elif len(day_groups) < days:
            # 景点比天数少时再多拆只会拆出空天，退回按实际天数出。
            # 提示里必须写真实天数，否则界面显示 2 天、文案说"拆为 4 天"，自相矛盾。
            it.warnings.append(
                f"✓ 天数充裕：{len(spots)} 个景点按 {len(day_groups)} 天排更从容。"
                f"想用满 {days} 天就再加几个景点。")
    else:
        day_groups = _partition(seq, start, PACE_TARGET_MIN[pace])

    return _finalize(it, day_groups, start, start_date, budget,
                     enrich_transit=enrich_transit, food_budget=food_budget)


def _insert_best(base: list[Spot], spot: Spot, start: GeoPoint) -> list[Spot]:
    """把 spot 插进已有顺序里"多绕的路最少"的那个位置，其余景点先后不动。

    加一个景点不该让当天其它景点的顺序也跟着换——用户已经看过这条行程了。
    顺带一个好处：加错了再撤回能精确回到原样（顺序一动，时刻就跟着漂）。
    """
    if not base:
        return [spot]

    def pt(x):
        return (x.lat, x.lng)

    pts = [pt(start)] + [pt(s) for s in base]
    new = pt(spot)
    best_i, best_extra = len(base), None
    for i in range(len(base) + 1):
        a = pts[i]
        extra = haversine_km(a[0], a[1], new[0], new[1])
        if i + 1 < len(pts):
            b = pts[i + 1]
            extra += haversine_km(new[0], new[1], b[0], b[1])
            extra -= haversine_km(a[0], a[1], b[0], b[1])
        if best_extra is None or extra < best_extra:
            best_extra, best_i = extra, i
    return base[:best_i] + [spot] + base[best_i:]


def insert_spot(it: Itinerary, day_index: int, spot: Spot) -> tuple[Itinerary, str]:
    """把某个景点塞进指定的那一天，只重排那天，其余天原样不动。

    空档补位用：用户已经看过整条行程了，点"加进行程"只是想把某段空档填上，
    如果整条重算，第二天的安排可能被打散到别的天，反而不可预期。
    """

    idx = day_index - 1
    if not (0 <= idx < len(it.days)):
        raise ValueError(f"行程只有 {len(it.days)} 天，没有第 {day_index} 天")
    if any(v.spot.id == spot.id for d in it.days for v in d.visits):
        raise ValueError(f"“{spot.name}”已经在行程里了")
    day = it.days[idx]
    wd = _weekday_of(day.date)
    if wd is not None and wd in spot.closed:
        # 闭馆日硬塞进去，用户到了门口才发现关门，比什么都难看
        alt = next((d for d in it.days if d.index != day.index
                    and _weekday_of(d.date) not in spot.closed), None)
        hint = f"，可以放到第 {alt.index} 天（{alt.date_label}）" if alt else "，换一天再加"
        raise ValueError(f"“{spot.name}”{spot.closed_str}，第 {day.index} 天"
                         f"（{day.date_label}）正好关门{hint}")

    # 出发锚点：第一天从城里出发，之后从昨晚住的地方出发
    prev_visits = it.days[idx - 1].visits if idx > 0 else []
    if prev_visits:
        p = prev_visits[-1].spot
        start = GeoPoint(p.name, p.city, p.lat, p.lng)
    else:
        lat, lng = CITY_CENTER.get(spot.city, (23.13, 113.26))
        start = GeoPoint(f"{spot.city}市中心", spot.city, lat, lng)

    day_spots = [v.spot for v in day.visits]
    ordered = _insert_best(day_spots, spot, start)   # 插到最省路的位置，不打散原有顺序
    taken = {v.spot.id for d in it.days for v in d.visits} | {spot.id}
    cp = _gap_prefs(it)
    new_day = _schedule_day(ordered, start, day.index, taken, day.date, it.pace, cp)
    new_day.date = day.date
    if new_day.visits and new_day.visits[-1].leave_min > 23 * 60:
        raise ValueError(
            f"塞不下：“{spot.name}”会让第 {day.index} 天排到 "
            f"{new_day.visits[-1].leave}，换一个短一点的景点，或加一天")

    it.days[idx] = new_day
    # 其它天的补位建议里要去掉这个刚加进去的景点，否则会推荐已经排过的
    for d in it.days:
        if d is new_day:
            continue
        for x in d.idles:
            x.picks = [p for p in x.picks if p.get("id") != spot.id]
    # 多加一个景点可能让当天收不了那么早，跨城转场那行得跟着重算
    _decorate(it, [[v.spot for v in d.visits] for d in it.days], _origin_of(it), prefs=cp)
    for d in it.days:
        for x in d.idles:
            if x.before:
                continue
            x.picks = [p for p in x.picks if p.get("id") != spot.id]
    it.total_km = round(sum(d.km for d in it.days), 1)
    it.ticket_total = sum(v.spot.ticket for d in it.days for v in d.visits)
    it.book_spots = [v.spot.name for d in it.days for v in d.visits if v.spot.need_book]
    if spot.name not in it.spots_input:
        it.spots_input.append(spot.name)
    return it, f"已把“{spot.name}”加进第 {day.index} 天（{new_day.start_time}-{new_day.end_time}）"


def remove_spot(it: Itinerary, day_index: int, spot_id: str) -> tuple[Itinerary, str]:
    """把某个景点从行程里撤掉，只重算时间轴，不重新挑景点。

    和 insert_spot 配对：加错了要能撤回来。撤掉之后那天重新出现空档，
    补位建议会把刚撤的景点再列出来，等于天然给了一个"加回来"的入口。
    如果撤完那天一个景点都不剩，就把整天移除，后面的天依次前移（各自的日期不变）。
    """

    idx = day_index - 1
    if not (0 <= idx < len(it.days)):
        raise ValueError(f"行程只有 {len(it.days)} 天，没有第 {day_index} 天")
    day = it.days[idx]
    hit = next((v.spot for v in day.visits if v.spot.id == spot_id), None)
    if hit is None:
        raise ValueError("这一天里没有这个景点")

    groups = [[v.spot for v in d.visits] for d in it.days]
    dates = [d.date for d in it.days]
    groups[idx] = [s for s in groups[idx] if s.id != spot_id]
    day_dropped = not groups[idx]
    if day_dropped:
        groups.pop(idx)
        dates.pop(idx)
    if not groups:
        raise ValueError("这是行程里最后一个景点，撤掉就什么都不剩了")

    # 重建每天的时间轴：锚点沿用"前一晚落脚点 / 首日城市中心"，日期留在原位，
    # 顺序也保持原样（不重跑 TSP，否则撤一个景点会把那天的先后顺序也换掉）
    taken = {s.id for g in groups for s in g}
    cp = _gap_prefs(it)
    new_days: list[DayPlan] = []
    for i, g in enumerate(groups):
        if new_days and new_days[-1].visits:
            p = new_days[-1].visits[-1].spot
            start = GeoPoint(p.name, p.city, p.lat, p.lng)
        else:
            start = _origin_of(it)      # 第 1 天从出发城市起手，不是从景点所在城市
        d = _schedule_day(g, start, i + 1, taken, dates[i] if i < len(dates) else "", it.pace, cp)
        d.date = dates[i]
        new_days.append(d)

    it.days = new_days
    _decorate(it, groups, _origin_of(it), prefs=cp)
    it.total_km = round(sum(d.km for d in it.days), 1)
    it.ticket_total = sum(v.spot.ticket for d in it.days for v in d.visits)
    it.book_spots = [v.spot.name for d in it.days for v in d.visits if v.spot.need_book]
    it.spots_input = [n for n in it.spots_input if n != hit.name]
    if day_dropped:
        return it, f"已把“{hit.name}”撤掉，第 {day_index} 天没有别的安排，整天移出（共 {len(it.days)} 天）"
    return it, f"已把“{hit.name}”从第 {day_index} 天撤掉（当天 {it.days[idx].start_time}-{it.days[idx].end_time}）"


def plan_options(location: str, tags: list[str], days: int = 1,
                 start_date: str | None = None, budget: float = 0.0,
                 companion: str = "", companion_info: dict | None = None,
                 companion_prefs: dict | None = None) -> list[tuple[str, str, Itinerary]]:
    """方案直达：按地点+玩法意图生成 2-3 个成型路线方案。

    返回 [(方案号 A/B/C, 一句话特色+强度, Itinerary)]，用户选定其一即采用。
    带人群画像时：先滤掉踩雷景点，再按契合分排候选（亲子多排园林动植物、避开登山夜爬等）。
    """
    tags = [_TAG_ALIAS.get(t, t) for t in tags if t]
    tags = [t for t in tags if t]
    info = dict(companion_info or {})
    if not info.get("members") and companion:
        from .companion import explicit_info, normalize_keys
        ks = normalize_keys(companion)
        if ks:
            info = explicit_info(ks, "、".join(ks))
    prefs = dict(companion_prefs or {})
    eff = None
    if info.get("members"):
        from .companion import conflict, effective, pref_score
        eff = effective(info, prefs)
    pool = spots_by_location(location)
    if not pool:
        pool = recommend(city=None, tag=tags[0] if tags else None, limit=10)
    if not pool:
        return []
    if eff is not None:
        safe = [s for s in pool if not conflict(s, eff)]
        pool = safe or pool
        pool = sorted(pool, key=lambda s: -pref_score(s, eff, bool(prefs.get("save_money"))))
    opt_pace = (eff or {}).get("default_pace") or "standard"
    # 锚点：同区县取质心，否则取城市中心
    districts = {s.district for s in pool}
    if len(districts) == 1:
        d = next(iter(districts))
        anchor = GeoPoint(f"{d}", pool[0].city,
                          sum(s.lat for s in pool) / len(pool),
                          sum(s.lng for s in pool) / len(pool))
    else:
        lat, lng = CITY_CENTER.get(pool[0].city, (23.13, 113.26))
        anchor = GeoPoint(f"{pool[0].city}市中心", pool[0].city, lat, lng)

    def tag_hits(tag: str, src: list[Spot]) -> list[Spot]:
        if not tag:
            return []
        return sorted((s for s in src if any(tag in t for t in s.tags)),
                      key=lambda s: (-sum(tag in t for t in s.tags), -s.duration_h))

    hours_budget = days * 8.5   # 一天可玩小时预算（与预算金额参数 budget 区分）

    def fill(core: list[Spot], n: int) -> list[Spot]:
        # 核心玩法景点超预算时先裁剪（保排行靠前的）
        while core and sum(s.duration_h for s in core) > hours_budget and len(core) > 1:
            core = core[:-1]
        out = list(core)
        hours = sum(s.duration_h for s in out)
        for s in sorted(pool, key=lambda x: -x.duration_h):
            if len(out) >= n:
                break
            if hours + s.duration_h + 0.7 > hours_budget:
                continue   # 装不下这个，跳过试试更小的
            if all(o.id != s.id for o in out):
                out.append(s)
                hours += s.duration_h
        return out

    def mk(spots: list[Spot]) -> Itinerary:
        # 单一区县时用区县质心当出发锚点（车程更真实），否则用城市中心
        pt = anchor if len(districts) == 1 else None
        it = plan_route(spots, days=days, start_date=start_date,
                        start_point=pt, budget=budget, pace=opt_pace,
                        companion=info.get("primary", ""), companion_info=info,
                        companion_prefs=prefs)
        if eff is not None:
            from .companion import annotate
            it, _ = annotate(it, info, prefs, allow_swap=False, allow_pace=False)
        return it

    def intensity(spots: list[Spot]) -> str:
        hours = sum(s.duration_h for s in spots)
        stars = max(1, min(5, round(hours / 2.5)))
        return "★" * stars + "☆" * (5 - stars)

    options: list[tuple[str, str, Itinerary]] = []
    made_ids: list[set[str]] = []

    def add(letter: str, desc: str, spots: list[Spot]) -> bool:
        ids = {s.id for s in spots}
        if not spots or any(ids == prev for prev in made_ids):
            return False
        made_ids.append(ids)
        options.append((letter, desc, mk(spots)))
        return True

    def core_names(spots: list[Spot], hits: list[Spot]) -> str:
        names = [s.name for s in spots if any(h.id == s.id for h in hits)]
        return "、".join(names) if names else (spots[0].name if spots else "")

    t1 = tags[0] if tags else ""
    t2 = tags[1] if len(tags) > 1 else ""
    hits1, hits2 = tag_hits(t1, pool), tag_hits(t2, pool)

    # 方案A：主打第一玩法（描述按实际保留的景点生成）
    if hits1:
        spots = fill(hits1[:2], 3)
        add("A", f"主打{t1}（{core_names(spots, hits1)}）· 强度{intensity(spots)}", spots)
    # 方案B：主打第二玩法 / 当地经典
    if hits2:
        spots = fill(hits2[:2], 4)
        add("B", f"主打{t2}（{core_names(spots, hits2)}）轻松节奏 · 强度{intensity(spots)}", spots)
    elif pool:
        spots = fill(pool[:2], 3)
        add("B", f"{pool[0].district}经典款 · 强度{intensity(spots)}", spots)
    # 方案C：混搭全都要；若与A/B撞车则升级为跨市联动（找最强玩法）
    if t1 and (hits1 or hits2):
        seen: dict[str, Spot] = {}
        for s in hits1[:1] + hits2[:1]:
            seen.setdefault(s.id, s)
        spots = fill(list(seen.values()), 4)
        if not add("C", f"{' + '.join(tags)}全都要（混搭）· 强度{intensity(spots)}", spots):
            _cross_city(add, intensity, t1, anchor)
    elif t1:
        _cross_city(add, intensity, t1, anchor)
    if not options and pool:
        spots = fill(pool[:1], 3)
        options.append(("A", f"{pool[0].name}一日深度 · 强度{intensity(spots)}", mk(spots)))
    # 字母顺序化（跳过的槽位不空号）
    return [( "ABC"[i], desc, it) for i, (_, desc, it) in enumerate(options[:3])]


def _cross_city(add, intensity, tag: str, anchor: GeoPoint) -> None:
    """跨市联动方案：去邻近城市玩这个玩法的标杆景点。"""
    near = sorted((s for s in SPOTS if s.city != anchor.city and
                   any(tag in t for t in s.tags)),
                  key=lambda s: haversine_km(anchor.lat, anchor.lng, s.lat, s.lng))
    if near:
        s = near[0]
        km = haversine_km(anchor.lat, anchor.lng, s.lat, s.lng)
        add("C", f"跨市联动：{s.name}（{s.city}{s.district}，直线约{km:.0f}km，"
                 f"{tag}天花板）· 强度{intensity([s])}", [s])


def format_options(options: list[tuple[str, str, Itinerary]]) -> str:
    lines = []
    for letter, desc, it in options:
        lines.append(f"\n{'━' * 22} 方案 {letter} {'━' * 22}")
        lines.append(f"{desc}")
        lines.append(format_itinerary(it))
        lines.append(f"👉 对我说“采用方案{letter}”即选定此行程")
    return "\n".join(lines)


TICKET_PRICE_NOTE = "按景点库参考价估算，实时价以平台为准"
BUDGET_SCOPE_FOOD = "门票+餐饮+交通"
BUDGET_SCOPE_NO_FOOD = "门票+交通，不含餐饮住宿"
BUDGET_SCOPE_NO_FOOD_FULL = "门票+交通，不含餐饮、住宿"
BUDGET_NO_FOOD_SUFFIX = "；不含餐饮、住宿"


def ticket_estimate_text(it: Itinerary) -> str:
    """总览/行程书共用的门票预估短句。"""
    return f"门票预估 ¥{it.ticket_total:g}/人（{TICKET_PRICE_NOTE}）"


def trip_stats_text(it: Itinerary) -> str:
    """总览头行的里程与门票预估（文本总览与 Markdown 报告共用）。"""
    return f"约 {it.total_km:g} km · {ticket_estimate_text(it)}"


def _budget_scope(food_budget: float, *, brief: bool = False) -> str:
    if food_budget > 0:
        return BUDGET_SCOPE_FOOD
    return BUDGET_SCOPE_NO_FOOD if brief else BUDGET_SCOPE_NO_FOOD_FULL


def transport_cost_info(it: Itinerary) -> dict:
    """按段汇总交通费，返回 {cost, mode, transit, rough, taxi}。

    - 有高德公交数据（seg.transit.cost 有效）的段：累加实际公交地铁票价；
    - 缺公交数据的段（跨城/未查到）：该段回退 km×0.8 自驾粗估；
    - 全行程没有一段有效公交数据：整体退回 total_km×0.8，mode="rough"（交通为粗估）；
    - taxi_cost 单独累加（taxi），只作参考，不计入 cost。
    """
    transit = 0.0
    rough_km = 0.0
    taxi = 0.0
    has_transit = False
    for d in it.days:
        for v in d.visits:
            seg = v.seg
            if not seg:
                continue
            cost = None
            tr = getattr(seg, "transit", None)
            if isinstance(tr, dict) and tr:
                raw = tr.get("cost")
                if raw not in (None, "", []) and not isinstance(raw, bool):
                    try:
                        c = float(raw)
                    except (TypeError, ValueError):
                        c = None
                    if c is not None and 0 <= c < 1e9:
                        cost = c
            if cost is not None:
                transit += cost
                has_transit = True
            else:
                try:
                    km = float(seg.km or 0)
                except (TypeError, ValueError):
                    km = 0.0
                if km > 0:
                    rough_km += km
            tc = getattr(seg, "taxi_cost", None)
            if tc is not None and not isinstance(tc, bool):
                try:
                    tv = float(tc)
                except (TypeError, ValueError):
                    tv = 0.0
                if tv > 0:
                    taxi += tv
    if not has_transit:
        rough = round(float(it.total_km or 0) * 0.8, 2)
        return {"cost": rough, "mode": "rough", "transit": 0.0,
                "rough": rough, "taxi": round(taxi, 2)}
    rough = round(rough_km * 0.8, 2)
    cost = round(transit + rough, 2)
    mode = "mixed" if rough > 0 else "transit"
    return {"cost": cost, "mode": mode, "transit": round(transit, 2),
            "rough": rough, "taxi": round(taxi, 2)}


def _transport_formula(info: dict) -> str:
    """预算核查行里的交通项，写清“公交地铁票价 / 自驾粗估 / 交通为粗估”。"""
    cost, mode = info["cost"], info["mode"]
    if mode == "transit":
        return f"交通约¥{_num_g(cost)}（公交地铁票价）"
    if mode == "mixed":
        return (f"交通约¥{_num_g(cost)}（公交地铁票价，"
                f"含自驾粗估 ¥{_num_g(info['rough'])}）")
    return f"交通约¥{_num_g(cost)}（交通为粗估）"


def _transport_brief(info: dict) -> str:
    """预算短句里的交通口径短语。"""
    if info["mode"] == "transit":
        return "交通按公交地铁票价"
    if info["mode"] == "mixed":
        return f"交通含自驾粗估 ¥{_num_g(info['rough'])}"
    return "交通为粗估"


def budget_total(it: Itinerary) -> float:
    """人均总花费估算：门票 + 用户明确指定的餐饮 + 分交通方式估算的交通费。

    餐饮默认 0（未指定就不算进预算）；交通按段取公交实际票价，缺数据才 km×0.8 粗估。
    """
    return round(it.ticket_total + it.food_budget + transport_cost_info(it)["cost"], 2)


def budget_overview(it: Itinerary) -> str:
    """行程总览里的预算短句（人均口径）；budget=0 时返回空串，不打扰普通行程。"""
    if it.budget <= 0:
        return ""
    total = budget_total(it)
    info = transport_cost_info(it)
    verdict = "✓ 在预算内" if total <= it.budget else f"超出 ¥{total - it.budget:g}"
    scope = _budget_scope(it.food_budget, brief=True)
    return (f"预算 ¥{it.budget:g}/人 · 预计人均 ¥{_num_g(total)}"
            f"（{scope}；{_transport_brief(info)}，{verdict}；"
            f"门票{TICKET_PRICE_NOTE}）")


def budget_check_line(it: Itinerary, budget: float | None = None) -> str:
    """预算核查行（不含省钱方案附注）；有预算时统一走这里，方便餐饮预算重算刷新。"""
    b = it.budget if budget is None else float(budget)
    info = transport_cost_info(it)
    total = budget_total(it)
    formula = f"门票¥{it.ticket_total:g}（{TICKET_PRICE_NOTE}）"
    if it.food_budget > 0:
        formula += f" + 餐饮¥{it.food_budget:g}"
    formula += f" + {_transport_formula(info)}"
    taxi_note = (f"；打车约 ¥{_num_g(info['taxi'])}（参考，未计入预算）"
                 if info.get("taxi", 0) > 0 else "")
    if b > 0:
        verdict = ("✓ 在预算内" if total <= b else f"超出 ¥{total - b:g}")
        suffix = "" if it.food_budget > 0 else BUDGET_NO_FOOD_SUFFIX
        return (f"💰 预算核查：{formula} ≈ 人均 ¥{_num_g(total)}"
                f"（预算 ¥{b:g}，{verdict}{suffix}）{taxi_note}")
    scope = _budget_scope(it.food_budget)
    return f"💰 预算核查：{formula} ≈ 人均 ¥{_num_g(total)}（{scope}）{taxi_note}"


def food_budget_per_day(it: Itinerary) -> float:
    """把全程人均餐饮预算折算回“人均每天”，用于对话里说明口径。"""
    return round(it.food_budget / max(1, len(it.days)), 2)


def refresh_budget_check(it: Itinerary) -> None:
    """餐饮预算变化后就地刷新预算核查/省钱方案，不重排行程、不联网。"""
    it.warnings = [w for w in it.warnings if not str(w).startswith("💰 预算核查")]
    if it.budget > 0:
        _append_budget_check(it, it.budget)


def _append_budget_check(it: Itinerary, budget: float) -> None:
    line = budget_check_line(it, budget)
    total = budget_total(it)
    if total > budget:
        paid = [s for s in it.spot_list() if s.ticket >= 50]
        for s in paid:
            frees = [x for x in SPOTS
                     if x.ticket == 0 and (x.city == s.city or x.district == s.district)
                     and x.id != s.id and x.duration_h >= 1.5]
            if frees:
                alt = sorted(frees, key=lambda x: -x.duration_h)[0]
                line += (f"\n   💡 省钱方案：“{s.name}”(¥{s.ticket:g}) 可换 "
                         f"“{alt.name}”(免费，{alt.duration_h:g}h)")
                break
    it.warnings.append(line)


def _validate(it: Itinerary, budget: float) -> None:
    """行程自检：季节窗口 / 单日里程 / 预算（含免费替代建议）。"""
    from datetime import datetime
    # 1) 玩法季节窗口
    if it.start_date:
        try:
            month = datetime.strptime(it.start_date, "%Y-%m-%d").month
            for tag, (m0, m1) in SEASON_RULES.items():
                if m0 <= m1:
                    in_season = m0 <= month <= m1
                else:
                    in_season = month >= m0 or month <= m1
                hits = [s.name for s in it.spot_list()
                        if any(tag in t for t in s.tags)]
                if hits and not in_season:
                    it.warnings.append(f"⚠ 季节提醒：“{'、'.join(hits)}”的{tag}旺季为{m0}-{m1}月，"
                                       f"当前出行月份({month}月)可能停开/体验打折，出行前确认开放状态")
        except ValueError:
            pass
    # 2) 单日里程 sanity。跨城那段大车程不算"市内"——它挂在次日第一个景点上，
    # 不排掉的话会误报"第2天市内车程 451km 偏大"。
    for d in it.days:
        local_km = sum((v.seg.km if v.seg and not v.seg.intercity else 0) for v in d.visits)
        if local_km > 150 and len(d.cities) == 1:
            it.warnings.append(f"⚠ 第{d.index}天市内车程 {local_km:g}km 偏大，建议交换景点顺序或删减远郊景点")
        if d.visits and d.visits[-1].leave_min >= 23 * 60:
            last = d.visits[-1].leave_min
            when = "次日凌晨" if last >= 24 * 60 else f"{fmt_hm(last)}"
            it.warnings.append(f"⚠ 第{d.index}天排到{when}才收工，建议减少当天景点或增加一天")
    # 3) 海岛上岛需乘船："车程"只到码头，需提示船班与天气自行确认。
    ferry = [s.name for s in it.spot_list() if "船票" in (s.note or "")]
    if ferry:
        it.warnings.append(f"⛴ {'、'.join(ferry)} 需坐船上岛，船班固定且受天气影响，"
                           f"当天往返要按船班倒排时间")
    # 4) 预算
    if budget > 0:
        it.budget = budget
        _append_budget_check(it, budget)


def _city_point(city: str) -> GeoPoint:
    lat, lng = CITY_CENTER.get(city, (23.13, 113.26))
    return GeoPoint(f"{city}市中心", city, lat, lng)


def _origin_of(it: Itinerary) -> GeoPoint:
    """这份行程第 1 天从哪儿出发：优先用记下来的出发城市。"""
    city = it.origin_city or (it.days[0].cities[0] if it.days and it.days[0].cities else "")
    return _city_point(city or "广州")


def _plan_transfers(days: list[DayPlan]) -> dict[int, dict]:
    """找出每天交界处的跨城大车程，判断当天能不能就动身。

    第 i 天最后一座城和第 i+1 天第一座城不同，中间那段车程一定存在，问题是
    落在哪半天：当天 15 点就收工的，下午坐高铁过去正好；21 点才收工的就只能
    次日一早走。这个判断得在排完时间轴之后做，所以先排一版再定。
    """
    out: dict[int, dict] = {}
    for i in range(len(days) - 1):
        a, b = days[i], days[i + 1]
        if not a.visits or not b.visits:
            continue
        seg = b.visits[0].seg
        if not (seg and seg.intercity):
            continue
        to = b.visits[0].spot.city
        if to == a.visits[-1].spot.city:
            continue
        leave = a.visits[-1].leave_min
        out[i] = {"to": to, "min": seg.minutes, "km": seg.km,
                  "same_day": leave + seg.minutes <= 21 * 60 and to in CITY_CENTER}
    return out


def depart_leg(it: Itinerary, d: DayPlan) -> dict | None:
    """第 1 天早上从出发城市赶过来的那段跨城车程（没有则返回 None）。

    "从广州出发去潮州"这种行程，第 1 天第一个景点在潮州，车程挂在它身上，
    看着像 14:35 才出门。把出发段单独拎出来，用户才知道上午在路上。
    """
    if d.index != 1 or not d.visits:
        return None
    v = d.visits[0]
    if not (v.seg and v.seg.intercity) or v.spot.city == it.origin_city:
        return None
    start = max(v.arrive_min - v.seg.minutes, 0)
    return {"from": it.origin_city, "to": v.spot.city, "minutes": v.seg.minutes,
            "km": v.seg.km, "span": f"{fmt_hm(start)}-{v.arrive}"}


def stay_hint(cur: DayPlan, nxt: DayPlan | None) -> dict:
    """当晚住哪：多日行程里最关键的一条，早先整份行程都没写。

    排程是"每天从昨晚落脚点出发"（见 _build_days），所以住处不能随便挑，
    离当天最后一个景点越近，第二天早上折返越少。网页卡片和导出的行程书
    都要这一条，放在这里两边共用。
    """
    if not cur.visits or nxt is None or not nxt.visits:
        return {}
    if cur.transfer_same_day and cur.transfer_to:
        # 当天就转场了，晚上落脚的是新城，明天不用再跑一遍长途
        first = nxt.visits[0]
        return {"city": cur.transfer_to, "area": "", "next_city": first.spot.city,
                "same_city": True, "drive_min": 0,
                "text": f"转场后今晚住{cur.transfer_to}，明早第一站{first.spot.name}"}
    last = cur.visits[-1].spot
    area = (last.district or "").strip()
    first = nxt.visits[0]
    minutes = first.seg.minutes if first.seg else 0
    next_city = first.spot.city
    same_city = next_city == last.city
    where = f"{last.city}{area}" if area else last.city
    if same_city:
        text = f"今晚住{where}一带，明早从这儿出发，第一站{first.spot.name}"
    else:
        text = f"今晚住{last.city}，明早前往{next_city}，第一站{first.spot.name}"
    if minutes >= 150:
        text += f"（车程约 {minutes // 60} 小时 {minutes % 60} 分，建议早点动身）"
    elif minutes:
        text += f"（车程约 {minutes} 分钟）"
    return {"city": last.city, "area": area, "next_city": next_city,
            "same_city": same_city, "drive_min": minutes, "text": text}


def origin_label(it: Itinerary) -> str:
    """行程书/总览里的起点显示。

    出发城市是规划前问过用户确认的；用户明确说"就在当地/不用管"时按首站城市算，
    这里必须标明，不能让读的人以为起点是系统默认定的。
    """
    if not it.origin_city:
        return ""
    return f"{it.origin_city}（按首站当地算）" if getattr(it, "origin_local", False) else it.origin_city


def format_itinerary(it: Itinerary) -> str:
    """行程文本渲染（CLI/Agent 共用）。"""
    org = origin_label(it)
    lines = [f"🗺 行程总览：{len(it.days)} 天 · {len(it.spot_list())} 个景点 · "
             f"{trip_stats_text(it)}"
             + (f" · {budget_overview(it)}" if it.budget > 0 else "")
             + (f" · 起点：{org}" if org else "")
             + (f" · {PACE_CN.get(it.pace, it.pace)}节奏" if it.pace != "standard" else "")
             + (f" · {it.start_date} 出发" if it.start_date else "")]
    if getattr(it, "companion_note", ""):
        lines.append(it.companion_note)
    for d in it.days:
        date_tag = f"{d.date_label} · " if d.date_label else ""
        lines.append(f"\n━━ 第 {d.index} 天（{date_tag}{d.start_time}-{d.end_time} · {d.km:g}km · {d.route_label}）━━")
        # 午饭时刻落在空档里时，跟着空档一起说，别单独拆一行打乱时间顺序
        lunch_in_idle = bool(d.lunch) and any(
            x.start_min <= LUNCH_AT_MIN <= x.end_min for x in d.idles)
        lunch_printed = False
        leg = depart_leg(it, d)

        def _print_idle(idle) -> None:
            nonlocal lunch_printed
            # 短空档只是正常留白；长空档才需要列可加候选，且候选已按人群偏好过滤。
            # 从容节奏（relaxed）主动留白，不列“可加：xxx”催用户加满。
            if it.pace == "relaxed":
                lines.append(f"  ⏳ {idle.span} 空档 {idle.hours_cn}（自由活动/午餐休息/附近歇脚）")
            elif idle.minutes <= 120:
                lines.append(f"  ⏳ {idle.span} 空档 {idle.hours_cn}（自由活动/午餐休息）")
            else:
                lines.append(f"  ⏳ {idle.span} 空档 {idle.hours_cn}（自由活动/休息）")
                if idle.picks:
                    cand = "、".join(
                        f"{p['name']}({_fmt_duration(int(p['duration_h'] * 60))}·{p['ticket']})"
                        for p in idle.picks)
                    lines.append(f"           └ 可加：{cand}")
            if lunch_in_idle and not lunch_printed and idle.start_min <= LUNCH_AT_MIN <= idle.end_min:
                lines.append(f"           └ 午饭就在这段里解决：{d.lunch}")
                lunch_printed = True

        if leg:
            hi = "·建议高铁" if leg["minutes"] >= 120 else ""
            lines.append(f"  ⇢ {leg['span']} 从{leg['from']}出发去{leg['to']}"
                         f"（车程 {_fmt_duration(leg['minutes'])}{hi} / {leg['km']:g}km）")
        for v in d.visits:
            # 空档按时间轴内联：它发生在"下一个景点"之前
            for idle in [x for x in d.idles if x.before == v.spot.name]:
                _print_idle(idle)
            src_tag = "·高德实测" if (v.seg and v.seg.source == "amap") else ""
            travel = f"（车程 {_fmt_duration(v.seg.minutes)}{src_tag}" + ("·建议高铁" if v.seg.intercity and v.seg.minutes >= 120 else "") + f"/{v.seg.km:g}km）" if v.seg and v.seg.minutes > 5 else ""
            tag = " · 需提前订票/预约" if v.spot.need_book else ""
            lines.append(f"  {v.arrive}-{v.leave}  {v.spot.name}（{v.spot.city}）{travel} · {v.spot.ticket_str}{tag}")
            tline = transport_line(v.seg)
            if tline:
                lines.append(f"           {tline}")
            if v.spot.note:
                lines.append(f"           └ {v.spot.note}")
        if d.transfer_to:
            hi = "·建议高铁" if d.transfer_min >= 120 else ""
            cost = f"车程 {_fmt_duration(d.transfer_min)}{hi} / {d.transfer_km:g}km"
            if d.transfer_same_day:
                lines.append(f"  ⇢ {d.transfer_span} 转场 {d.transfer_to}（{cost}）")
            else:
                lines.append(f"  ⇢ 次日一早动身去 {d.transfer_to}（{cost}）")
        # 收尾空档排在所有景点之后、晚饭之前
        for idle in [x for x in d.idles if not x.before]:
            _print_idle(idle)
        if d.lunch and not lunch_printed:
            lines.append(f"  🍜 午餐：{d.lunch}")
        if d.dinner:
            lines.append(f"  🍚 晚餐：{d.dinner}")
    if it.book_spots:
        lines.append(f"\n🎫 需订票/预约：{'、'.join(dict.fromkeys(it.book_spots))}（可对我说“订票”）")
    if it.warnings:
        lines.append("\n提示：")
        lines.extend(f"  {w}" for w in it.warnings)
    return "\n".join(lines)

"""Agent 会话共享状态。"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import report
from .planner import Itinerary


@dataclass
class TripContext:
    """一次会话内的共享状态。"""
    itinerary: Itinerary | None = None
    bundle: report.ReportBundle | None = None
    # 最近一次导出的产物路径 (md, html[, pdf])：Web 端拿它把 md/html 先给用户，
    # PDF 交给后台线程慢慢磨，磨完再单独推一条消息。
    last_export: tuple | None = None
    # True（Web 会话）：聊天里导出只出 md/html，PDF 交后台任务，前端长连接推回
    defer_pdf: bool = False
    last_reply_food: dict[str, str] = field(default_factory=dict)
    last_order_id: str | None = None
    options: list = field(default_factory=list)   # 方案直达: [(letter, desc, Itinerary)]
    # 行程版本号：每被工具改一次就 +1。Web 端靠它判断"要不要把右侧重画一遍"，
    # 比自己猜用户说了什么关键词靠谱。
    rev: int = 0
    # 出发起点：规划前会问一句（见 _ask_origin），用户回答后记在这里，之后重排/再规划沿用。
    origin_city: str = ""
    origin_local: bool = False        # 用户明说"就在当地/不用管"：起点按首站城市算，行程书要标明
    # 起点地标坐标（WGS84）：如华南农业大学出发，用于首日首段真实距离/车程
    origin_point: dict | None = None
    pending_plan: dict | None = None  # 等用户回答出发地的规划请求（spots/days/date/pace/budget）
    # 出行人群画像：用户明确说过的（显式，优先级最高）和偏好微调；没说时由行程景点隐式推断
    companion: str = ""
    companion_keys: list[str] = field(default_factory=list)   # 显式人群（可复合）
    companion_explicit: bool = False
    companion_said: str = ""
    companion_prefs: dict = field(default_factory=dict)       # 偏好微调（避开/多安排/省预算）
    # 餐饮预算追问状态：同一会话只询问一次，用户回复金额或明确不含后关闭
    dining_asked: bool = False       # 已经问过餐饮预算（只问一次）
    dining_decided: bool = False     # 用户已给餐饮金额或明确不含餐饮
    dining_prompt_open: bool = False # 上一轮刚补过询问句，等这一句回应（回别的句子即关闭）

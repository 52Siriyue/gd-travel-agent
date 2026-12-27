# 测试共享的替身类与数据加载工具
"""测试共享辅助函数。"""
from __future__ import annotations

from types import SimpleNamespace

from gdt.agent import TripAgent
from gdt.data_spots import match_spot


def _load_kb_eval():
    """scripts/kb_eval.py 不在包内，按文件路径加载。"""
    import importlib.util
    import pathlib

    p = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "kb_eval.py"
    spec = importlib.util.spec_from_file_location("kb_eval", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def _offline_agent():
    ag = TripAgent()
    ag.llm = SimpleNamespace(available=False)
    return ag


def _spots(it):
    return [v.spot.name for d in it.days for v in d.visits]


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

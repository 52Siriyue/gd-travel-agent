"""行程报告导出：Markdown + 网页版 HTML。"""
from __future__ import annotations

import atexit
import html as html_lib
import queue
import re
import secrets
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .config import get
from .planner import (Itinerary, _fmt_duration, budget_overview, origin_label, stay_hint,
                      transport_line, TICKET_PRICE_NOTE)

# 比价板块固定四列（顺序即展示顺序），链接来自 booking.compare_data()["links"]
COMPARE_PLATFORMS = [("meituan", "美团"), ("ctrip", "携程"),
                     ("douyin", "抖音"), ("dianping", "大众点评")]


@dataclass
class ReportBundle:
    itinerary: Itinerary
    food_blocks: list[tuple[str, str]] = field(default_factory=list)              # (城市, 总结文本)
    guide_blocks: list[tuple[str, str, list[str]]] = field(default_factory=list)  # (景点, 总结, 来源链接)
    weather_blocks: list[tuple[str, str]] = field(default_factory=list)           # (标签, 天气文本)
    train_blocks: list[str] = field(default_factory=list)                         # 城际车次文本
    image_blocks: list[tuple[str, str]] = field(default_factory=list)             # (景点, 图片URL)
    hotel_blocks: list[tuple[str, str]] = field(default_factory=list)             # (城市, 住宿建议文本)
    order_lines: list[str] = field(default_factory=list)
    # 门票比价块：booking.compare_data() 的返回（含 spot/price/source/checked_at/links），
    # 只放收费景点（spot.ticket>0），景点去重，顺序同行程出现顺序。
    compare_blocks: list[dict] = field(default_factory=list)


def compare_price_text(block: dict) -> str:
    """比价表"实时参考价（含来源）"一栏的纯文本。

    查不到实时价就写"未查到"，绝不拿 data_spots 里的旧票价冒充实时价。
    """
    price = block.get("price")
    when = block.get("checked_at") or ""
    if price is None:
        return "未查到实时价（以平台当日实价为准）" + (f" · {when} 查" if when else "")
    # 来源里常带一条很长的搜索跳转 URL，表里只留来源名（"（实时..."之后的是抓页细节）
    src = re.split(r"[（(]实时", block.get("source") or "")[0].strip()
    src = re.sub(r"\s+", " ", src)[:36]
    money = "免门票" if price <= 0 else f"¥{price:g}/人"
    if block.get("stale"):
        bits = [money, f"上次查询 {when}" if when else "上次查询价（过期缓存）",
                "价格可能变动，以平台当日实价为准"]
        if src:
            bits.append(f"来源：{src}")
        return " · ".join(bits)
    bits = [money]
    if src:
        bits.append(f"来源：{src}")
    if when:
        bits.append(when)
    return " · ".join(bits)


def _md_cell(text: str) -> str:
    """Markdown 表格单元格转义：竖线和换行会把表格撑坏。"""
    return str(text).replace("|", "｜").replace("\n", " ")


PACKING_RULES = [
    ("漂流", ["换洗衣物×2", "防水手机袋", "凉鞋/溯溪鞋", "毛巾"]),
    ("登山", ["运动鞋", "登山杖(可选)", "防蚊液", "补充能量零食"]),
    ("海滩", ["防晒霜SPF50+", "泳衣", "遮阳帽", "防水袋"]),
    ("温泉", ["泳衣", "干发帽", "保湿乳"]),
    ("海岛", ["晕船药", "身份证(购船票)", "防晒"]),
    ("云海", ["保暖外套(山顶温差大)", "头灯(看日出)"]),
    ("银杏", ["相机", "保暖衣物"]),
    ("红叶", ["相机", "保暖衣物"]),
    ("夜游", ["薄外套(江边风大)"]),
    ("亲子", ["儿童水壶", "零食", "湿巾"]),
    ("博物馆", ["身份证(预约核验)"]),
]


def packing_from_tags(tags: set[str]) -> list[str]:
    """按玩法标签生成出行清单（通用项 + 玩法专属项）。"""
    items: list[str] = ["身份证/证件", "充电宝", "雨伞(折叠)", "常用药品", "现金少量"]
    seen = set(items)
    for tag, extras in PACKING_RULES:
        if any(tag in t for t in tags):
            for e in extras:
                if e not in seen:
                    seen.add(e)
                    items.append(e)
    return items


def packing_list(it: Itinerary) -> list[str]:
    items = packing_from_tags({t for s in it.spot_list() for t in s.tags})
    # 同行人群的专属清单（亲子：儿童水杯/防蚊液；带老人：常用药/折叠凳…）
    from . import companion as _comp
    eff = _comp.effective(getattr(it, "companion_info", None) or {},
                          getattr(it, "companion_prefs", None) or {})
    for x in eff.get("packing") or []:
        if x not in items:
            items.append(x)
    return items


def build_markdown(bundle: ReportBundle) -> str:
    it = bundle.itinerary
    today = datetime.now().strftime("%Y-%m-%d")
    md = ["# 🌏 粤游通 · 广东行程规划书\n",
          f"> 生成时间：{today} · 起点：{origin_label(it) or '未填写'} · {len(it.days)} 天 · "
          f"{len(it.spot_list())} 个景点 · "
          f"约 {it.total_km:g} km · 门票预估 ¥{it.ticket_total:g}/人（{TICKET_PRICE_NOTE}）"
          + (f" · {budget_overview(it)}" if it.budget > 0 else "")
          + (f" · {it.start_date} 出发" if it.start_date else "") + "\n",
          "\n## 行程总览\n"]
    if getattr(it, "companion_note", ""):
        md.append(f"> {it.companion_note}\n")
    for d in it.days:
        date_tag = f"{d.date_label} · " if d.date_label else ""
        md.append(f"**第 {d.index} 天**（{date_tag}{d.start_time}-{d.end_time} · {d.km:g}km · {d.route_label}）\n")
        if bundle.image_blocks:
            day_names = {v.spot.name for v in d.visits}
            imgs = [u for name, u in bundle.image_blocks if name in day_names]
            if imgs:
                md.append(" ".join(f"<img src='{u.replace(chr(39), '%27')}' width='110' style='border-radius:8px;margin:2px'>" for u in imgs[:6]))
                md.append("")
        md.append("| 时间 | 景点 | 城市 | 门票 | 说明 |")
        md.append("|---|---|---|---|---|")
        for v in d.visits:
            note = v.spot.note + ("；需提前订票" if v.spot.need_book else "")
            tline = transport_line(v.seg)
            if tline:
                note = f"{note}<br>{tline}" if note else tline
            md.append(f"| {v.arrive}-{v.leave} | {v.spot.name} | {v.spot.city} | {v.spot.ticket_str} | {note} |")
        if d.transfer_to:   # 跨城大车程不是景点，但要占一行，否则导出件也缺一块
            when = d.transfer_span or "次日一早"
            md.append(f"| {when} | ⇢ 转场 {d.transfer_to} | {d.transfer_to} | — | "
                      f"车程约 {_fmt_duration(d.transfer_min)} / {d.transfer_km:g}km，建议高铁 |")
        if d.lunch:
            md.append(f"\n- 🍜 午餐：{d.lunch}")
        if d.dinner:
            md.append(f"- 🍚 晚餐：{d.dinner}")
        # 当天住宿位置：在导出行程中补充每晚落脚点
        # 晚上该往哪走。最后一天没有下一天，不写。
        stay = stay_hint(d, it.days[d.index] if d.index < len(it.days) else None)
        if stay:
            md.append(f"- 🏨 {stay['text']}")
        md.append("")

    if bundle.compare_blocks:
        md.append("\n## 💰 门票比价（实时联网参考）\n")
        md.append("| 景点 | 实时参考价（含来源） | 美团 | 携程 | 抖音 | 大众点评 |")
        md.append("|---|---|---|---|---|---|")
        for b in bundle.compare_blocks:
            links = b.get("links") or {}
            cells = [f"[{label}]({links[key]})" if links.get(key) else "—"
                     for key, label in COMPARE_PLATFORMS]
            md.append(f"| {_md_cell(b.get('spot', ''))} | {_md_cell(compare_price_text(b))} | "
                      + " | ".join(cells) + " |")
        md.append("\n*实时参考价来自联网搜索，随季节/票种波动，以平台当日实价为准；点平台名直达比价。*")

    if bundle.weather_blocks:
        md.append("\n## 🌦 逐日天气与客流\n")
        for label, text in bundle.weather_blocks:
            md.append(f"**{label}**\n")
            md.append(text + "\n")
    if bundle.train_blocks:
        md.append("\n## 🚄 城际交通（12306实时）\n")
        for t in bundle.train_blocks:
            md.append("```")
            md.append(t)
            md.append("```\n")
    if bundle.hotel_blocks and len(it.days) > 1:
        md.append("\n## 🏨 住宿建议\n")
        for city, text in bundle.hotel_blocks:
            md.append(f"### {city}\n")
            md.append(text + "\n")
    if bundle.food_blocks:
        md.append("\n## 🍜 各市美食要点\n")
        for city, text in bundle.food_blocks:
            md.append(f"### {city}\n")
            md.append(text + "\n")

    if bundle.guide_blocks:
        md.append("\n## 📖 景点攻略精选（联网聚合）\n")
        for spot, text, urls in bundle.guide_blocks:
            md.append(f"### {spot}\n")
            md.append(text + "\n")
            if urls:
                md.append("来源：" + " ｜ ".join(f"[链接{i+1}]({u})" for i, u in enumerate(urls[:3])) + "\n")

    if it.book_spots:
        md.append("\n## 🎫 订票清单（需提前购票/预约）\n")
        md.extend(f"- {n}" for n in dict.fromkeys(it.book_spots))
    if bundle.order_lines:
        md.append("\n## 🧾 订单记录\n")
        md.extend(f"- {l}" for l in bundle.order_lines)

    if it.warnings:
        md.append("\n## ⚠️ 贴士\n")
        md.extend(f"- {w}" for w in it.warnings)
    md.append("\n## 🎒 出行清单\n")
    md.append("☐ " + "\n\n☐ ".join(packing_list(it)))
    md.append("\n---\n*门票/价格为参考价，以平台实时价为准；行程时间含午餐与市内车程估算。*")
    return "\n".join(md)


_HTML_TMPL = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>粤游通 · 行程规划书</title>
<style>
 body{{font-family:"PingFang SC","Microsoft YaHei",sans-serif;max-width:880px;margin:24px auto;padding:0 16px;color:#2c3e50;line-height:1.7;background:#fcfcfc}}
 h1{{border-bottom:3px solid #e74c3c;padding-bottom:8px}} h2{{color:#e74c3c;margin-top:34px}}
 h3{{color:#c0392b;margin-bottom:6px}}
 table{{border-collapse:collapse;width:100%;margin:10px 0 18px}}
 th,td{{border:1px solid #e5e5e5;padding:8px 10px;text-align:left;font-size:14px}}
 th{{background:#fdf0ef}} tr:nth-child(even){{background:#fafafa}}
 .meta{{background:#fff7e6;border-radius:10px;padding:10px 14px;margin:12px 0}}
 .tip{{background:#fdeff2;border-left:4px solid #e74c3c;border-radius:6px;padding:6px 12px;margin:6px 0}}
 .food,.guide{{background:#f8f9fa;border-radius:10px;padding:4px 16px;margin:10px 0;white-space:pre-wrap}}
 a{{color:#e74c3c}}
 footer{{color:#999;font-size:12px;margin-top:30px;border-top:1px solid #eee;padding-top:10px}}
</style></head><body>
{body}
<footer>门票/价格为参考价，以平台实时价为准；行程时间含午餐与市内车程估算。由“粤游通”Agent 生成。</footer>
</body></html>"""


def _e(text: str) -> str:
    return html_lib.escape(text, quote=False)


def _a(text: str) -> str:
    """属性值专用：连引号一起转义。

    导出件里的图片地址和攻略链接都来自外部搜索结果，URL 里只要有一个 `"`
    就能跳出 src/href 加个 onerror——用户双击打开这份 HTML 就执行了。
    """
    return html_lib.escape(text, quote=True)


def build_html(bundle: ReportBundle) -> str:
    it = bundle.itinerary
    p: list[str] = ["<h1>🌏 粤游通 · 广东行程规划书</h1>"]
    p.append(f'<div class="meta">起点：{_e(origin_label(it) or "未填写")} · {len(it.days)} 天 · '
             f'{len(it.spot_list())} 个景点 · 约 {it.total_km:g} km · '
             f'门票预估 ¥{it.ticket_total:g}/人（{_e(TICKET_PRICE_NOTE)}）'
             + (f' · {_e(budget_overview(it))}' if it.budget > 0 else "")
             + f' · 生成于 {datetime.now():%Y-%m-%d}</div>')
    p.append("<h2>🗺 行程总览</h2>")
    if getattr(it, "companion_note", ""):
        p.append(f'<div class="tip">{_e(it.companion_note)}</div>')
    for d in it.days:
        date_tag = f"{_e(d.date_label)} · " if d.date_label else ""
        p.append(f'<h3>第 {d.index} 天（{date_tag}{_e(d.start_time)}-{_e(d.end_time)} · {d.km:g}km · {_e(d.route_label)}）</h3>')
        if bundle.image_blocks:
            day_names = {v.spot.name for v in d.visits}
            imgs = [u for name, u in bundle.image_blocks if name in day_names][:6]
            if imgs:
                p.append('<div style="margin:6px 0">' + "".join(
                    f'<img src="{_a(u)}" style="width:110px;height:74px;object-fit:cover;'
                    f'border-radius:8px;margin:2px" onerror="this.style.display=\'none\'">'
                    for u in imgs) + "</div>")
        p.append('<table><tr><th>时间</th><th>景点</th><th>城市</th><th>门票</th><th>说明</th></tr>')
        for v in d.visits:
            note = _e(v.spot.note + ("；需提前订票" if v.spot.need_book else ""))
            tline = transport_line(v.seg)
            if tline:
                note = f"{note}<br>{_e(tline)}" if note else _e(tline)
            p.append(f"<tr><td>{v.arrive}-{v.leave}</td><td>{_e(v.spot.name)}</td>"
                     f"<td>{_e(v.spot.city)}</td><td>{_e(v.spot.ticket_str)}</td><td>{note}</td></tr>")
        if d.transfer_to:
            when = d.transfer_span or "次日一早"
            p.append(f"<tr><td>{_e(when)}</td><td>⇢ 转场 {_e(d.transfer_to)}</td>"
                     f"<td>{_e(d.transfer_to)}</td><td>—</td><td>车程约 "
                     f"{_e(_fmt_duration(d.transfer_min))} / {d.transfer_km:g}km，建议高铁</td></tr>")
        p.append("</table>")
        if d.lunch:
            p.append(f'<div class="tip">🍜 {_e(d.lunch)}</div>')
        if d.dinner:
            p.append(f'<div class="tip">🍚 {_e(d.dinner)}</div>')
        stay = stay_hint(d, it.days[d.index] if d.index < len(it.days) else None)
        if stay:
            p.append(f'<div class="tip" style="border-left-color:#2980b9;background:#eef5fb">'
                     f'🏨 {_e(stay["text"])}</div>')

    if bundle.compare_blocks:
        p.append("<h2>💰 门票比价（实时联网参考）</h2>")
        p.append("<table><tr><th>景点</th><th>实时参考价（含来源）</th>"
                 + "".join(f"<th>{label}</th>" for _, label in COMPARE_PLATFORMS) + "</tr>")
        for b in bundle.compare_blocks:
            links = b.get("links") or {}
            cells = []
            for key, label in COMPARE_PLATFORMS:
                url = links.get(key) or ""
                cells.append(f'<td><a href="{_a(url)}" target="_blank" rel="noopener noreferrer">{label}</a></td>'
                             if url else "<td>—</td>")
            p.append(f"<tr><td>{_e(str(b.get('spot', '')))}</td>"
                     f"<td>{_e(compare_price_text(b))}</td>" + "".join(cells) + "</tr>")
        p.append("</table>")
        p.append('<p style="color:#888;font-size:12px">实时参考价来自联网搜索，随季节/票种波动，'
                 '以平台当日实价为准；点平台名直达比价。</p>')

    if bundle.weather_blocks:
        p.append("<h2>🌦 逐日天气与客流</h2>")
        for label, text in bundle.weather_blocks:
            p.append(f"<h3>{_e(label)}</h3><div class='food'>{_e(text)}</div>")
    if bundle.train_blocks:
        p.append("<h2>🚄 城际交通（12306实时）</h2>")
        for t in bundle.train_blocks:
            p.append(f"<div class='guide'>{_e(t)}</div>")
    if bundle.hotel_blocks and len(it.days) > 1:
        p.append("<h2>🏨 住宿建议</h2>")
        for city, text in bundle.hotel_blocks:
            p.append(f"<h3>{_e(city)}</h3><div class='guide'>{_e(text)}</div>")
    if bundle.food_blocks:
        p.append("<h2>🍜 各市美食要点</h2>")
        for city, text in bundle.food_blocks:
            p.append(f"<h3>{_e(city)}</h3><div class='food'>{_e(text)}</div>")
    if bundle.guide_blocks:
        p.append("<h2>📖 景点攻略精选（联网聚合）</h2>")
        for spot, text, urls in bundle.guide_blocks:
            links = " ｜ ".join(f'<a href="{_a(u)}" target="_blank" rel="noopener noreferrer">链接{i+1}</a>'
                               for i, u in enumerate(urls[:3]))
            p.append(f"<h3>{_e(spot)}</h3><div class='guide'>{_e(text)}</div><p>来源：{links}</p>")
    if it.book_spots:
        p.append("<h2>🎫 订票清单（需提前购票/预约）</h2><ul>")
        p.extend(f"<li>{_e(n)}</li>" for n in dict.fromkeys(it.book_spots))
        p.append("</ul>")
    if bundle.order_lines:
        p.append("<h2>🧾 订单记录</h2><ul>")
        p.extend(f"<li>{_e(l)}</li>" for l in bundle.order_lines)
        p.append("</ul>")
    if it.warnings:
        p.append("<h2>⚠️ 贴士</h2>")
        p.extend(f'<div class="tip">{_e(w)}</div>' for w in it.warnings)
    p.append("<h2>🎒 出行清单</h2><div class='food'>" +
             "　".join(f"☐ {_e(x)}" for x in packing_list(it)) + "</div>")
    return _HTML_TMPL.format(body="\n".join(p))


class _PdfWorker:
    """一个常驻线程 + 一个常驻浏览器，导出任务排队交给它。

    独立线程：playwright 的 sync API 只能在创建它的线程中使用。由单一线程独占浏览器，
    其他线程提交任务并等待结果。
    闲着 5 分钟就关掉，不在后台白占内存。
    """

    idle_s = 300.0
    job_timeout_s = 120.0

    def __init__(self) -> None:
        self._q: queue.Queue = queue.Queue()
        self._boot = threading.Lock()
        self._thread: threading.Thread | None = None
        self._browser = None
        self._launch_err = ""

    # ---------------------------------------------------------- 调用方
    def render(self, html_path: Path, pdf_path: Path, timeout_ms: int = 20000) -> str:
        """打一份 PDF，返回错误描述；空串表示成功。"""
        self._ensure_thread()
        box: dict = {"err": "导出线程无响应", "done": threading.Event()}
        self._q.put((html_path, pdf_path, timeout_ms, box))
        if not box["done"].wait(self.job_timeout_s):
            return "导出超时"
        return str(box["err"])

    def _ensure_thread(self) -> None:
        with self._boot:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._loop, name="pdf-export", daemon=True)
            self._thread.start()

    # ---------------------------------------------------------- 导出线程
    def _loop(self) -> None:
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self._launch_err = "playwright 未安装"
            self._drain()
            return
        try:
            with sync_playwright() as pw:
                while True:
                    try:
                        job = self._q.get(timeout=self.idle_s)
                    except queue.Empty:
                        break            # 闲太久，收摊
                    if job is None:
                        break
                    html_path, pdf_path, timeout_ms, box = job
                    try:
                        box["err"] = self._job(pw, html_path, pdf_path, timeout_ms)
                    except Exception as e:          # 兜底：线程不能死，否则后面全卡住
                        box["err"] = f"导出异常: {e}"
                    finally:
                        box["done"].set()
        except Exception as e:                       # 连 playwright 都起不来
            self._launch_err = f"playwright 启动失败: {e}"
            self._drain()
        finally:
            self._close_browser()

    def _drain(self) -> None:
        """起不来时要把排队的活都叫醒，不能让人干等 120 秒。"""
        while True:
            try:
                job = self._q.get_nowait()
            except queue.Empty:
                return
            if job is not None:
                job[3]["err"] = self._launch_err or "导出线程不可用"
                job[3]["done"].set()

    def _launch(self, pw):
        """先 Edge 后自带 Chromium；只有启动失败才换下一个。"""
        for opts in ({"channel": "msedge"}, {}):
            try:
                self._browser = pw.chromium.launch(headless=True, **opts)
                return self._browser
            except Exception as e:
                self._launch_err = f"{opts.get('channel') or 'chromium'}: {e}"
        return None

    def _close_browser(self) -> None:
        b, self._browser = self._browser, None
        if b is not None:
            try:
                b.close()
            except Exception:
                pass

    def _job(self, pw, html_path: Path, pdf_path: Path, timeout_ms: int) -> str:
        last = ""
        for _attempt in (0, 1):        # 浏览器可能已被关掉/崩掉，重开一次再试
            browser = self._browser or self._launch(pw)
            if browser is None:
                return f"没有可用浏览器（{(self._launch_err or '未知').splitlines()[0]}）"
            page = None
            try:
                page = browser.new_page()
                try:
                    # 图是远程缩略图，碰上防盗链会一直挂到超时。load 等 20 秒就够，
                    # 没拉完的图不挡整份 PDF——先打印已经排好的内容。
                    page.goto(html_path.as_uri(), wait_until="load", timeout=timeout_ms)
                except Exception as e:
                    last = f"页面加载超时: {e}"
                # 等页面图片全部加载完成，最多等待 1.5 秒。
                try:
                    page.wait_for_function(
                        "() => Array.from(document.images).every(i => i.complete)", timeout=1500)
                except Exception:
                    pass
                page.pdf(path=str(pdf_path), format="A4",
                         margin={"top": "12mm", "bottom": "12mm", "left": "10mm", "right": "10mm"},
                         print_background=True)
                return ""
            except Exception as e:
                last = f"打印失败: {e}"
                self._close_browser()      # 下一轮重开一个干净的
            finally:
                if page is not None:
                    try:
                        page.close()
                    except Exception:
                        pass
        return last


_PDF_WORKER = _PdfWorker()


def _shutdown_pdf_worker() -> None:
    """进程退出时叫醒导出线程，让它自己关浏览器；否则 Chromium 会留在后台。"""
    _PDF_WORKER._q.put(None)
    t = _PDF_WORKER._thread
    if t is not None and t.is_alive():
        t.join(5)


atexit.register(_shutdown_pdf_worker)


def export_pdf(bundle: ReportBundle, html_path: Path | None = None) -> Path | None:
    """用浏览器把行程书 HTML 打印为 PDF；浏览器不可用时返回 None。

    浏览器常驻在 `_PDF_WORKER` 那个线程里，启动一次（3~4 秒）之后每次导出只花
    排版打印的钱。先试系统装的 Edge（channel=msedge）：playwright 自带那份
    Chromium 常有没下载的情况，静默返回 None 会让人以为"导出按钮没反应"。
    """
    try:
        import playwright  # noqa: F401  只探是否装了
    except ImportError:
        print("⚠ 导出 PDF 需要 playwright，先装一个：pip install playwright")
        return None
    out = Path(get("OUTPUT_DIR"))
    out.mkdir(parents=True, exist_ok=True)
    tmp_html: Path | None = None
    if html_path is None:
        # 使用一次性临时文件名，避免并发导出互相覆盖，打印完成后删除。
        html_path = out / f"行程规划书_tmp_{secrets.token_hex(3)}.html"
        html_path.write_text(build_html(bundle), encoding="utf-8")
        tmp_html = html_path
    pdf_path = html_path.with_suffix(".pdf")
    err = _PDF_WORKER.render(html_path, pdf_path)
    if err:
        print(f"⚠ 导出 PDF 失败（{err.splitlines()[0] if err else '未知'}）")
        if tmp_html:
            tmp_html.unlink(missing_ok=True)
        return None
    if tmp_html:
        tmp_html.unlink(missing_ok=True)
    return pdf_path


def export_report(bundle: ReportBundle, with_pdf: bool = False) -> tuple[Path, Path] | tuple[Path, Path, Path | None]:
    """导出 markdown + html（可选 pdf），返回路径；并缓存行程 JSON 供后续命令使用。"""
    out = Path(get("OUTPUT_DIR"))
    out.mkdir(parents=True, exist_ok=True)
    # 文件名精确到秒并避开重名，避免并发导出互相覆盖。
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for i in range(200):
        base = out / (f"行程规划书_{stamp}" if i == 0 else f"行程规划书_{stamp}_{i}")
        md_path = base.with_suffix(".md")
        try:
            # 用"独占创建"抢占这个名字：同一秒里两个会话同时导出，"先查后写"
            # 中间有缝，两边都会觉得自己没重名，最后互相覆盖。
            with md_path.open("x", encoding="utf-8") as f:
                f.write(build_markdown(bundle))
            break
        except FileExistsError:
            continue
    else:
        raise RuntimeError("导出目录里同名行程书太多，换个时间再试")
    html_path = base.with_suffix(".html")
    html_path.write_text(build_html(bundle), encoding="utf-8")
    pdf_path = export_pdf(bundle, html_path) if with_pdf else None
    # 不再写共享的 last_itinerary.json，避免多会话互相覆盖。
    if with_pdf:
        return md_path, html_path, pdf_path
    return md_path, html_path

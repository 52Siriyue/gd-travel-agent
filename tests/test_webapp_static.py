# 测试：Web 接口、导出与前端静态页
"""Web 接口、导出与前端静态页面测试。"""
from __future__ import annotations

import gdt.agent as A
import gdt.booking as B
from pathlib import Path
from types import SimpleNamespace
from gdt.agent import TripAgent, tool_plan_trip, tool_prepare_order, tool_confirm_order, TripContext
from gdt.data_spots import match_spot, match_spots_in_text, recommend
import pathlib
from gdt.planner import GAP_MIN, plan_route, format_itinerary
import gdt.report as report
import threading
import time
import types
import webapp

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


def test_frontend_esc_escapes_quotes():
    """esc 必须连引号一起转义，否则 URL 里的 \" 能跳出 href 造成注入。"""
    from gdt.config import PROJECT_ROOT
    html = (PROJECT_ROOT / "static" / "index.html").read_text(encoding="utf-8")
    line = next(l for l in html.splitlines() if l.startswith("function esc("))
    assert "&quot;" in line and "&#39;" in line, line
    assert "&lt;" in line and "&amp;" in line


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


def test_frontend_asks_origin_and_offers_entry():
    """前端欢迎语/示例/快捷按钮都要体现从哪出发与人群入口。"""
    from pathlib import Path
    page = (Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(encoding="utf-8")
    assert "从哪出发" in page and "广州出发 规划 广州塔 沙面 珠江夜游 2天" in page
    assert "亲子游" in page and "情侣游" in page and "同学游" in page
    assert "optchips" in page and "【点选】" in page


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


def test_frontend_has_collapsed_thinking_and_status_heartbeat_ui():
    """前端能消费 thinking 事件并折叠显示，状态行不丢思考块。"""
    from pathlib import Path
    html = (Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(encoding="utf-8")
    assert "ev.type==='thinking'" in html and "<details class=\"think-box\"" in html
    assert "renderReply(full)+thinkBox()" in html
    assert "if(ev.type==='text'){full+=ev.delta;ok=true;schedule()}" in html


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


def test_static_and_report_use_new_budget_scope():
    """前端总览条同步新口径：门票预估 + 后端下发的预算口径短句。"""
    html = (Path(__file__).resolve().parents[1] / "static" / "index.html").read_text(encoding="utf-8")
    assert "门票预估" in html and "budget_overview" in html, "前端总览条应读 budget_overview"
    assert "餐饮预估" not in html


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

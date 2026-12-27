#!/usr/bin/env python3
# CLI 入口：提供 web、chat、interactive、plan、kb、food、trains、weather 等子命令
"""粤游通 · 广东省旅游规划 Agent —— CLI 入口

用法：
  python main.py chat "规划 广州塔 陈家祠 沙面 白云山 2天"   # 一句话直连 agent
  python main.py interactive                                    # 对话模式
  python main.py plan 广州塔 陈家祠 沙面 -d 2 [--start 广州]     # 直接规划
  python main.py food 广州                                      # 城市美食
  python main.py guides 广州塔                                  # 攻略聚合
  python main.py book 广州塔 --date 2026-11-01 --count 2 --confirm
  python main.py demo                                           # 端到端演示（规划→美食→攻略→订票→导出）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gdt.agent import TripAgent, tool_plan_trip  # noqa: E402
from gdt.booking import confirm_order, create_order, format_order  # noqa: E402
from gdt.data_spots import match_spot  # noqa: E402
from gdt.images import format_images  # noqa: E402
from gdt.net import lan_ip  # noqa: E402
from gdt.rag_kb import build_kb, clean_kb, kb_answer, kb_stats, rebuild_embeddings  # noqa: E402
from gdt.search import search_food_online, search_guides_online  # noqa: E402
from gdt.summarizer import summarize_food, summarize_guides  # noqa: E402
from gdt.data_food import city_food_line  # noqa: E402
from gdt.trains import query_trains  # noqa: E402
from gdt.weather import city_weather  # noqa: E402

BANNER = r"""
   ___                                    _
  / _ \ _ __   ___ _ __  _   _  __ _  __| | ___
 | | | | '_ \ / _ \ '_ \| | | |/ _` |/ _` |/ _ \
 | |_| | |_) |  __/ | | | |_| | (_| | (_| |  __/
  \___/| .__/ \___|_| |_|\__,_|\__,_|\__,_|\___|
       |_|          广东旅游规划 Agent · 规划/美食/攻略/订票/行程书
"""


def _utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def cmd_chat(agent: TripAgent, text: str) -> None:
    print(agent.handle(text))


def cmd_interactive(agent: TripAgent) -> None:
    print(BANNER)
    print(f"当前模式：{agent.mode}（配置 .env 的 LLM_API_KEY 可开启大模型对话）")
    print("输入需求即可，例如：规划 广州塔 陈家祠 沙面 2天 ；输 q 退出\n")
    while True:
        try:
            text = input("🧳 你> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text.lower() in ("q", "quit", "exit", "退出"):
            break
        print(f"\n🤖 粤游通>\n{agent.handle(text)}\n")
    print("再见，一路顺风！🚄")


def cmd_plan(args: argparse.Namespace) -> None:
    ctx = agent_ctx()
    # --start 解析后传递给规划流程，作为跨城行程的出发地
    print(tool_plan_trip(ctx, "、".join(args.spots), args.days, args.date or "",
                         args.pace, origin=args.start or ""))


def agent_ctx():
    from gdt.agent import TripContext
    return TripContext()


def cmd_food(args: argparse.Namespace) -> None:
    results = search_food_online(args.city)
    summary = summarize_food(args.city, results, city_food_line(args.city, 4))
    from gdt.search import format_food
    print(format_food(args.city, results, summary, city_food_line(args.city, 4)))


def cmd_guides(args: argparse.Namespace) -> None:
    spot, alts = match_spot(args.spot)
    name = spot.name if spot else args.spot
    results, site_links = search_guides_online(name)
    print(f"📖 “{name}”攻略聚合\n")
    print(summarize_guides(name, results))
    print("\n相关链接：")
    for r in results[:5]:
        print(f"  - {r.title}\n    {r.url}")
    print("\n站内直达：")
    for n, u in site_links:
        print(f"  - {n}：{u}")


def cmd_book(args: argparse.Namespace) -> None:
    spot, alts = match_spot(args.spot)
    if not spot:
        print(f"❌ 未找到“{args.spot}”，相近：{'、'.join(a.name for a in alts) or '无'}")
        sys.exit(1)
    draft = create_order(spot, args.date, args.count)
    print(format_order(draft))
    if args.confirm:
        print()
        print(confirm_order(draft.order_id, open_browser=args.open))


def cmd_demo() -> None:
    """端到端演示：规划 → 美食 → 攻略 → 订票 → 导出行程书。"""
    agent = TripAgent()
    print(BANNER)
    steps = [
        "我想去三水区一日游，有点想玩漂流和爬山",
        "采用方案A",
        "佛山有什么必吃美食",
        "入库 南丹山森林王国",
        "知识库问 南丹山森林王国 门票怎么选 注意什么",
        "订票 南丹山森林王国",
    ]
    for s in steps:
        print(f"\n{'='*62}\n🧳 你> {s}\n{'='*62}")
        print(f"🤖 粤游通>\n{agent.handle(s)}")
    if agent.ctx.last_order_id:
        print(f"\n{'='*62}\n🧳 你> 确认 {agent.ctx.last_order_id}\n{'='*62}")
        print(f"🤖 粤游通>\n{agent.handle('确认 ' + agent.ctx.last_order_id)}")
    print(f"\n{'='*62}\n🧳 你> 导出行程书\n{'='*62}")
    print(f"🤖 粤游通>\n{agent.handle('导出行程书')}")


def _print_qr(text: str) -> None:
    """终端打印 ASCII 二维码（需 pip install qrcode，无则跳过）。"""
    try:
        import qrcode
        qr = qrcode.QRCode(border=1)
        qr.add_data(text)
        qr.make(fit=True)
        qr.print_ascii(invert=True)
    except ImportError:
        print("  （提示：pip install qrcode 可显示扫码二维码）")


def _firewall_open(port: int = 8000) -> None:
    """尝试放行 Windows 防火墙端口（需管理员；失败给手动命令）。"""
    import subprocess
    cmd = ("netsh advfirewall firewall delete rule name=YuYouTong >nul 2>&1 & "
           f"netsh advfirewall firewall add rule name=YuYouTong dir=in action=allow "
           f"protocol=TCP localport={port}")
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, timeout=15)
        if r.returncode == 0:
            print(f"  ✔ 防火墙已放行端口 {port}")
            return
    except Exception:
        pass
    print("  ⚠ 防火墙放行失败（手机连不上时，用管理员运行：")
    print(f"     netsh advfirewall firewall add rule name=YuYouTong dir=in action=allow protocol=TCP localport={port}）")


def _ensure_access_token(env_path: Path | None = None) -> str:
    """局域网能访问就得有个门槛：没配 ACCESS_TOKEN 就生成一个写进 .env。

    web 起在 0.0.0.0 上，同一个 WiFi（宿舍、教室、咖啡馆）里的人都能连；没令牌
    等于把 LLM 额度、高德配额和行程存档一起交出去。令牌写进 .env 是为了重启后
    不变——只存内存的话，手机上扫码换来的登录态每次重启就失效。
    本机 127.0.0.1 的请求不受影响（见 webapp 的 access_token_guard）。
    """
    import os
    import secrets

    from gdt.config import PROJECT_ROOT, get
    tok = get("ACCESS_TOKEN")
    if tok:
        return tok
    tok = secrets.token_urlsafe(12)
    path = Path(env_path) if env_path else PROJECT_ROOT / ".env"
    line = f"ACCESS_TOKEN={tok}\n"
    try:
        old = path.read_text(encoding="utf-8") if path.exists() else ""
        # 删掉空的 ACCESS_TOKEN= 行，避免加载器先读到空值
        kept = "".join(ln for ln in old.splitlines(keepends=True)
                       if not ln.strip().startswith("ACCESS_TOKEN="))
        if kept and not kept.endswith("\n"):
            kept += "\n"
        path.write_text(kept + line, encoding="utf-8")
    except OSError:
        # 写不进去也不影响本次运行：至少这个进程里是有门槛的
        pass
    os.environ["ACCESS_TOKEN"] = tok
    return tok


def cmd_web(port: int = 8000) -> None:
    import uvicorn
    from webapp import app
    ip = lan_ip()
    tok = _ensure_access_token()
    url = f"http://{ip}:{port}/?token={tok}"
    print(BANNER)
    print("🌐 粤游通 Web UI 启动：")
    print(f"   本机访问  http://127.0.0.1:{port}   （本机免令牌）")
    print(f"   手机访问  {url}   （手机需与电脑同一 WiFi，扫码直达👇）")
    print(f"   访问令牌  {tok}   （已写入 .env；删掉那行 = 局域网也无需令牌）")
    from gdt.config import get as _cfg
    if not _cfg("TAVILY_API_KEY"):
        print("   搜索提示  未配 TAVILY_API_KEY，网页搜索只剩 Bing 一路"
              "（搜狗/360 会跳验证码）")
    _print_qr(url)
    _firewall_open(port)
    print("   Ctrl+C 退出\n")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")


def main() -> None:
    _utf8_stdout()
    parser = argparse.ArgumentParser(prog="粤游通", description="广东省旅游规划 Agent")
    sub = parser.add_subparsers(dest="cmd")

    p_chat = sub.add_parser("chat", help="一句话直连 agent")
    p_chat.add_argument("text")

    sub.add_parser("interactive", help="进入对话模式")
    sub.add_parser("demo", help="端到端演示")

    p_plan = sub.add_parser("plan", help="规划路线")
    p_plan.add_argument("spots", nargs="+", help="景点名（支持模糊匹配）")
    p_plan.add_argument("-d", "--days", type=int, default=None, help="天数（默认自动估算）")
    p_plan.add_argument("--start", default=None, help="出发城市（默认景点最多的城市）")
    p_plan.add_argument("--date", default=None, help="出发日期 YYYY-MM-DD（联动天气/车次）")
    p_plan.add_argument("--pace", choices=["compact", "standard", "relaxed"], default="standard",
                        help="节奏：compact紧凑 standard标准 relaxed从容")

    p_food = sub.add_parser("food", help="城市美食")
    p_food.add_argument("city")

    p_guides = sub.add_parser("guides", help="景点攻略聚合")
    p_guides.add_argument("spot")

    p_book = sub.add_parser("book", help="门票下单（草稿→确认→移交平台）")
    p_book.add_argument("spot")
    p_book.add_argument("--date", required=True, help="出行日期 YYYY-MM-DD")
    p_book.add_argument("--count", type=int, default=1, help="人数")
    p_book.add_argument("--confirm", action="store_true", help="直接确认并移交支付")
    p_book.add_argument("--open", action="store_true", help="确认后自动打开浏览器")

    p_trains = sub.add_parser("trains", help="12306高铁车次查询")
    p_trains.add_argument("from_city")
    p_trains.add_argument("to_city")
    p_trains.add_argument("--date", default=None)

    p_wx = sub.add_parser("weather", help="城市天气+客流预警")
    p_wx.add_argument("city")
    p_wx.add_argument("--date", default=None)

    p_kb = sub.add_parser("kb", help="RAG知识库（build/query/stats/clean/reembed）")
    p_kb.add_argument("action", choices=["build", "query", "stats", "clean", "reembed"])
    p_kb.add_argument("args", nargs="*", help="build:景点列表；query:问题")
    p_kb.add_argument("--spot", default=None)

    p_img = sub.add_parser("images", help="景区图片")
    p_img.add_argument("spot")

    p_web = sub.add_parser("web", help="启动Web UI（FastAPI+地图，默认0.0.0.0:8000，手机可访问）")
    p_web.add_argument("--port", type=int, default=8000, help="端口（默认 8000）")

    args = parser.parse_args()
    if args.cmd in (None, "interactive"):
        cmd_interactive(TripAgent())
    elif args.cmd == "chat":
        cmd_chat(TripAgent(), args.text)
    elif args.cmd == "plan":
        cmd_plan(args)
    elif args.cmd == "food":
        cmd_food(args)
    elif args.cmd == "guides":
        cmd_guides(args)
    elif args.cmd == "book":
        cmd_book(args)
    elif args.cmd == "trains":
        print(query_trains(args.from_city, args.to_city, args.date))
    elif args.cmd == "weather":
        print(city_weather(args.city, args.date))
    elif args.cmd == "kb":
        if args.action == "build":
            print(build_kb(args.args))
        elif args.action == "query":
            print(kb_answer(" ".join(args.args), args.spot))
        elif args.action == "clean":
            print(clean_kb())
        elif args.action == "reembed":
            n, sec = rebuild_embeddings()
            print(f"向量已重算：{n} 条，耗时 {sec:.1f}s")
        else:
            print(kb_stats())
    elif args.cmd == "images":
        spot, _ = match_spot(args.spot)
        print(format_images(spot) if spot else f"未找到 {args.spot}")
    elif args.cmd == "web":
        cmd_web(args.port)
    elif args.cmd == "demo":
        cmd_demo()


if __name__ == "__main__":
    main()

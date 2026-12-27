# Playwright 浏览器下单：只走到订单确认页，支付始终由人工完成
"""浏览器自动化下单（Playwright）：到“订单确认页”为止，绝不自动支付。

实测确认的美团页面边界（2026-10，浏览器实勘）：
- www.meituan.com（PC官网）= 企业展示站，无购票功能；城市站(gz.meituan.com)
  PC未登录会被重定向到营销页 —— 都不是自动化目标；
- i.meituan.com/deal/{id}（H5团购页）= 唯一正确目标，但强制登录
  （passport.meituan.com 手机验证码/扫码）；
- 因此 real 模式流程：H5视口打开团购页 → 检测登录墙 → 提示用户在弹出的
  窗口人工登录（登录态留在浏览器，之后免登录）→ 回到商品页后继续自动化
  → 止步订单确认页，支付永远人工。

依赖：pip install playwright && python -m playwright install chromium
"""
from __future__ import annotations

import sys
from pathlib import Path

from .booking import build_links, resolve_meituan_urls
from .config import get
from .data_spots import Spot


def _out(name: str) -> Path:
    """截图落到导出目录（走 config，不依赖当前工作目录）。"""
    d = Path(get("OUTPUT_DIR"))
    d.mkdir(parents=True, exist_ok=True)
    return d / name

MOCK_PAGE = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "mock_meituan.html"

SELECTORS = {
    # mock 演练页
    "search_input": "#kw",
    "search_button": "#search-btn",
    "product_card": ".product-card",
    "date_input": "#visit-date",
    "count_select": "#ticket-count",
    "submit_button": "#book-btn",
    "order_confirm": "#order-page",
    # 真实 H5 登录页（实勘确认，用于检测/辅助，登录本身人工完成）
    "login_phone_input": 'input[placeholder="请输入手机号"]',
    "login_sms_button": "text=获取验证码",
    "login_submit": 'button:has-text("登录")',
    # 登录后商品页（需登录态固化，暂以可配置文本兜底）
    "buy_button_candidates": ['text=立即抢购', 'text=立即购买', 'text=购买', '.buy-btn'],
    "date_picker_candidates": ['text=今天', 'text=明天', '.date-item'],
}

LOGIN_HOST = "passport.meituan.com"


def _flow(page, url: str, spot_name: str, date: str, count: int) -> str:
    """通用下单流程：到订单确认页为止。"""
    page.goto(url if url.startswith("http") else url, wait_until="domcontentloaded")
    page.fill(SELECTORS["search_input"], spot_name)
    page.click(SELECTORS["search_button"])
    page.wait_for_selector(SELECTORS["product_card"], timeout=15000)
    page.click(SELECTORS["product_card"])
    page.fill(SELECTORS["date_input"], date)
    page.select_option(SELECTORS["count_select"], str(count))
    page.click(SELECTORS["submit_button"])
    page.wait_for_selector(SELECTORS["order_confirm"], timeout=15000)
    return page.inner_text(SELECTORS["order_confirm"])


def browser_order_mock(spot_name: str, date: str, count: int, headless: bool = True) -> str:
    """对本地 mock 页面执行全流程，验证自动化链路（可重复、不碰真实平台）。"""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        page = browser.new_page()
        try:
            text = _flow(page, MOCK_PAGE.as_uri(), spot_name, date, count)
            browser.close()
            return f"✅ 自动化下单链路(到确认页)跑通：\n{text.strip()}"
        except Exception as e:
            shot = _out("mock_order_fail.png")
            page.screenshot(path=str(shot))
            browser.close()
            return f"❌ 流程失败：{e}\n截图已保存 {shot}"


def browser_order_real(spot: Spot, date: str, count: int, headless: bool = False) -> str:
    """真实模式：H5视口打开美团团购页 → 登录墙则等用户人工登录 → 继续到确认页。

    需浏览器里有美团登录态（首次会在登录页等待你手机验证码登录，之后免登录）。
    绝不自动支付；登录后的商品页选择器为可配置候选，失败截图人工接手。
    """
    from playwright.sync_api import sync_playwright
    urls = resolve_meituan_urls(spot.name, 1)
    target = urls[0] if urls else build_links(spot)["meituan_search"]
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        ctx = browser.new_context(viewport={"width": 390, "height": 844},
                                  user_agent="Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
                                             "AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/15E148")
        page = ctx.new_page()
        try:
            page.goto(target, wait_until="domcontentloaded", timeout=30000)
            # 登录墙：等用户在窗口里人工登录（最长3分钟），登录后自动跳回商品页
            if LOGIN_HOST in page.url:
                print(f"⏳ 检测到美团登录墙。请在弹出的窗口中登录（手机验证码），"
                      f"最长等待3分钟…\n   目标商品：{spot.name} · {date} · {count}人")
                page.wait_for_url(lambda u: LOGIN_HOST not in u, timeout=180000)
            page.wait_for_timeout(2500)
            # 商品页：尝试候选购买按钮（选择器需登录态持续观察校准）
            clicked = False
            for sel in SELECTORS["buy_button_candidates"]:
                btn = page.locator(sel).first
                if btn.count() and btn.is_visible():
                    btn.click()
                    clicked = True
                    break
            page.wait_for_timeout(1500)
            result = (f"已打开美团团购页并进入下单流程（{spot.name}，{date}，{count}人）。\n"
                      f"目标：{target}\n"
                      + ("" if clicked else
                         "⚠ 购买按钮未自动命中（页面结构或需登录校准），已截图，请在窗口中人工继续。\n")
                      + "请在页面内核对票种并完成支付（支付永远人工）。")
            page.screenshot(path=str(_out("real_order_step.png")))
            browser.close()
            return result
        except Exception as e:
            shot = _out("real_order_fail.png")
            shot.parent.mkdir(exist_ok=True)
            page.screenshot(path=str(shot))
            browser.close()
            return (f"⚠ 自动化受阻（{e}）。已截图 {shot}，请人工继续。直达链接：{target}")


def main() -> None:
    args = sys.argv[1:]
    if args and args[0] == "mock":
        name = args[1] if len(args) > 1 else "广州塔"
        date = args[2] if len(args) > 2 else "2026-11-01"
        count = int(args[3]) if len(args) > 3 else 2
        print(browser_order_mock(name, date, count))
    elif args and args[0] == "real":
        name = args[1] if len(args) > 1 else "广州塔"
        date = args[2] if len(args) > 2 else "2026-11-01"
        count = int(args[3]) if len(args) > 3 else 2
        from .data_spots import match_spot
        spot, _ = match_spot(name)
        if not spot:
            print(f"未找到景点 {name}")
            return
        print(browser_order_real(spot, date, count))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()

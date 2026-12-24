"""行程书导出：并发抓天气/车次/配图/住宿/比价，并生成对话可读文本。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from . import booking, report
from .agent_types import TripContext


def tool_export_report(ctx: TripContext, with_pdf: bool = True, *, weather_fn=None,
                      train_fn=None, image_fn=None, hotel_fn=None, overnight_fn=None,
                      compare_fn=None, chat_fn=None, adopt_fn=None) -> str:
    """导出行程书。with_pdf=False 只出 md/html，PDF 交给调用方后台补。"""
    if not ctx.itinerary:
        if ctx.options:   # 有方案未采用 → 自动采用第一个
            adopt_fn(ctx, ctx.options[0][0])
        else:
            return "还没有行程。先发给我一些景点（或说“三水区一日游 漂流爬山”拿现成方案）"
    it = ctx.itinerary
    bundle = ctx.bundle
    if bundle is None:
        # 记回会话里：导一次已经抓过天气/高铁/配图/住宿，再导一次不该重抓。
        # 行程一改（规划/加景点/撤景点/重排）都会换新的 bundle，不会用旧块。
        bundle = ctx.bundle = report.ReportBundle(itinerary=it)

    def _weather_blocks() -> list[tuple[str, str]]:
        if bundle.weather_blocks or not it.start_date:
            return []
        days = it.days[:5]

        def one(d):
            try:
                return (f"第{d.index}天 · {d.cities[0]} · {d.date}",
                        weather_fn(d.cities[0], d.date))
            except Exception:
                return None

        # 逐日天气彼此独立，串行一条就是一次往返
        with ThreadPoolExecutor(max_workers=min(4, len(days) or 1)) as ex:
            return [x for x in ex.map(one, days) if x]

    def _train_blocks() -> list[str]:
        if bundle.train_blocks:
            return []
        seq = list(dict.fromkeys(c for d in it.days for c in d.cities))
        legs: list[tuple[str, str, str | None]] = []
        for a, b in zip(seq, seq[1:]):
            if len(legs) >= 3:      # 四城三天以内够用；再多行程书里也读不下去
                break
            date = next((d.date for d in it.days if b in d.cities and d.date), "")
            legs.append((a, b, date or None))
        if not legs:
            return []

        def one(leg: tuple[str, str, str | None]) -> str:
            a, b, date = leg
            try:
                return train_fn(a, b, date)
            except Exception as e:
                return f"{a} → {b} 查询失败：{e}"

        # 多段城际查询互不依赖，并发执行。
        # 最多三路：12306 按出口 IP 限流，再多就是自己撞风控。
        with ThreadPoolExecutor(max_workers=min(3, len(legs))) as ex:
            return list(ex.map(one, legs))

    def _image_blocks() -> list[tuple[str, str]]:
        if bundle.image_blocks:
            return []
        spots = list({s.id: s for s in it.spot_list()}.values())

        def _thumb(s) -> tuple[str, str] | None:
            try:
                imgs = image_fn(s, 1)
                return (s.name, imgs[0]["thumb"]) if imgs else None
            except Exception:
                return None

        # 每个景点一次图搜（冷启动 1 秒级），8 个景点串着抓要等到怀疑没反应
        with ThreadPoolExecutor(max_workers=min(4, len(spots) or 1)) as ex:
            return [x for x in ex.map(_thumb, spots) if x]

    def _hotel_scope() -> str:
        """住宿缓存键里的"日期 + 偏好"：同一座城市换日期、换节奏就该重算。"""
        ds = [d.date for d in it.days if d.date]
        bits: list[str] = []
        if ds:
            bits.append(f"{ds[0]}~{ds[-1]}" if len(ds) > 1 else ds[0])
        if it.pace and it.pace != "standard":
            bits.append(f"节奏:{it.pace}")
        if it.budget:
            bits.append(f"预算:{int(it.budget)}")
        return " ".join(bits)

    def _hotel_blocks() -> list[tuple[str, str]]:
        if bundle.hotel_blocks:
            return []
        scope = _hotel_scope()
        cities = overnight_fn(it)[:2]

        def one(c: str):
            try:
                return (c, hotel_fn(c, scope=scope))
            except Exception:
                return None

        # 两城过夜的搜索与总结互不依赖，并发查询。
        if len(cities) > 1:
            with ThreadPoolExecutor(max_workers=len(cities)) as ex:
                return [x for x in ex.map(one, cities) if x]
        return [x for x in (one(c) for c in cities) if x]

    def _compare_blocks() -> list[dict]:
        """门票比价板块：只列收费景点（ticket>0），去重，保留行程里的出现顺序。"""
        if bundle.compare_blocks:
            return []
        spots = list({s.id: s for s in it.spot_list()}.values())
        paid = [s for s in spots if s.ticket > 0]
        if not paid:
            return []

        def one(s):
            try:
                return compare_fn(s.name)
            except Exception:
                return None

        # 每个景点一次实时查价 + 直达解析（单次 2~3 秒），景点间并发；
        # 同一景点 30 分钟内走 compare_data 缓存，重复导出/先问过价都不再联网。
        with ThreadPoolExecutor(max_workers=min(4, len(paid))) as ex:
            return [x for x in ex.map(one, paid) if x]

    # 天气、高铁、配图、住宿、比价互不依赖，并发执行。
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(f) for f in (_weather_blocks, _train_blocks,
                                       _image_blocks, _hotel_blocks, _compare_blocks)]
        weather_b, train_b, image_b, hotel_b, compare_b = (f.result() for f in futs)
    bundle.weather_blocks = bundle.weather_blocks or weather_b
    bundle.train_blocks = bundle.train_blocks or train_b
    bundle.image_blocks = bundle.image_blocks or image_b
    bundle.hotel_blocks = bundle.hotel_blocks or hotel_b
    bundle.compare_blocks = bundle.compare_blocks or compare_b

    drafts = booking.list_orders()
    if drafts:
        bundle.order_lines = [
            f"{d.order_id} {d.spot_name} ×{d.count} {d.date} ¥{d.total_est:g}（{d.status_cn()}）"
            for d in drafts
        ]
    result = report.export_report(bundle, with_pdf=with_pdf)
    md, htmlp = result[0], result[1]
    pdfp = result[2] if len(result) > 2 else None
    ctx.last_export = (md, htmlp) if pdfp is None else (md, htmlp, pdfp)
    # 对话里直接给可读的文本版行程书，不只给本机文件路径；
    # HTML/PDF/MD 的直开按钮由调用方（/api/export 的 files 字段）按导出文件给。
    return chat_fn(it, bundle, ctx.last_export,
                             pdf_pending=(not with_pdf and pdfp is None))

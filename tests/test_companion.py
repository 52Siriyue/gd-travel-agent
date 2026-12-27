# 测试：人群画像、餐食推荐与一日游提示
"""人群画像、餐食与一日游提示测试。"""
from __future__ import annotations

import gdt.agent as A
import gdt.companion as C
from pathlib import Path
from gdt.agent import TOOL_SPECS, _dispatch, tool_plan_options
from gdt.planner import GAP_MIN, plan_route, format_itinerary
from gdt.data_spots import match_spot, match_spots_in_text, recommend
import gdt.report as report
import tempfile
import webapp

from helpers import _offline_agent, _spots

def test_comp_detect_explicit_words():
    assert C.detect_explicit("带孩子和爸妈")[0] == ["elders", "family"]
    assert C.detect_explicit("带娃")[0] == ["family"]
    assert C.detect_explicit("和女朋友一起")[0] == ["couple"]
    assert C.detect_explicit("和室友去毕业旅行")[0] == ["friends"]
    assert C.detect_explicit("带爸妈")[0] == ["elders"]
    assert C.detect_explicit("一个人去")[0] == ["solo"]
    # 否定改口：不跟朋友了 → 只剩亲子
    assert C.detect_explicit("不跟朋友了，带小孩")[0] == ["family"]
    # 景点名“情侣路”不是人群说法
    assert C.detect_explicit("情侣路 怎么玩")[0] == []
    assert C.detect_explicit("规划 情侣路 欢乐港湾 1天")[0] == []


def test_comp_infer_from_spots_and_tags():
    def names(*ns):
        return [match_spot(n)[0] for n in ns]

    f = C.infer(names("长隆野生动物世界", "珠海长隆海洋王国"))
    assert f["mode"] == "inferred" and f["primary"] == "family" and f["confidence"] >= 0.9
    assert any("长隆野生动物世界" in e for e in f["members"][0]["evidence"])
    c = C.infer(names("情侣路", "欢乐港湾"))
    assert c["primary"] == "couple" and c["confidence"] >= 0.9
    fr = C.infer(names("长隆欢乐世界"))
    assert fr["primary"] == "friends"
    e = C.infer(names("清晖园", "沙湾古镇"))
    assert e["primary"] == "elders" and 0.3 <= e["confidence"] <= 0.9
    # 复合画像：亲子 + 带老人
    comp = C.infer(names("长隆野生动物世界", "清晖园", "沙湾古镇"))
    assert comp["primary"] == "family" and len(comp["members"]) == 2
    assert "elders" in [m["key"] for m in comp["members"]]
    # 只有玩法标签也能推断
    assert C.infer([], extra_text="亲子乐园 动物园")["primary"] == "family"
    assert C.infer([], extra_text="夜景 摩天轮 海滨")["primary"] == "couple"
    assert C.infer([], extra_text="滑雪 漂流 刺激")["primary"] == "friends"
    # 没线索不硬贴标签
    assert C.infer(names("陈家祠"))["mode"] in ("none", "inferred")


def test_comp_inferred_adjusts_itinerary_and_books():
    ag = _offline_agent()
    out = ag.handle("广州出发 规划 长隆野生动物世界 珠海长隆海洋王国 2天")
    it = ag.ctx.itinerary
    assert it and it.companion == "family" and it.companion_info["mode"] == "inferred"
    assert "已按亲子出行调整" in out and "推断" in out and "置信度" in out
    assert it.pace == "relaxed", it.pace
    assert any("💡" in w for w in it.warnings)
    assert "已按亲子出行调整" in format_itinerary(it)
    md = report.build_markdown(report.ReportBundle(it))
    html = report.build_html(report.ReportBundle(it))
    assert "已按亲子出行调整" in md and "已按亲子出行调整" in html
    assert any("儿童" in x for x in report.packing_list(it))
    # 情侣：标准节奏 + 夜景/观景提示，跟亲子明显不同
    ag2 = _offline_agent()
    ag2.handle("广州出发 规划 情侣路 欢乐港湾 2天")
    it2 = ag2.ctx.itinerary
    assert it2.companion == "couple" and it2.pace == "standard"
    assert any("夜景" in w for w in it2.warnings)
    assert it2.companion_note != it.companion_note


def test_comp_explicit_beats_inference():
    ag = _offline_agent()
    ag.handle("广州出发 情侣游 规划 长隆野生动物世界 1天")
    it = ag.ctx.itinerary
    assert it.companion == "couple" and it.companion_info["mode"] == "explicit"
    assert "你明确说的" in it.companion_note
    # 规划里点名的“情侣路”不应被当成说“情侣”
    ag2 = _offline_agent()
    ag2.handle("广州出发 规划 情侣路 欢乐港湾 1天")
    assert ag2.ctx.itinerary.companion == "couple"
    assert ag2.ctx.itinerary.companion_info["mode"] == "inferred"


def test_comp_inferred_profile_follows_add_remove_spots():
    ag = _offline_agent()
    ag.handle("广州出发 规划 长隆欢乐世界 长隆野生动物世界 2天")
    it = ag.ctx.itinerary
    assert it.companion in ("friends", "family")
    mode0 = it.companion_info["mode"]
    assert mode0 == "inferred"
    ag.handle("把长隆欢乐世界撤掉")
    it = ag.ctx.itinerary
    assert it.companion == "family" and it.companion_info["mode"] == "inferred"
    # 加情侣路 → 复合画像（亲子 + 情侣），主画像仍是亲子
    ag.handle("加上情侣路")
    it = ag.ctx.itinerary
    assert it.companion == "family" and len(it.companion_info["members"]) == 2
    # 撤掉动物世界只剩情侣路 → 重算为情侣
    ag.handle("把长隆野生动物世界撤掉")
    it = ag.ctx.itinerary
    assert it.companion == "couple", (it.companion, _spots(it))
    assert "已按情侣出行调整" in it.companion_note


def test_comp_switch_group_rewrites_and_clears_old():
    ag = _offline_agent()
    ag.handle("广州出发 同学游 规划 长隆欢乐世界 广州塔 1天")
    it = ag.ctx.itinerary
    assert it.companion == "friends" and it.companion_info["mode"] == "explicit"
    old_note = it.companion_note
    reply = ag.handle("其实有人带娃")
    it = ag.ctx.itinerary
    assert it.companion == "family" and it.companion_info["mode"] == "explicit"
    assert "长隆欢乐世界" not in _spots(it) and "长隆野生动物世界" in _spots(it)
    assert it.pace == "relaxed"
    assert "已按亲子出行重排：" in reply and "去掉长隆欢乐世界" in reply
    assert "）：" not in reply.split("重排：", 1)[1].split("；", 1)[0]
    assert "同学朋友" not in it.companion_note and old_note != it.companion_note
    # 旧人群的提示不残留
    assert not any("夜市" in w or "宵夜" in w for w in it.warnings)
    assert any("亲子" in w or "儿童" in w or "推车" in w for w in it.warnings)
    # 再改成情侣：同学/亲子偏好都不残留
    reply2 = ag.handle("改成情侣游")
    it = ag.ctx.itinerary
    assert it.companion == "couple" and "已按情侣出行重排：" in reply2
    assert "亲子" not in it.companion_note and "同学" not in it.companion_note
    assert it.pace == "standard"
    assert format_itinerary(it).count("已按") == 1


def test_comp_pref_tweaks_keep_explicit_group():
    # 不想去主题乐园：换掉长隆欢乐世界，保持同学朋友（别被推断冲掉）
    ag = _offline_agent()
    ag.handle("广州出发 同学游 规划 长隆欢乐世界 广州塔 1天")
    r = ag.handle("不想去主题乐园")
    it = ag.ctx.itinerary
    assert it.companion == "friends" and it.companion_info["mode"] == "explicit"
    assert "长隆欢乐世界" not in _spots(it) and "避开主题乐园" in r
    assert "已按同学朋友出行重排：" in r
    # 多安排夜景：换进夜游类点位并说改了什么
    ag2 = _offline_agent()
    ag2.handle("广州出发 同学游 规划 陈家祠 沙面岛 1天")
    r2 = ag2.handle("多安排夜景")
    it2 = ag2.ctx.itinerary
    assert it2.companion == "friends"
    assert "多安排夜景" in r2 and "换成" in r2
    assert "陈家祠" not in _spots(it2)
    # 预算省点：付费景点换成免费同契合景点
    ag3 = _offline_agent()
    ag3.handle("广州出发 同学游 规划 长隆欢乐世界 1天")
    r3 = ag3.handle("预算再省点")
    it3 = ag3.ctx.itinerary
    assert "长隆欢乐世界" not in _spots(it3) and "免费" in r3 and "预算" in r3 or "省预算" in r3
    assert it3.ticket_total == 0 and it3.companion == "friends"
    # 老人腿脚不好别爬台阶：去掉白云山，保留显式带老人
    ag4 = _offline_agent()
    ag4.handle("广州出发 带爸妈 规划 陈家祠 沙湾古镇 1天")
    ag4.handle("把白云山加到第1天")
    r4 = ag4.handle("老人腿脚不好别爬台阶")
    it4 = ag4.ctx.itinerary
    assert it4.companion == "elders" and it4.companion_info["mode"] == "explicit"
    assert "白云山" not in _spots(it4) and "已按带老人出行重排：" in r4
    assert "爬" in r4


def test_comp_llm_path_tools_and_dispatch():
    names = [s["function"]["name"] for s in TOOL_SPECS]
    assert "set_companion" in names
    pt = next(s for s in TOOL_SPECS if s["function"]["name"] == "plan_trip")
    assert "companion" in pt["function"]["parameters"]["properties"]
    ctx = A.TripContext()
    out = _dispatch(ctx, "plan_trip", {"spots": "长隆欢乐世界 广州塔", "days": 1,
                                       "origin": "广州", "companion": "同学出游"})
    assert ctx.itinerary.companion == "friends" and "已按同学朋友出行调整" in out
    assert "你明确说的" in ctx.itinerary.companion_note
    out2 = _dispatch(ctx, "set_companion", {"text": "这次带爸妈", "companion": "带爸妈"})
    assert ctx.itinerary.companion == "elders" and "已按带老人出行重排：" in out2
    out3 = _dispatch(ctx, "set_companion", {"prefer": "", "avoid": "主题乐园", "text": "不想去主题乐园"})
    assert "避开主题乐园" in out3
    # 标签推断路径：只给玩法标签也能推
    ctx2 = A.TripContext()
    o = tool_plan_options(ctx2, "三水区", tags="漂流 爬山 刺激")
    assert ctx2.companion == "friends" and "已按同学朋友出行调整" in o
    # 显式参数优先于标签推断
    ctx3 = A.TripContext()
    o3 = tool_plan_options(ctx3, "三水区", tags="漂流 爬山", companion_arg="亲子游")
    assert ctx3.companion == "family" and "你明确说的" in o3


def test_comp_direct_does_not_hijack_other_branches():
    ag = _offline_agent()
    assert ag._direct_companion("广州塔 门票 多少钱") is None
    assert ag._direct_companion("带娃去长隆野生动物世界适合吗") is None
    assert ag._direct_companion("长隆野生动物世界怎么样") is None
    # 无行程时纯陈述只记下，不报错
    ag2 = _offline_agent()
    msg = ag2.handle("这次带娃")
    assert "已记下" in msg and ag2.ctx.companion == "family" and ag2.ctx.companion_explicit
    # 记下后再规划直接生效
    ag2.handle("广州出发 规划 长隆欢乐世界 1天")
    assert ag2.ctx.itinerary.companion == "family"
    assert "长隆欢乐世界" not in _spots(ag2.ctx.itinerary)


def test_comp_webapp_payload_roundtrip():
    ag = _offline_agent()
    ag.handle("广州出发 规划 长隆野生动物世界 珠海长隆海洋王国 2天")
    it = ag.ctx.itinerary
    d = webapp._itinerary_payload(it)
    assert d["companion"] == "family" and d["companion_note"] == it.companion_note
    assert d["companion_info"] and d["companion_info"]["mode"] == "inferred"
    it2 = webapp._itinerary_from_payload(d)
    assert it2.companion == "family" and it2.companion_info["mode"] == "inferred"
    assert "已按亲子出行调整" in it2.companion_note
    assert it2.pace == it.pace


def test_city_days_direct_plan_chaozhou_elders():
    """城市+天数且未点名景点：规则直通排行程，不走 LLM，只出目的地城市景点。"""
    from types import SimpleNamespace
    import gdt.agent as A

    q = ("下周末从广州出发，带爸妈去潮州玩两天，不想爬山、不想太赶，"
         "预算别太高，帮我排个行程")
    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=True)
    called = {"llm": 0}

    def no_llm(*a, **k):
        called["llm"] += 1
        raise AssertionError("城市+天数应规则直通，不该调用 LLM")

    ag._llm_turn = no_llm
    evs = list(ag._handle_stream(q))
    txt = "".join(p for k, p in evs if k == "text")
    it = ag.ctx.itinerary
    assert called["llm"] == 0
    assert any(k == "plan" for k, _ in evs), "直通排完要推 plan 事件"
    assert evs[0][0] == "status" and "规则直通" in evs[0][1], evs[:3]
    assert "规划 2 天行程" in txt and "从 广州 出发" in txt, txt[:120]
    assert "惠州西湖" not in txt and "凤凰山天池" not in txt, txt
    assert it and it.origin_city == "广州" and it.companion == "elders"
    assert it.pace == "relaxed", it.pace
    assert ag.ctx.companion_prefs.get("save_money") is True
    names = [v.spot.name for d in it.days for v in d.visits]
    assert names and all(v.spot.city == "潮州" for d in it.days for v in d.visits), names
    assert "潮州古城" in names and "广济桥" in names, names


def test_city_days_direct_plan_couple_guangzhou_and_family_foshan():
    """情侣广州两天、带娃佛山一天都走同一条确定性直通链路，目的地城市不串。"""
    from types import SimpleNamespace
    import gdt.agent as A

    for q, origin, city, comp in [
        ("从深圳出发，情侣广州两天", "深圳", "广州", "couple"),
        ("从广州出发，带娃佛山一天", "广州", "佛山", "family"),
    ]:
        ag = A.TripAgent()
        ag.llm = SimpleNamespace(available=True)
        ag._llm_turn = lambda *a, **k: (_ for _ in ()).throw(AssertionError("不该调 LLM"))
        evs = list(ag._handle_stream(q))
        txt = "".join(p for k, p in evs if k == "text")
        it = ag.ctx.itinerary
        assert it and any(k == "plan" for k, _ in evs), (q, evs)
        assert it.origin_city == origin and it.companion == comp, (q, it.origin_city, it.companion)
        cities = {v.spot.city for d in it.days for v in d.visits}
        assert cities == {city}, (q, cities, txt[:100])
        assert f"从 {origin} 出发" in txt, txt[:120]


def test_city_days_without_origin_asks_then_resolves_pending():
    """只给城市+天数、没给起点时仍先问起点，回答后按已选景点直接排。"""
    from types import SimpleNamespace
    import gdt.agent as A

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=True)
    ag._llm_turn = lambda *a, **k: (_ for _ in ()).throw(AssertionError("不该调 LLM"))
    out = ag.handle("情侣广州两天")
    assert "从哪个城市出发" in out and ag.ctx.itinerary is None, out[:100]
    assert ag.ctx.pending_plan and ag.ctx.pending_plan["days"] == 2
    out2 = ag.handle("深圳出发")
    it = ag.ctx.itinerary
    assert it and it.origin_city == "深圳" and it.companion == "couple", (out2[:80], it)
    assert all(v.spot.city == "广州" for d in it.days for v in d.visits)
    assert ag.ctx.pending_plan is None


def test_city_plan_status_asks_origin_not_completed_then_plans():
    """起点补问状态不能写“已完成排程”；真排出行程且 rev 变化才发。"""
    from types import SimpleNamespace
    import gdt.agent as A

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=True)
    ag._llm_turn = lambda *a, **k: (_ for _ in ()).throw(AssertionError("不该调 LLM"))
    evs = list(ag._handle_stream("这周六想和女朋友在广州玩一天，晚上想去江边看看夜景"))
    statuses = [p for k, p in evs if k == "status"]
    txt = "".join(p for k, p in evs if k == "text")
    assert "从哪个城市出发" in txt, txt[:120]
    assert any("⚡ 先确认出发地" in s for s in statuses), statuses
    assert not any("已完成排程" in s for s in statuses), statuses
    assert not any(k == "plan" for k, _ in evs), "补问起点没有新行程，不该推 plan"
    assert ag.ctx.pending_plan and ag.ctx.rev == 0

    # 带起点真正排程：才发“已完成排程”并推 plan
    ag2 = A.TripAgent()
    ag2.llm = SimpleNamespace(available=True)
    ag2._llm_turn = lambda *a, **k: (_ for _ in ()).throw(AssertionError("不该调 LLM"))
    evs2 = list(ag2._handle_stream("从深圳出发，情侣广州两天"))
    statuses2 = [p for k, p in evs2 if k == "status"]
    assert any("⚡ 规则直通：已在目的地城市内完成排程" in s for s in statuses2), statuses2
    assert any(k == "plan" for k, _ in evs2)
    assert ag2.ctx.itinerary and ag2.ctx.rev > 0


def test_city_days_couple_guangzhou_one_day_relaxed_two_spots():
    """情侣广州一天+别太赶：只排 2 个点（含明说的珠江夜游），空档留白不再补第 3 个。"""
    from types import SimpleNamespace
    import gdt.agent as A

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    orig = A.geocode_city
    A.geocode_city = lambda *a, **k: (_ for _ in ()).throw(AssertionError("离线地标不该联网"))
    try:
        out = ag.handle("这周六想和女朋友在广州玩一天，别太赶也别太贵，"
                        "晚上想去江边看看夜景，帮我排个行程")
        assert "从哪个城市出发" in out, out[:80]
        out2 = ag.handle("华南农业大学出发")
    finally:
        A.geocode_city = orig
    it = ag.ctx.itinerary
    assert it and len(it.days) == 1, out2[:120]
    visits = it.days[0].visits
    names = [v.spot.name for v in visits]
    assert len(visits) == 2, names
    assert all(v.spot.city == "广州" for v in visits), names
    assert "珠江夜游" in names, names
    # 从容节奏主动留白：不列“可加：xxx”，空档写自由活动/午餐休息/附近歇脚
    assert "可加：" not in out2 and "补点" not in out2, out2
    assert "附近歇脚" in out2 and "自由活动" in out2, out2[-500:]


def test_city_days_no_climb_filters_mountains_and_keeps_supplement():
    """带“不想爬山”的从容版：白云山类仍被过滤，明说的珠江夜游保留，2 个点不补第 3 个。"""
    from types import SimpleNamespace
    import gdt.agent as A

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    ag.handle("这周六想和女朋友在广州玩一天，别太赶，不想爬山，"
              "晚上想去江边看看夜景，帮我排个行程")
    out = ag.handle("广州出发")
    it = ag.ctx.itinerary
    names = _spots(it)
    assert it and len(names) == 2, (out[:120], names)
    assert "白云山" not in names and "帽峰山" not in names and "白水寨风景名胜区" not in names, names
    assert all(v.spot.city == "广州" for d in it.days for v in d.visits), names
    assert "珠江夜游" in names, names
    assert "可加：" not in out, out[-400:]


def test_city_days_elders_one_day_strength_stays_relaxed():
    """带老人：节奏仍从容，不爬山、不去远郊森林公园，补点后一天也不超过 3 个。"""
    from types import SimpleNamespace
    import gdt.agent as A

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    ag.handle("带爸妈在广州玩一天，不想太赶，帮我排个行程")
    ag.handle("广州出发")
    it = ag.ctx.itinerary
    names = _spots(it)
    assert it.companion == "elders" and it.pace == "relaxed", (it.companion, it.pace)
    assert 1 <= len(names) <= 3, names
    assert "白云山" not in names and "流溪河森林公园" not in names, names
    assert all(v.spot.city == "广州" for d in it.days for v in d.visits), names
    assert all(v.leave_min <= 20 * 60 for d in it.days for v in d.visits), \
        [(v.spot.name, v.leave) for d in it.days for v in d.visits]


def test_direct_companion_budget_amount_replans_and_shows_budget_line():
    """带金额的追问：itinerary.budget 落成 400，回复开头和行程书都带预算核查口径。"""
    from types import SimpleNamespace
    import gdt.agent as A
    import gdt.report as report

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    ag.handle("这周六想和女朋友在广州玩一天，别太赶也别太贵，"
              "晚上想去江边看看夜景，帮我排个行程")
    ag.handle("华南农业大学出发")
    before = _spots(ag.ctx.itinerary)
    reply = ag.handle("预算再省一点吧，收费的项目能免就免，帮我压到 400 以内")
    it = ag.ctx.itinerary
    assert it.budget == 400, it.budget
    assert "已按预算 ¥400/人 重排：" in reply, reply[:100]
    assert "预算核查" in reply and "在预算内" in reply, reply[-300:]
    # 不超预算时保留原景点，只在预算核查行注明“在预算内”
    assert _spots(it) == before, (before, _spots(it))
    text = format_itinerary(it)
    assert "预算 ¥400/人" in text and "预计人均" in text, text[:160]
    md = report.build_markdown(report.ReportBundle(it))
    html = report.build_html(report.ReportBundle(it))
    assert "预算 ¥400/人" in md and "预算 ¥400/人" in html


def test_direct_companion_budget_over_limit_suggests_free_alternative():
    """预算不够：输出“超出 ¥X”并保留免费替代建议。"""
    from types import SimpleNamespace
    import gdt.agent as A

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    ag.handle("广州出发 规划 长隆野生动物世界 1天")
    reply = ag.handle("预算压到100以内")
    it = ag.ctx.itinerary
    assert it.budget == 100, it.budget
    assert "已按预算 ¥100/人 重排：" in reply, reply[:100]
    assert "超出 ¥" in reply, reply[-300:]
    assert "省钱方案" in reply and "免费" in reply, reply[-300:]


def test_direct_companion_non_amount_save_money_keeps_budget_zero():
    """“预算再省点”没有金额：只走省预算偏好，不产生数字预算，也不出预算核查行。"""
    from types import SimpleNamespace
    import gdt.agent as A

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    ag.handle("广州出发 同学游 规划 长隆欢乐世界 1天")
    reply = ag.handle("预算再省点")
    it = ag.ctx.itinerary
    assert it.budget == 0, it.budget
    assert "预算核查" not in reply and "预算核查" not in format_itinerary(it)
    assert "长隆欢乐世界" not in _spots(it), _spots(it)


def test_relaxed_never_says_hurry_in_same_reply():
    """“别太赶”识别为 relaxed 后，不能一边说从容一边说会比这个节奏更赶。"""
    import re as _re
    from types import SimpleNamespace
    import gdt.agent as A

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    ag.handle("这周六想和女朋友在广州玩一天，别太赶也别太贵，"
              "晚上想去江边看看夜景，帮我排个行程")
    out = ag.handle("华南农业大学出发")
    it = ag.ctx.itinerary
    assert it and it.pace == "relaxed", it.pace if it else None
    assert not _re.search(r"会比.*更赶", out), out
    assert "更赶" not in out, out
    assert "从容" in out, out
    # 如果触发了容量提示，只能是柔和建议而不是“更赶”
    if "建议排" in out:
        assert ("想更松" in out or "撤掉一个点" in out), out[-400:]
    # 不能跨过 23:00；当天结束时间合理；从容节奏收敛为 2 个点并留白
    assert all(v.leave_min < 23 * 60 for d in it.days for v in d.visits)
    assert len([v for d in it.days for v in d.visits]) == 2, _spots(it)
    assert "可加：" not in out and "附近歇脚" in out, out[-400:]


def test_default_food_budget_is_zero_and_budget_scope_excludes_dining():
    """默认不再拍脑袋算餐饮 ¥100/人：food_budget=0，预算口径明确不含餐饮。"""
    from types import SimpleNamespace
    import gdt.agent as A
    import gdt.report as report
    from gdt.planner import budget_overview, budget_total

    spots = [match_spot(n)[0] for n in ("广州塔", "沙面岛", "珠江夜游")]
    it = plan_route(spots, days=1, start_city="广州", budget=400)
    assert it.food_budget == 0, it.food_budget
    ov = budget_overview(it)
    assert "餐饮¥" not in ov and "餐饮预估" not in ov, ov
    assert "门票+交通" in ov and "不含餐饮" in ov and "在预算内" in ov, ov
    line = [w for w in it.warnings if "预算核查" in w][0]
    assert "餐饮¥" not in line and "门票¥" in line and "不含餐饮" in line, line
    assert "≈ 人均 ¥" in line
    text = format_itinerary(it)
    assert "餐饮预估" not in text and "餐饮¥" not in text, text[:300]
    assert "不含餐饮" in text, text[:300]
    md = report.build_markdown(report.ReportBundle(it))
    html = report.build_html(report.ReportBundle(it))
    chat = A._chat_report_text(it, report.ReportBundle(it), ())
    for out in (md, html, chat):
        assert "餐饮预估" not in out and "餐饮¥" not in out, out[:300]
        assert "不含餐饮" in out, out[:300]
    assert "🍜" in text and "🍚" in text, "美食推荐保留但不带金额"

    # 无预算行程：不出现任何餐饮金额，也不打扰（不强行塞预算总览）
    it0 = plan_route(spots, days=1, start_city="广州")
    assert it0.food_budget == 0
    assert budget_overview(it0) == ""
    t0 = format_itinerary(it0)
    assert "餐饮预估" not in t0 and "餐饮¥" not in t0
    assert "预算核查" not in t0 and "不含餐饮" not in t0

    payload = webapp._itinerary_payload(it)
    assert payload["food_budget"] == 0
    assert "不含餐饮" in payload["budget_overview"]
    assert abs(payload["budget_total"] - round(budget_total(it), 1)) < 0.01


def test_dining_ask_only_once_after_numeric_budget_and_reply_recalculates():
    """首次给数字预算只问一次餐饮；先按不含餐饮核查，回“餐饮 100”后计入并重算。"""
    from types import SimpleNamespace
    import gdt.agent as A
    import gdt.report as report
    from gdt.planner import budget_total, transport_cost_info, TICKET_PRICE_NOTE

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    r1 = ag.handle("这周六想和女朋友在广州玩一天，别太赶也别太贵，"
                   "晚上想去江边看看夜景，帮我排个行程")
    r2 = ag.handle("华南农业大学出发")
    it = ag.ctx.itinerary
    assert it and it.budget == 0 and it.food_budget == 0
    assert "餐饮预估" not in r2 and "餐饮¥" not in r2
    assert "餐饮还没算进预算" not in r2 and "餐饮还没算进预算" not in r1, "没给数字预算不该追问"
    # 首次明确数字预算：先按不含餐饮出核查，末尾补询问句（仅一次）
    r3 = ag.handle("预算压到 400 以内")
    it = ag.ctx.itinerary
    assert it.budget == 400 and it.food_budget == 0, (it.budget, it.food_budget)
    assert r3.count("餐饮还没算进预算") == 1, r3[-400:]
    assert "门票+交通，不含餐饮住宿" in r3, r3[:260]
    assert "预算核查" in r3 and "不含餐饮" in r3 and "餐饮¥" not in r3, r3[-400:]
    assert "餐饮还没算进预算" in r3.rstrip().splitlines()[-1], "询问句应在回复末尾"
    # 再改一次预算也不重复追问
    r3b = ag.handle("预算再压到 380 以内")
    assert "餐饮还没算进预算" not in r3b, r3b[-300:]
    ag.handle("预算压到 400 以内")
    # 回“餐饮 100”：按人均每天计入，重算门票+餐饮+交通
    r4 = ag.handle("餐饮 100")
    it = ag.ctx.itinerary
    assert it.food_budget == 100, it.food_budget
    assert "餐饮还没算进预算" not in r4, r4
    assert "已按餐饮 ¥100/人/天 计入：" in r4, r4
    total = budget_total(it)
    info = transport_cost_info(it)
    assert abs(total - (it.ticket_total + 100 + info["cost"])) < 1e-6, total
    assert "餐饮¥100" in r4, r4
    assert f"门票¥{it.ticket_total:g}（{TICKET_PRICE_NOTE}） + 餐饮¥100 + 交通约¥{info['cost']:g}（" in r4, r4
    assert f"≈ 人均 ¥{total:g}（预算 ¥400" in r4, r4
    assert "预算核查" in format_itinerary(it) or "预算 ¥400/人" in format_itinerary(it)
    assert "餐饮¥100" in format_itinerary(it), format_itinerary(it)[:260]
    md = report.build_markdown(report.ReportBundle(it))
    assert "餐饮¥100" in md and "门票+餐饮+交通" in md, md[:400]
    # 已计入后换话题/再规划也不重复问餐饮
    r5 = ag.handle("预算再省点")
    assert "餐饮还没算进预算" not in r5, r5[-300:]
    assert ag.ctx.itinerary.food_budget == 100, "换偏好重建应保留已填餐饮预算"


def test_dining_decline_never_asks_again_and_unrelated_not_misread():
    """回“不含餐饮/不用”后不再追问；答非所问不误当餐饮回答，也不重复追问。"""
    from types import SimpleNamespace
    import gdt.agent as A

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    ag.handle("这周六想和女朋友在广州玩一天，帮我排个行程")
    ag.handle("华南农业大学出发")
    r = ag.handle("预算压到 400 以内")
    assert r.count("餐饮还没算进预算") == 1, r[-300:]
    # 回别的句子：不误判成餐饮回答，也不重复追问
    before = _spots(ag.ctx.itinerary)
    r_other = ag.handle("把沙面撤掉")
    assert "已按餐饮" not in r_other and "不含餐饮" not in r_other, r_other[:200]
    assert "餐饮还没算进预算" not in r_other, r_other[-300:]
    assert ag.ctx.itinerary.food_budget == 0
    assert len(_spots(ag.ctx.itinerary)) < len(before), "无关句应走原有路由（撤景点）"
    # 再提预算也不重复追问
    r2 = ag.handle("预算压到 420 以内")
    assert "餐饮还没算进预算" not in r2, r2[-300:]
    # 新会话：回“不含餐饮”后明确不再追问，后续重排也不问
    ag2 = A.TripAgent()
    ag2.llm = SimpleNamespace(available=False)
    ag2.handle("广州出发 规划 广州塔 沙面 珠江夜游 1天")
    r = ag2.handle("预算压到 400 以内")
    assert "餐饮还没算进预算" in r, r[-300:]
    d = ag2.handle("不含餐饮")
    assert "不含餐饮" in d and "餐饮还没算进预算" not in d, d
    assert ag2.ctx.itinerary.food_budget == 0
    r2 = ag2.handle("预算压到 380 以内")
    assert "餐饮还没算进预算" not in r2, r2[-300:]
    r3 = ag2.handle("把节奏改成从容")
    assert "餐饮还没算进预算" not in r3, r3[-300:]
    # 短句“不用”紧跟在询问后也算明确拒绝
    ag3 = A.TripAgent()
    ag3.llm = SimpleNamespace(available=False)
    ag3.handle("广州出发 规划 广州塔 沙面 1天")
    ag3.handle("预算压到 400 以内")
    d3 = ag3.handle("不用")
    assert "不含餐饮" in d3 and "餐饮还没算进预算" not in d3, d3


def test_parse_dining_budget_amounts_and_total():
    """餐饮金额口径：默认人均每天；“总共”按 总/人数/天数 折算；无关句返回 None。"""
    import gdt.agent as A

    assert A._parse_dining_budget("餐饮 100", 1, 1) == (100.0, 100.0, 1, False)
    assert A._parse_dining_budget("吃饭 100", 2, 1) == (100.0, 200.0, 1, False)
    assert A._parse_dining_budget("餐饮预算 150", 1, 1) == (150.0, 150.0, 1, False)
    assert A._parse_dining_budget("餐饮人均 80", 1, 1) == (80.0, 80.0, 1, False)
    per_day, total_pp, people, is_total = A._parse_dining_budget("餐饮总共 600 两个人玩2天", 2, 1)
    assert (per_day, total_pp, people, is_total) == (150.0, 300.0, 2, True)
    assert A._parse_dining_budget("预算压到 400 以内", 1, 1) is None
    assert A._parse_dining_budget("把沙面撤掉", 1, 1) is None
    assert A._parse_dining_budget("餐饮推荐一下", 1, 1) is None


def test_agent_landmark_origin_first_leg_budget_and_no_lodging():
    """对话链路：华农出发→首段按真实坐标；一日游无住宿建议；预算保持口径。"""
    import gdt.geo as G
    import gdt.agent as A
    from types import SimpleNamespace

    tmp = Path(tempfile.mkdtemp(prefix="yyt_agent_geo_")) / "amap_cache.json"
    orig = (G.requests.get, G.AMAP_CACHE, G.get)
    try:
        G.AMAP_CACHE = tmp
        G.get = lambda key, default="": ""

        def no_net(*a, **kw):
            raise AssertionError("单测不应联网")

        G.requests.get = no_net
        ag = A.TripAgent()
        ag.llm = SimpleNamespace(available=False)
        r = ag.handle("华南农业大学出发 情侣广州一天")
        it = ag.ctx.itinerary
        assert it and it.origin_point and it.origin_point["city"] == "广州", it
        assert ag.ctx.origin_point == it.origin_point
        assert it.days[0].visits[0].seg.km > 10, it.days[0].visits[0].seg.km
        assert "住宿建议" not in r and "🏠" not in r, r[-300:]
        assert "餐饮预估" not in r and "餐饮¥" not in r

        r2 = ag.handle("预算 400")
        it2 = ag.ctx.itinerary
        assert it2.budget == 400 and it2.food_budget == 0, (it2.budget, it2.food_budget)
        assert "餐饮还没算进预算" in r2, r2[-300:]
        assert "门票+交通，不含餐饮住宿" in r2, r2[:300]
        assert "预算核查" in r2 and "交通约¥" in r2, r2[-400:]
        assert "公交地铁票价" in r2 or "交通为粗估" in r2, r2[-400:]

        r3 = ag.handle("餐饮 100")
        it3 = ag.ctx.itinerary
        assert it3.food_budget == 100, it3.food_budget
        assert "已按餐饮 ¥100/人/天 计入" in r3, r3
        # 预算/餐饮重排不能把华农起点坐标弄丢
        assert it3.origin_point == it.origin_point, it3.origin_point
        assert it3.days[0].visits[0].seg.km > 10, it3.days[0].visits[0].seg.km
    finally:
        G.requests.get, G.AMAP_CACHE, G.get = orig


def test_one_day_no_lodging_advice_multi_day_keeps():
    """一日游不输出住宿建议（文本/行程书 MD/HTML/前端 payload）；多日保留。"""
    from gdt import report
    from gdt.planner import format_itinerary, plan_route
    from webapp import _itinerary_payload

    s1, _ = match_spot("沙面岛")
    s2, _ = match_spot("广州塔")
    s3, _ = match_spot("陈家祠")
    it1 = plan_route([s1, s2], days=1, start_city="广州", enrich_transit=False)
    assert len(it1.days) == 1
    assert not any("住宿建议" in w for w in it1.warnings), it1.warnings
    text1 = format_itinerary(it1)
    assert "住宿建议" not in text1 and "🏠" not in text1, text1
    b1 = report.ReportBundle(itinerary=it1, hotel_blocks=[("广州", "建议住北京路附近")])
    md1 = report.build_markdown(b1)
    html1 = report.build_html(b1)
    assert "住宿建议" not in md1 and "住宿建议" not in html1
    payload = _itinerary_payload(it1)
    assert all(not d.get("stay") for d in payload["days"]), payload["days"][0].get("stay")

    it2 = plan_route([s2, s3], days=2, start_city="广州", enrich_transit=False)
    assert len(it2.days) == 2, len(it2.days)
    assert any("住宿建议" in w for w in it2.warnings), it2.warnings
    assert "住宿建议" in format_itinerary(it2)
    b2 = report.ReportBundle(itinerary=it2, hotel_blocks=[("广州", "建议住天河附近")])
    md2 = report.build_markdown(b2)
    html2 = report.build_html(b2)
    assert "🏨 住宿建议" in md2 and "🏨 住宿建议" in html2


def test_food_street_meta_coverage_and_route_based_meals():
    """觅食街区都有 district/坐标；午餐按上午最后一站、晚餐按傍晚/夜游就近选街区。"""
    from gdt.data_food import (CITY_FOOD, STREET_META, choose_food_street,
                               city_food_line, street_meta)

    for city, info in CITY_FOOD.items():
        for s in info["streets"]:
            m = info.get("street_meta", {}).get(s, {})
            assert m.get("district") or (m.get("lat") is not None and m.get("lng") is not None), \
                (city, s, m)
    gz = CITY_FOOD["广州"]["streets"]
    for require in ("上下九步行街", "北京路惠福东路美食街", "宝华路", "体育东商圈", "琶醍", "市桥"):
        assert require in gz, (require, gz)
    meta = street_meta("广州", "琶醍")
    assert meta["district"] == "海珠" and meta["lat"] and meta["lng"], meta

    # 沙面（荔湾）→广州塔（海珠）→珠江夜游：午餐不再是指北京的北京路，晚餐靠夜游/广州塔一侧
    s1, _ = match_spot("沙面岛")
    s2, _ = match_spot("广州塔")
    s3, _ = match_spot("珠江夜游")
    it = plan_route([s1, s2, s3], days=1, start_city="广州", enrich_transit=False)
    d = it.days[0]
    assert d.lunch and "北京路" not in d.lunch, d.lunch
    assert any(x in d.lunch for x in ("宝华路", "上下九步行街", "永庆坊·恩宁路")), d.lunch
    assert "（觅食去处：" in d.lunch, d.lunch
    assert d.dinner and "琶醍" in d.dinner and "北京路" not in d.dinner, d.dinner
    assert "（觅食去处：" in d.dinner, d.dinner

    # 没有同区街区时按坐标最近；纯城市默认（不传锚点）仍保留原推荐
    no_district = city_food_line("广州", district="黄埔", lat=23.1066, lng=113.3245)
    assert "琶醍" in no_district, no_district
    assert "北京路惠福东路美食街" in city_food_line("广州"), city_food_line("广州")
    assert "上下九步行街" in city_food_line("广州", 4, meal="dinner", skip=3)
    assert choose_food_street("广州", "lunch") == "北京路惠福东路美食街"
    # 另一座城市的纯规划仍能出午晚餐推荐
    cz = plan_route([match_spot("广济桥")[0], match_spot("韩文公祠")[0]], days=1,
                    start_city="潮州", enrich_transit=False)
    assert cz.days[0].lunch and "觅食去处" in cz.days[0].lunch, cz.days[0].lunch
    assert cz.days[0].dinner and "觅食去处" in cz.days[0].dinner, cz.days[0].dinner


def test_relaxed_two_spots_with_preference_and_blank_space():
    """“别太赶”直通：最多 2 个点、含明说的珠江夜游、留白不列可加、无更赶，预算交通照算。"""
    from types import SimpleNamespace
    import gdt.agent as A
    from gdt.planner import fmt_hm

    # 带偏好：必须选中珠江夜游，且只有 2 个点
    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    out = ag.handle("华南农业大学出发 情侣广州一天 别太赶 晚上想去江边看夜景 预算 400")
    it = ag.ctx.itinerary
    assert it and it.pace == "relaxed", it.pace if it else None
    names = _spots(it)
    assert len(names) == 2, names
    assert "珠江夜游" in names, names
    assert "可加：" not in out and "更赶" not in out, out[-500:]
    assert "附近歇脚" in out and "自由活动" in out, out[-500:]
    assert all(not x.picks for d in it.days for x in d.idles), [x.picks for d in it.days for x in d.idles]
    assert it.budget == 400 and "预算核查" in out and "交通约¥" in out, out[-600:]

    # 不带夜景偏好：默认不排纯夜游，2 个点 19:30 前收工
    ag2 = A.TripAgent()
    ag2.llm = SimpleNamespace(available=False)
    out2 = ag2.handle("华南农业大学出发 情侣广州一天 别太赶")
    it2 = ag2.ctx.itinerary
    names2 = _spots(it2)
    assert it2 and it2.pace == "relaxed" and len(names2) == 2, names2
    assert "珠江夜游" not in names2, names2
    assert it2.days[0].end_min <= 19 * 60 + 30, fmt_hm(it2.days[0].end_min)
    assert "可加：" not in out2 and "附近歇脚" in out2, out2[-500:]
    from webapp import _itinerary_payload
    payload = _itinerary_payload(it2)
    assert payload["days"][0]["pace"] == "relaxed", payload["days"][0].get("pace")
    assert all(not x["picks"] for x in payload["days"][0]["idles"])
    static_html = (Path(__file__).resolve().parents[1] / "static" / "index.html").read_text(encoding="utf-8")
    assert "d.pace==='relaxed'" in static_html and "自由活动/午餐休息/附近歇脚" in static_html

    # 标准节奏仍 3 个点；紧凑节奏不受影响
    ag3 = A.TripAgent()
    ag3.llm = SimpleNamespace(available=False)
    out3 = ag3.handle("华南农业大学出发 情侣广州一天 晚上想去江边看夜景")
    it3 = ag3.ctx.itinerary
    names3 = _spots(it3)
    assert it3 and it3.pace == "standard" and len(names3) >= 3, (it3.pace if it3 else None, names3)
    ag4 = A.TripAgent()
    ag4.llm = SimpleNamespace(available=False)
    out4 = ag4.handle("华南农业大学出发 广州一天 紧凑")
    it4 = ag4.ctx.itinerary
    names4 = _spots(it4)
    assert it4 and it4.pace == "compact" and len(names4) >= 3, (it4.pace if it4 else None, names4)


def test_one_day_tips_filter_out_lodging_and_multi_day_keeps():
    """一日游不清掉“住宿”提示：情侣/独自单日 warnings 不含住宿，两日保留住宿建议条。"""
    from types import SimpleNamespace
    import gdt.agent as A
    from gdt import companion

    assert companion._tips_for_days(["住宿选地铁沿线", "夜景时段注意安全"], 1) == ["夜景时段注意安全"]
    assert companion._tips_for_days(["住宿选地铁沿线", "夜景时段注意安全"], 2) == \
        ["住宿选地铁沿线", "夜景时段注意安全"]

    # 情侣单日：带“别太贵”（省预算）也不出现任何含“住宿”的提示
    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    r = ag.handle("华南农业大学出发 情侣广州一天 别太贵")
    it = ag.ctx.itinerary
    assert it and len(it.days) == 1
    assert not any("住宿" in w for w in it.warnings), it.warnings
    assert "住宿选" not in r and "住宿" not in r, r[-400:]
    # 分成独立结果提示后，可用半句保留：傍晚可订景观位、热门观景位提前预约
    assert any("景观位" in w for w in it.warnings), it.warnings

    # 情侣两日：保留住宿条
    ag2 = A.TripAgent()
    ag2.llm = SimpleNamespace(available=False)
    ag2.handle("广州出发 情侣游 规划 广州塔 沙面岛 2天")
    it2 = ag2.ctx.itinerary
    assert len(it2.days) == 2
    assert any("住宿选夜景或海滨一带" in w for w in it2.warnings), it2.warnings

    # 独自单日：不出现住宿条；独自两日保留
    ag3 = A.TripAgent()
    ag3.llm = SimpleNamespace(available=False)
    ag3.handle("广州出发 一个人 规划 沙面岛 1天")
    it3 = ag3.ctx.itinerary
    assert it3.companion == "solo" and len(it3.days) == 1
    assert not any("住宿" in w for w in it3.warnings), it3.warnings
    assert any("回路安全" in w for w in it3.warnings), it3.warnings
    ag4 = A.TripAgent()
    ag4.llm = SimpleNamespace(available=False)
    ag4.handle("广州出发 一个人 规划 沙面岛 陈家祠 2天")
    it4 = ag4.ctx.itinerary
    assert len(it4.days) == 2
    assert any("住宿选地铁沿线或青旅" in w for w in it4.warnings), it4.warnings


def test_first_round_swap_hides_process_but_later_replan_shows_it():
    """首轮内部换点只写结果（已选XX），不写“去掉X换成Y”；之后真实重排仍给前后对比。"""
    from types import SimpleNamespace
    import gdt.agent as A

    ag = A.TripAgent()
    ag.llm = SimpleNamespace(available=False)
    ag.handle("这周六想和女朋友在广州玩一天，别太赶也别太贵，"
              "晚上想去江边看看夜景，帮我排个行程")
    out = ag.handle("华南农业大学出发")
    it = ag.ctx.itinerary
    assert it and it.days
    assert "去掉广州塔" not in out and "换成" not in out, out[:400]
    assert "已按情侣出行调整" in out and "你明确说的" in out, out[:400]
    assert "省预算" in out, out[:400]
    assert "已选" in it.companion_note, it.companion_note
    assert "去掉" not in it.companion_note and "换成" not in it.companion_note, it.companion_note

    # 已有行程后触发真实换点（省预算把广州塔换免费点）：仍输出“去掉X，换成Y”
    ag2 = A.TripAgent()
    ag2.llm = SimpleNamespace(available=False)
    ag2.handle("广州出发 情侣游 规划 广州塔 陈家祠 1天")
    assert "去掉" not in ag2.ctx.itinerary.companion_note
    reply = ag2.handle("预算再省点，压到 400")
    it2 = ag2.ctx.itinerary
    assert it2.budget == 400 and "广州塔" not in _spots(it2), _spots(it2)
    assert "已按预算 ¥400/人 重排：" in reply, reply[:120]
    assert "去掉广州塔" in reply and "换成" in reply and "免费" in reply, reply[:260]

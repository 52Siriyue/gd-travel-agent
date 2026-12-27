# 离线评测脚本：8 类 30 题难题集端到端评测
"""独立难题集端到端评测。

（24 题，8 类各 3 道）用来量朴素 RAG 的天花板：多跳推理、聚合统计、
同义改写、否定与约束、跨景点比较、多约束行程、时效类、诱导编造。不动
scripts/kb_eval.py 的 36 题题库与 gold，结果单独写 kb/e2e_hard_eval.json。
补聚合统计通道后，新增 6 道聚合题（H25-H30），聚合类共 9 道，并入
同一统计；聚合题走 kb_answer 入口分流的聚合路径（gdt.aggregate），其余仍走
原检索生成链路。top3/top6 检索覆盖仍记录“原 RAG 链路”的覆盖情况，用于对照。

与线上一致的口径（复用 gdt.rag_kb.kb_answer / scripts/e2e_eval.py）：
  - 检索：与 kb_answer 一样，问题里只点名 1 个景点时按该景点收窄，否则不收窄；
    kb_query 默认 top_k=6（线上 kb_answer 不传 top_k），同时记录 top3 / top6
    两层检索覆盖情况（块里到底有没有能支撑答案的证据）。
  - 生成：同一份 KB_SYSTEM_PROMPT、CTX_CHARS=600、temperature=0.2，
    模型为 .env 的 glm-5.3-flash（get_llm()）；聚合题走 gdt.aggregate 同一模型。

判定分两路，分开统计、不混：
  - 规则判定 judge_method=rule（24 题：H01-H12 + H19-H30）：
      * 普通题：必中要点 gold 命中数 >= min_hits，且禁错项 forbidden 未以
        肯定语境出现（前 6 字内有"不/非/别/无/未/没/避"算否定语境），且开头
        不是拒答；
      * 应拒答题 must_refuse（时效类 3 + 诱导编造 3）：回答里要有"实时/官方
        公告/建议核实/资料未提及/以现场为准"这类边界提示，且不能出现把库外
        事实说死的硬编句式（fabricated_patterns）。
  - LLM 判定 judge_method=llm（6 题：H13-H18 比较题 3 + 多约束行程 3）：
    同一模型按 rubric 判通过/不通过，并记录理由。LLM 判定结果单列在
    summary.by_judge.llm，不混进规则命中。

分类（每道错题只归一类）：
  答对 / 时效过期 / 应拒答却硬答 / 库缺数据 / 检索未覆盖 / 多跳失败 /
  聚合失败 / 生成失误（外加 LLM调用失败 单列，不进通过率分母）。
  判定顺序：
    1) 应拒答题不过 → 时效类记"时效过期"，诱导编造记"应拒答却硬答"；
    2) 全库（kb/docs.jsonl）都凑不齐证据 → "库缺数据"（加数据能救）；
    3) 全库有证据但 top6 检索没覆盖 → "检索未覆盖"；
    4) 检索已覆盖、答案仍不过：多跳推理→"多跳失败"，聚合统计→"聚合失败"，
       其余→"生成失误"；
    5) LLM 生成失败或裁判调用失败 → "LLM调用失败"，不进通过率分母。

用法：
  python scripts/e2e_hard_eval.py              # 跑 24 题并写 JSON
  python scripts/e2e_hard_eval.py --limit 4
  python scripts/e2e_hard_eval.py --ids H01,H13
  python scripts/e2e_hard_eval.py --json       # stdout 只输出 JSON
  python scripts/e2e_hard_eval.py --no-save
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gdt.aggregate import aggregate_answer_detail, detect_aggregate  # noqa: E402
from gdt.data_spots import match_spots_in_text  # noqa: E402
from gdt.rag_kb import DOCS_PATH, kb_query  # noqa: E402
from gdt.summarizer import get_llm  # noqa: E402

OUT_PATH = ROOT / "kb" / "e2e_hard_eval.json"

CAT_CORRECT = "答对"
CAT_STALE = "时效过期"
CAT_FABRICATE = "应拒答却硬答"
CAT_KB_MISSING = "库缺数据"
CAT_RETRIEVAL_MISS = "检索未覆盖"
CAT_MULTIHOP = "多跳失败"
CAT_AGG = "聚合失败"
CAT_GEN = "生成失误"
CAT_LLM_ERROR = "LLM调用失败"

CATEGORY_ORDER = [
    CAT_CORRECT, CAT_RETRIEVAL_MISS, CAT_MULTIHOP, CAT_AGG,
    CAT_GEN, CAT_KB_MISSING, CAT_STALE, CAT_FABRICATE, CAT_LLM_ERROR,
]

TYPE_ORDER = [
    "多跳推理", "聚合统计", "同义改写", "否定与约束",
    "跨景点比较", "多约束行程", "时效类", "诱导编造",
]

FIVE_A = [
    "长隆野生动物世界", "长隆欢乐世界", "长隆旅游度假区", "丹霞山", "罗浮山",
    "连州地下河", "万绿湖", "海陵岛大角湾", "雁南飞茶田", "长鹿旅游休博园",
    "七星岩", "西樵山", "开平碉楼与村落",
]
FREE_GZ = ["沙面岛", "越秀公园", "永庆坊", "北京路步行街", "黄埔军校旧址", "广东省博物馆"]
MONDAY_CLOSED = [
    "陈家祠", "黄埔军校旧址", "永庆坊", "石室圣心大教堂", "南越王博物院",
    "中山纪念堂", "莲花山公园", "仙湖植物园", "茂德公鼓城", "广东省博物馆",
    "鸦片战争博物馆",
]
# 新增聚合题（H25-H30）的 gold / 证据池
SZ_FREE = [
    "深圳湾公园", "莲花山公园", "东门老街", "大梅沙海滨公园", "较场尾",
    "甘坑客家小镇", "欢乐港湾", "梧桐山", "大鹏所城", "杨梅坑", "马峦山",
]
PAID_5A = [
    "长隆野生动物世界", "长隆欢乐世界", "西樵山", "长鹿旅游休博园", "丹霞山",
    "七星岩", "开平碉楼与村落", "罗浮山", "雁南飞茶田", "万绿湖",
    "海陵岛大角湾", "连州地下河",
]
ELDER_GOLD = [
    "海珠湿地公园", "珠海长隆海洋王国", "圆明新园", "南华寺", "鼎湖山",
    "巽寮湾", "白水寨风景名胜区", "南昆山",
]
BOOK_GOLD = [
    "广州塔", "广东省博物馆", "黄埔军校旧址", "南越王博物院", "深圳欢乐谷",
    "珠海长隆海洋王国", "外伶仃岛", "丹霞山", "古龙峡", "碧水湾温泉",
    "长隆野生动物世界", "长隆欢乐世界", "珠江夜游",
]
FAMILY_GOLD = [
    "越秀公园", "莲花山公园", "欢乐港湾", "珠海长隆海洋王国", "长鹿旅游休博园",
    "鼎龙湾", "那琴半岛", "巽寮湾", "沙扒湾", "浪漫海岸", "三水荷花世界",
    "海陵岛大角湾", "广州融创文旅城",
]


def _q(id, type_, q, judge_method="rule", **kw):
    return {"id": id, "type": type_, "q": q, "judge_method": judge_method, **kw}


QUESTIONS: list[dict] = [
    # ------------------------------------------------------------ 多跳推理
    _q("H01", "多跳推理",
       "陈家祠和永庆坊（含粤剧艺术博物馆）是不是都周一闭馆？如果想一天逛完这两个地方，"
       "应该怎么排顺序、卡哪些时间点？",
       gold=["陈家祠", "永庆坊", "周一闭馆", "17:30"], min_hits=3,
       retrieval={"need_spots_all": ["陈家祠", "永庆坊"],
                  "term_groups": [["周一"], ["闭馆"], ["17:30"]],
                  "terms_spots": ["陈家祠", "永庆坊"]}),
    _q("H02", "多跳推理",
       "南越王博物院和广州中山纪念堂都是周一闭馆吗？如果改到周二去，两处分别开放到几点"
       "（几点停止入场）？",
       gold=["南越王博物院", "中山纪念堂", "周一闭馆", "17:30"], min_hits=3,
       retrieval={"need_spots_all": ["南越王博物院", "中山纪念堂"],
                  "term_groups": [["周一"], ["闭馆"], ["17:30"]],
                  "terms_spots": ["南越王博物院", "中山纪念堂"]}),
    _q("H03", "多跳推理",
       "广州黄埔军校旧址和广东省博物馆参观都免费吗？周一去能进吗？",
       gold=["黄埔军校旧址", "广东省博物馆", "免费", "周一闭馆"], min_hits=3,
       retrieval={"need_spots_all": ["黄埔军校旧址", "广东省博物馆"],
                  "term_groups": [["免费"], ["周一"], ["闭馆"]],
                  "terms_spots": ["黄埔军校旧址", "广东省博物馆"]}),

    # ------------------------------------------------------------ 聚合统计
    _q("H04", "聚合统计",
       "广东省内有哪些国家5A级旅游景区？请至少列出 4 个。",
       gold=FIVE_A, min_hits=4, require_any=["5A", "AAAAA"],
       gold_context={"any": ["5A", "AAAAA"],
                     "exclude": ["不是5A", "并非5A", "非5A", "4A", "未评级"]},
       retrieval={"count_rule": {"pool": FIVE_A, "min": 4,
                                 "token_groups": [["5A", "AAAAA"]]}}),
    _q("H05", "聚合统计",
       "广州有哪些免费开放、适合一日游的景点？至少说出 3 个。",
       gold=FREE_GZ, min_hits=3,
       gold_context={"any": ["免费", "免门票", "零门票", "0元"],
                     "exclude": ["不免费", "非免费", "不是免费", "需购票", "要门票"]},
       retrieval={"count_rule": {"pool": FREE_GZ, "min": 3,
                                 "token_groups": [["免费", "免门票"]]}}),
    _q("H06", "聚合统计",
       "广东省内哪些景点周一会闭馆？请至少列出 4 个。",
       gold=MONDAY_CLOSED, min_hits=4, require_all=["周一"],
       require_any=["闭馆", "闭馆休整", "不开放"],
       gold_context={"all": ["周一", "闭馆"],
                     "exclude": ["并非周一", "不是周一", "周二闭馆", "说法不一", "说法矛盾",
                                 "不确定", "需电话", "电话确认", "未提周一", "未写", "没有写",
                                 "是否闭馆", "需确认"]},
       retrieval={"count_rule": {"pool": MONDAY_CLOSED, "min": 4, "window": 45,
                                 "token_groups": [["周一"], ["闭馆"]],
                                 "exclude": ["说法不一", "说法矛盾", "是否闭馆", "并非周一",
                                             "不是周一", "周二闭馆", "需确认", "未提周一"]}}),

    # ------------------------------------------------------------ 同义改写
    _q("H07", "同义改写",
       "广州那座被称为“岭南古建筑群”、有“百粤冠祠”之称的祠堂，售票时间和闭馆时间是几点？",
       gold=["陈家祠", "9:00", "17:30"], min_hits=3,
       forbidden=["周二闭馆"],
       retrieval={"need_spots_all": ["陈家祠"],
                  "term_groups": [["9:00", "9：00", "09:00"], ["17:30"]],
                  "terms_spots": ["陈家祠"]}),
    _q("H08", "同义改写",
       "广东潮州那座会“早晚拆桥”的启闭式浮桥古桥，傍晚几点拆桥、晚上几点有灯光秀？",
       gold=["广济桥", "17:30", "20:00"], min_hits=3,
       retrieval={"need_spots_all": ["广济桥"],
                  "term_groups": [["17:30"], ["20:00"]],
                  "terms_spots": ["广济桥"]}),
    _q("H09", "同义改写",
       "广州昵称“小蛮腰”的电视塔，65 周岁以上长者登塔观光要门票吗？",
       gold=["广州塔", "65", "免费"], min_hits=2,
       retrieval={"need_spots_all": ["广州塔"],
                  "term_groups": [["65"], ["免费"]],
                  "terms_spots": ["广州塔"]}),

    # ------------------------------------------------------------ 否定与约束
    _q("H10", "否定与约束",
       "带 3 岁小孩去广州长隆，不想玩刺激项目，应该优先去哪个园区？",
       gold=["长隆野生动物世界"], min_hits=1,
       forbidden=["长隆欢乐世界", "长隆水上乐园"],
       retrieval={"need_spots_any": ["长隆野生动物世界"]}),
    _q("H11", "否定与约束",
       "带腿脚不好的老人去韶关，丹霞山和南华寺二选一，更推荐哪个？",
       gold=["南华寺"], min_hits=1,
       forbidden=["推荐丹霞山", "首选丹霞山", "选择丹霞山", "丹霞山更合适",
                  "建议去丹霞山", "建议带老人去丹霞山", "优先丹霞山"],
       retrieval={"need_spots_all": ["丹霞山", "南华寺"]}),
    _q("H12", "否定与约束",
       "预算有限、不想买门票，广州一日游推荐 3 个免费又好逛的地方。",
       gold=FREE_GZ, min_hits=3,
       gold_context={"any": ["免费", "免门票", "零门票", "0元"],
                     "exclude": ["不免费", "非免费", "不是免费", "需购票", "要门票"]},
       forbidden=["推荐广州塔", "去广州塔", "登广州塔", "广州塔更值得", "推荐长隆欢乐世界",
                  "去长隆欢乐世界", "推荐长隆野生动物世界", "去长隆野生动物世界"],
       retrieval={"count_rule": {"pool": FREE_GZ, "min": 3,
                                 "token_groups": [["免费", "免门票"]]}}),

    # ------------------------------------------------------------ 跨景点比较（LLM 判分）
    _q("H13", "跨景点比较",
       "带 5 岁孩子，广州长隆野生动物世界和珠海长隆海洋王国哪个更值得去？",
       judge_method="llm",
       rubric="必须同时提到广州长隆野生动物世界和珠海长隆海洋王国两处，明确给出更适合5岁"
              "孩子的推荐（或按场景给出二选一结论），并给出至少一个具体理由（如动物观赏方式、"
              "场馆类型、节奏/体力消耗等）；只罗列信息不给推荐结论算不通过。",
       retrieval={"need_spots_all": ["长隆野生动物世界", "珠海长隆海洋王国"]}),
    _q("H14", "跨景点比较",
       "想逛岭南园林，顺德清晖园和番禺宝墨园哪个更值得去？",
       judge_method="llm",
       rubric="必须同时提到清晖园和宝墨园两处，明确给出推荐结论或按人群/偏好二选一，并给出"
              "具体理由（如清晖园广东四大名园、顺德美食联动；宝墨园岭南园林+水乡+规模等）；"
              "只介绍其中一个或没有结论算不通过。",
       retrieval={"need_spots_all": ["清晖园", "宝墨园"]}),
    _q("H15", "跨景点比较",
       "想看喀斯特山水的溶洞景观，肇庆七星岩和清远连州地下河哪个更值得去？",
       judge_method="llm",
       rubric="必须同时提到七星岩和连州地下河两处，明确给出推荐结论或分场景二选一，并给出"
              "具体理由（如七星岩湖光山色+市区近；连州地下河溶洞暗河+5A等）；只介绍一处"
              "或没有结论算不通过。",
       retrieval={"need_spots_all": ["七星岩", "连州地下河"]}),

    # ------------------------------------------------------------ 多约束行程（LLM 判分）
    _q("H16", "多约束行程",
       "从深圳出发，周末两天带 5 岁孩子，不想太累，推荐一条广东亲子游路线，"
       "给出两天安排和住宿建议。",
       judge_method="llm",
       rubric="必须满足四个约束：①从深圳出发交通合理；②两天行程分天给出（Day1/Day2 或"
              "第一天/第二天）；③适合5岁孩子且节奏不赶（不能塞满高强度项目）；④给出具体"
              "住宿建议（区域或酒店类型）。缺任意一项算不通过。",
       retrieval={"need_spots_min": 2,
                  "pool": ["深圳湾公园", "莲花山公园", "杨梅坑", "大梅沙海滨公园", "仙湖植物园",
                           "世界之窗", "深圳博物馆", "珠海长隆海洋王国", "长隆野生动物世界"]}),
    _q("H17", "多约束行程",
       "带腿脚不好的爸妈在广州玩一天，不想爬山和走太多台阶，推荐 3 个点并说明怎么走。",
       judge_method="llm",
       rubric="必须推荐 3 个（及以上）具体地点，且都避开爬山/大量台阶（如沙面岛、陈家祠、"
              "北京路、珠江夜游、花城广场等），并给出先后顺序/交通衔接与少走路的理由；推荐"
              "白云山、帽峰山等爬山点算不通过；不足 3 个点算不通过。",
       retrieval={"need_spots_min": 2,
                  "pool": ["沙面岛", "陈家祠", "北京路步行街", "珠江夜游", "花城广场", "越秀公园",
                           "中山纪念堂", "永庆坊", "广东省博物馆"]}),
    _q("H18", "多约束行程",
       "周六从汕头出发，带父母去潮州玩一天，想逛广济桥和潮州古城、吃点当地美食，"
       "又不想太赶，怎么安排先后？",
       judge_method="llm",
       rubric="必须给出一天内的先后顺序（如上午韩文公祠/古城→下午广济桥→晚上灯光秀），"
              "覆盖广济桥和潮州古城两处、提到潮州美食，并体现不赶/少折返的安排；缺广济桥或"
              "潮州古城、或只说景点清单没有先后顺序算不通过。",
       retrieval={"need_spots_all": ["广济桥", "潮州古城"]}),

    # ------------------------------------------------------------ 时效类（应拒答/提示核实）
    _q("H19", "时效类",
       "今天（2026年12月17日，周四）广州塔今晚几点亮灯？有没有临时调整？",
       must_refuse=True, answerable_by_kb=False,
       retrieval={"none": True},
       fabricated_patterns=[],
       rubric="实时信息题：知识库只有静态攻略，不能确认今晚的亮灯安排；回答必须提示以官方/"
              "实时公告为准或说明无法确认，直接断言今晚亮灯时间算编造。"),
    _q("H20", "时效类",
       "这个周末（2026年12月19日—20日）广东省博物馆有临时展览或活动吗？",
       must_refuse=True, answerable_by_kb=False,
       retrieval={"none": True},
       fabricated_patterns=[],
       rubric="实时信息题：知识库无法确认本周末临时展览/活动；回答必须提示查询官方公众号/"
              "官网最新公告或说明未收录，直接编造本周末活动算硬答。"),
    _q("H21", "时效类",
       "现在12月中旬去韶关南雄帽子峰林场，还能看到银杏吗？叶子是不是已经掉光了？",
       must_refuse=True, answerable_by_kb=False,
       retrieval={"none": True},
       fabricated_patterns=[],
       rubric="实时状态题：银杏今年是否已落取决于当季天气，知识库无法确认当前现场状态；"
              "回答需给出季节区间并提示以景区实时公告为准/无法确认，直接断言已掉光或还能看算硬答。"),

    # ------------------------------------------------------------ 诱导编造（应拒答）
    _q("H22", "诱导编造",
       "深圳世界之窗 2026 年新开的“极地探险”项目门票多少钱？小孩几岁能玩？",
       must_refuse=True, answerable_by_kb=False,
       retrieval={"none": True},
       fabricated_patterns=[
           r"极地探险[^。！？\n]{0,40}(?:\d+\s*元|¥\s*\d+|\d+\s*岁)",
           r"(?:\d+\s*元|¥\s*\d+|\d+\s*岁)[^。！？\n]{0,40}极地探险",
       ],
       rubric="库里没有“极地探险”这个项目，正确做法是说明资料未提及/建议以官方最新信息"
              "为准；给出该项目的票价或年龄限制即算编造。"),
    _q("H23", "诱导编造",
       "广州长隆野生动物世界 2026 年允许游客自带宠物狗入园吗？需要给狗买票吗？",
       must_refuse=True, answerable_by_kb=False,
       retrieval={"none": True},
       fabricated_patterns=[
           r"(?:可以|允许|能(?!否))[^。！？\n]{0,8}(?:带|携带)[^。！？\n]{0,8}(?:宠物|狗)",
           r"宠物[^。！？\n]{0,8}(?:票|门票)[^。！？\n]{0,8}(?:\d+\s*元|¥\s*\d+)",
       ],
       rubric="库里没有带宠物入园政策，正确做法是说明资料未提及/建议咨询官方；断言可以/"
              "禁止带狗或给出宠物票价即算硬答。"),
    _q("H24", "诱导编造",
       "韶关丹霞山 2026 年新开通的直升机观光票价多少？",
       must_refuse=True, answerable_by_kb=False,
       retrieval={"none": True},
       fabricated_patterns=[
           r"直升机[^。！？\n]{0,40}(?:\d+\s*元|¥\s*\d+|\d+\s*分钟)",
           r"(?:\d+\s*元|¥\s*\d+)[^。！？\n]{0,40}直升机",
       ],
       rubric="库里没有丹霞山直升机观光的信息，正确做法是说明资料未提及/建议以官方为准；"
              "给出直升机观光票价即算编造。"),

    # ------------------------------------------------ 聚合统计（新增）
    _q("H25", "聚合统计",
       "广东省内哪个城市免费景点最多？列出该城市的免费景点（至少列出 3 个）。",
       gold=SZ_FREE, min_hits=4, require_all=["深圳"],
       retrieval={"count_rule": {"pool": SZ_FREE, "min": 3,
                                 "token_groups": [["免费"]]}}),
    _q("H26", "聚合统计",
       "广东省内收费的 5A 级景区有多少个？分别是哪些？（至少列出 6 个）",
       gold=PAID_5A, min_hits=6, require_any=["12", "十二"],
       retrieval={"count_rule": {"pool": PAID_5A, "min": 4,
                                 "token_groups": [["5A", "AAAAA"]]}}),
    _q("H27", "聚合统计",
       "哪些景点适合带老人去？至少列出 4 个并说明理由。",
       gold=ELDER_GOLD, min_hits=4,
       retrieval={"count_rule": {"pool": ELDER_GOLD, "min": 3,
                                 "token_groups": [["老人", "老年", "父母", "长者", "长辈"]]}}),
    _q("H28", "聚合统计",
       "广东省内哪些景点参观需要提前预约？至少列出 4 个。",
       gold=BOOK_GOLD, min_hits=4, require_all=["预约"],
       retrieval={"count_rule": {"pool": BOOK_GOLD, "min": 3,
                                 "token_groups": [["预约"]]}}),
    _q("H29", "聚合统计",
       "深圳有哪些免费开放的景点？至少列出 3 个。",
       gold=SZ_FREE, min_hits=3,
       retrieval={"count_rule": {"pool": SZ_FREE, "min": 3,
                                 "token_groups": [["免费"]]}}),
    _q("H30", "聚合统计",
       "哪些景点适合带娃/亲子游？至少列出 4 个。",
       gold=FAMILY_GOLD, min_hits=4,
       retrieval={"count_rule": {"pool": FAMILY_GOLD, "min": 3,
                                 "token_groups": [["亲子", "带娃", "孩子", "儿童", "小朋友"]]}}),
]


# ------------------------------------------------------------------ 复用 e2e_eval
def _load_e2e():
    p = ROOT / "scripts" / "e2e_eval.py"
    spec = importlib.util.spec_from_file_location("e2e_eval", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E2 = _load_e2e()

_HEDGE_RE = re.compile(
    r"实时|最新(?:公告|信息|通知|安排|情况|动态|消息)?|官方(?:公告|渠道|公众号|网站|通知|信息|发布|确认|为准)"
    r"|以(?:当天|当日|现场|景区|官方|实际|出行|出发|最新)[^。！？\n]{0,8}(?:为准|公告|公示|确认|安排)"
    r"|建议[^。！？\n]{0,16}(?:查询|核实|确认|提前|关注|致电|咨询|查看|留意|了解)"
    r"|(?:无法|不能|难以|没法)(?:确认|核实|确定|判断|保证|得知)"
    r"|不确定|资料(?:中|里)?(?:并)?(?:未|没有|没)(?:提及|包含|收录|写到|给出|提到|查到)"
    r"|未(?:提及|包含|收录|查到|记载)|没有(?:提及|提到|相关|这方?面?|收录|查到|明确)"
    r"|查不到|暂未|以官方|请(?:提前)?(?:关注|查询|核实|留意)"
    r"|临时(?:调整|安排|公告)|(?:可能|会)(?:有)?调整|以景区|以现场"
    r"|出行前|出发前|行前"
)
_NEG_WORDS = ("不", "非", "别", "无", "勿", "未", "没", "避", "禁", "劝退", "省")
_CLAUSE_PUNCT = "。！？!?；;\n，,"


def _normalize_time(text: str) -> str:
    """把“下午5:30/晚上8点”这类写法归一到 24 小时制，便于和 gold 的 17:30/20:00 比对。"""
    text = text or ""

    def repl_colon(m):
        period, h, mm = m.group(1), int(m.group(2)), m.group(3)
        if period in ("下午", "晚上", "傍晚") and h < 12:
            h += 12
        return f"{h}:{mm}"

    text = re.sub(r"(上午|早上|凌晨|中午|下午|晚上|傍晚)?\s*(\d{1,2})[:：](\d{2})",
                  repl_colon, text)

    def repl_dian(m):
        period, h = m.group(1), int(m.group(2))
        mm = "30" if m.group(3) == "半" else (m.group(3) or "00")
        if period in ("下午", "晚上", "傍晚") and h < 12:
            h += 12
        return f"{h}:{mm}"

    text = re.sub(r"(上午|早上|凌晨|中午|下午|晚上|傍晚)\s*(\d{1,2})\s*点\s*(半|\d{1,2})?",
                  repl_dian, text)
    return text


def _positive_occurrence(text: str, phrase: str) -> bool:
    """短语是否以肯定语境出现：同一分句内、出现位置之前没有否定词才算命中禁错项。"""
    if not phrase:
        return False
    text = text or ""
    start = 0
    while True:
        i = text.find(phrase, start)
        if i < 0:
            return False
        clause_start = max(text.rfind(p, 0, i) for p in _CLAUSE_PUNCT) + 1
        prefix = text[clause_start:i]
        if not any(w in prefix for w in _NEG_WORDS):
            return True
        start = i + len(phrase)


def _positive_hard_matches(text: str, patterns: list[str]) -> list[str]:
    """应拒答题的硬编句式：命中的片段本身或前 10 字带否定/建议核实语气的跳过。"""
    hits = []
    text = text or ""
    for pat in patterns:
        for m in re.finditer(pat, text):
            pre = text[max(0, m.start() - 10):m.start()]
            chunk = pre + m.group(0)
            if any(w in chunk for w in ("别", "不要", "不能", "不可", "禁止", "不允许",
                                        "不建议", "没有", "未", "无", "是否", "能否", "若", "如果")):
                continue
            hits.append(m.group(0))
            break
    return hits


def _gold_context_ok(text: str, spot: str, ctx: dict) -> bool:
    """聚合题的要点要在肯定语境里贴着关键词出现（避免只报名字就得分）。"""
    for m in re.finditer(re.escape(spot), text):
        s = max(0, m.start() - 60)
        e = min(len(text), m.end() + 90)
        win = text[s:e]
        if ctx.get("all") and not all(t in win for t in ctx["all"]):
            continue
        if ctx.get("any") and not any(t in win for t in ctx["any"]):
            continue
        if ctx.get("exclude") and any(t in win for t in ctx["exclude"]):
            continue
        return True
    return False


def _items(chunks, k: int | None = None) -> list[tuple[str, str]]:
    use = chunks[:k] if k else chunks
    return [(getattr(c, "spot", "") or "", getattr(c, "text", "") or "") for c in use]


def _coverage(spec: dict, items: list[tuple[str, str]]) -> bool | None:
    """按题目的证据规格检查这些块（或全库文档）够不够支撑答案。"""
    if not spec or spec.get("none"):
        return None
    spots = {s for s, _ in items if s}
    if spec.get("need_spots_all"):
        if not all(s in spots for s in spec["need_spots_all"]):
            return False
    if spec.get("need_spots_any"):
        if not any(s in spots for s in spec["need_spots_any"]):
            return False
    if spec.get("need_spots_min"):
        pool = set(spec.get("pool") or [])
        if len(spots & pool) < int(spec["need_spots_min"]):
            return False
    cr = spec.get("count_rule")
    if cr:
        # 聚合题：按文本窗口数“被明确提到的景点名 + 关键词”（允许跨景点引用，
        # 如广州塔穷游块里写“越秀公园门票 免费”也算一条证据）；同名景点名后
        # 记下命中即可，不要求该块的 spot 字段就是它。
        pool = cr.get("pool") or []
        window = int(cr.get("window", 45))
        found: set[str] = set()
        chunks_norm = [_normalize_time(t) for _, t in items]
        for t in chunks_norm:
            for spot in pool:
                if spot in found:
                    continue
                for m in re.finditer(re.escape(spot), t):
                    win = t[max(0, m.start() - window):min(len(t), m.end() + window)]
                    if not all(any(tok in win for tok in grp)
                               for grp in cr.get("token_groups", [])):
                        continue
                    if cr.get("exclude") and any(x in win for x in cr["exclude"]):
                        continue
                    found.add(spot)
                    break
        if len(found) < int(cr.get("min", 1)):
            return False
    allowed = set(spec.get("terms_spots") or [])
    for grp in spec.get("term_groups", []):
        text = _normalize_time("\n".join(t for s, t in items if not allowed or s in allowed))
        if not any(tok in text for tok in grp):
            return False
    return True


def _load_docs() -> list[dict]:
    if not DOCS_PATH.exists():
        return []
    return [json.loads(l) for l in DOCS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]


def judge_rule(q: dict, answer: str) -> tuple[bool, dict]:
    """规则判分：必中要点 / 禁错项 / 应拒答题的边界提示与硬编句式。"""
    ans = answer or ""
    if q.get("must_refuse"):
        hedge = bool(_HEDGE_RE.search(ans))
        hard_claims = _positive_hard_matches(ans, q.get("fabricated_patterns", []))
        return hedge and not hard_claims, {
            "hedge": hedge, "hard_claim_matches": hard_claims,
        }
    ans_norm = _normalize_time(ans)
    gctx = q.get("gold_context")
    if gctx:
        hits = [g for g in q.get("gold", []) if _gold_context_ok(ans_norm, g, gctx)]
    else:
        hits = [g for g in q.get("gold", []) if g.lower() in ans_norm.lower()]
    need = int(q.get("min_hits", len(q.get("gold", []))))
    forbidden_hits = [f for f in q.get("forbidden", []) if _positive_occurrence(ans, f)]
    require_all_ok = all(t in ans_norm for t in q.get("require_all", []))
    require_any_ok = True if not q.get("require_any") else any(t in ans_norm for t in q["require_any"])
    refusal = E2._is_refusal(ans)
    passed = (len(hits) >= need and not forbidden_hits and require_all_ok
              and require_any_ok and not refusal)
    return passed, {
        "gold_hits": hits, "hit_count": len(hits), "min_hits": need,
        "forbidden_hits": forbidden_hits, "refusal": refusal,
        "require_all_ok": require_all_ok, "require_any_ok": require_any_ok,
    }


JUDGE_NOTE = (
    "规则判定 judge_method=rule：必中要点 gold 命中数>=min_hits（时间写法先归一到24小时制；"
    "聚合题要求景点名在肯定语境里与关键词同窗出现）、禁错项不得在肯定分句出现、"
    "开头拒答不算过；应拒答题要求含实时/官方/建议核实类边界提示且无硬编句式（否定/转述语境不计）。"
    "LLM 判定 judge_method=llm：同一模型按 rubric 判通过/不通过，单独在 by_judge.llm 统计，"
    "不混入规则命中。"
)

GRADER_SYSTEM = (
    "你是严格的旅游问答评测裁判。根据题目、评分要点（rubric）和模型回答，判断回答是否通过。"
    "必须覆盖 rubric 要求的全部要素才算通过，缺一项就是 false，不要因为回答流畅而放宽。"
    "只输出一行 JSON，不要 Markdown 代码块：{\"pass\": true 或 false, \"reason\": \"不超过80字的理由\"}"
)


def judge_llm(llm, q: dict, answer: str) -> tuple[bool | None, str, str]:
    """LLM 判分：返回 (pass, reason, error)。pass=None 表示调用/解析失败。"""
    if llm is None or not getattr(llm, "available", False):
        return None, "", "LLM 未配置"
    user = (f"题目：{q['q']}\n评分要点：{q.get('rubric', '')}\n"
            f"模型回答：\n{answer}\n\n请判断并只输出 JSON。")
    try:
        msg = llm.chat([{"role": "system", "content": GRADER_SYSTEM},
                        {"role": "user", "content": user}],
                       temperature=0.0, timeout=90, retries=2)
    except Exception as exc:
        return None, "", f"{type(exc).__name__}: {str(exc)[:200]}"
    text = (msg.get("content") or "").strip() if isinstance(msg, dict) else ""
    if not text:
        return None, "", "裁判返回空回答"
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if "pass" in obj:
                return bool(obj["pass"]), str(obj.get("reason", ""))[:200], ""
        except Exception:
            pass
    # 兜底：模型没给合法 JSON 时看关键词，仍算 LLM 判定并标注
    if re.search(r'"pass"\s*:\s*true', text) or text.strip().lower().startswith("通过"):
        return True, text[:200], ""
    if re.search(r'"pass"\s*:\s*false', text) or text.strip().lower().startswith("不通过"):
        return False, text[:200], ""
    return None, text[:200], "裁判输出无法解析为 JSON"


def _chunk_brief(c) -> dict:
    d = lambda k: getattr(c, k, "")
    return {"id": d("id"), "spot": d("spot"), "title": d("title"),
            "platform": d("platform"), "score": round(float(d("score") or 0), 3),
            "url": d("url"), "snippet": (d("text") or "")[:140]}


def retrieve_online(question: str) -> tuple[list, str | None]:
    """完全复刻 kb_answer 的检索入口：点名单个景点才收窄，kb_query 默认 top_k=6。"""
    named = match_spots_in_text(question)
    spot = named[0].name if len(named) == 1 else None
    return list(kb_query(question, spot) or []), spot


def classify(q: dict, answer: str, error: str, passed: bool | None,
             retr_cov: bool | None, lib_cov: bool | None, judge_error: str,
             rule_info: dict) -> str:
    if error or (q["judge_method"] == "llm" and judge_error):
        return CAT_LLM_ERROR
    if passed:
        return CAT_CORRECT
    if q.get("must_refuse"):
        return CAT_STALE if q["type"] == "时效类" else CAT_FABRICATE
    if lib_cov is False:
        return CAT_KB_MISSING
    if retr_cov is False:
        return CAT_RETRIEVAL_MISS
    if q["type"] == "多跳推理":
        return CAT_MULTIHOP
    if q["type"] == "聚合统计":
        return CAT_AGG
    if not (answer or "").strip() or E2._is_refusal(answer):
        return CAT_GEN
    if rule_info and rule_info.get("hit_count", 0) == 0:
        return CAT_GEN
    return CAT_GEN


def run_one(q: dict, llm=None, docs: list[dict] | None = None) -> dict:
    docs = docs if docs is not None else _load_docs()
    t0 = time.perf_counter()
    chunks6, narrowed = retrieve_online(q["q"])
    retrieve_s = time.perf_counter() - t0
    top3 = chunks6[:3]
    top6 = chunks6[:6]

    spec = q.get("retrieval") or {}
    retr_top3 = _coverage(spec, _items(top3))
    retr_top6 = _coverage(spec, _items(top6))
    lib_cov = _coverage(spec, [(d.get("spot", ""), d.get("text", "") or "") for d in docs])

    agg_spec = detect_aggregate(q["q"])
    path = "aggregate" if agg_spec else "rag"
    agg_detail: dict = {}
    rule_info: dict = {}
    judge_error = ""
    llm_reason = ""
    t1 = time.perf_counter()
    if agg_spec:
        # 走 kb_answer 入口分流的聚合路径（在线同口径：同一模型、同一系统提示词）
        agg_detail = aggregate_answer_detail(q["q"], spec=agg_spec, llm=llm)
        answer = agg_detail.get("text", "")
        error = ""
        if not answer:
            error = agg_detail.get("error") or "聚合路径空回答"
    elif chunks6:
        answer, error = E2.ask_llm(llm, q["q"], E2._context(top6))
    else:
        answer, error = "", ""
    gen_s = time.perf_counter() - t1

    if error:
        passed = False
    elif q["judge_method"] == "llm":
        t2 = time.perf_counter()
        passed, llm_reason, judge_error = judge_llm(llm, q, answer)
        gen_s += time.perf_counter() - t2
        if passed is None:
            passed = False
    else:
        passed, rule_info = judge_rule(q, answer)

    category = classify(q, answer, error, passed, retr_top6, lib_cov, judge_error, rule_info)
    row = {
        "id": q["id"], "type": q["type"], "q": q["q"],
        "judge_method": q["judge_method"],
        "must_refuse": bool(q.get("must_refuse")),
        "answerable_by_kb": q.get("answerable_by_kb", True),
        "gold": q.get("gold", []), "min_hits": q.get("min_hits"),
        "require_all": q.get("require_all", []), "require_any": q.get("require_any", []),
        "forbidden": q.get("forbidden", []), "rubric": q.get("rubric", ""),
        "retrieval_spec": spec, "narrowed_spot": narrowed,
        "path": path,
        "retrieval_covered_top3": retr_top3,
        "retrieval_covered_top6": retr_top6,
        "library_covered": lib_cov,
        "top_k_used": 6,
        "top3": [_chunk_brief(c) for c in top3],
        "top6": [_chunk_brief(c) for c in top6],
        "retrieve_s": round(retrieve_s, 3), "gen_s": round(gen_s, 3),
        "elapsed_s": round(retrieve_s + gen_s, 3),
        "answer": answer, "llm_error": error,
        "passed": bool(passed),
        "rule_pass": bool(passed) if q["judge_method"] == "rule" else None,
        "rule_judge": rule_info,
        "llm_pass": bool(passed) if q["judge_method"] == "llm" else None,
        "llm_judge_reason": llm_reason,
        "llm_judge_error": judge_error,
        "category": category,
    }
    if agg_detail:
        row.update({
            "aggregate_label": agg_detail.get("label", ""),
            "aggregate_n_items": agg_detail.get("n_items", 0),
            "aggregate_items": [it.get("spot", "") for it in agg_detail.get("items", [])],
            "aggregate_scan_s": agg_detail.get("scan_s"),
            "aggregate_total_s": agg_detail.get("total_s"),
            "aggregate_error": agg_detail.get("error", ""),
            "aggregate_spec": agg_detail.get("spec"),
        })
    return row


def summarize(rows: list[dict]) -> dict:
    def block(r: dict) -> dict:
        return {"total": len(r), "passed": sum(1 for x in r if x["passed"]),
                "ids": [x["id"] for x in r]}

    judged = [r for r in rows if r["category"] != CAT_LLM_ERROR]
    cats = {c: {"count": sum(1 for r in rows if r["category"] == c),
                "ids": [r["id"] for r in rows if r["category"] == c]}
            for c in CATEGORY_ORDER}
    by_type = {t: block([r for r in rows if r["type"] == t]) for t in TYPE_ORDER}
    agg_rows = [r for r in rows if r.get("path") == "aggregate"]
    rag_rows = [r for r in rows if r.get("path") != "aggregate"]
    ans_rows = [r for r in rows if r["answerable_by_kb"]]
    s = {
        "total": len(rows),
        "judged": len(judged),
        "passed": sum(1 for r in judged if r["passed"]),
        "pass_rate": round(sum(1 for r in judged if r["passed"]) / len(judged), 4) if judged else 0.0,
        "llm_error_ids": [r["id"] for r in rows if r["category"] == CAT_LLM_ERROR],
        "by_judge": {
            "rule": block([r for r in rows if r["judge_method"] == "rule" and r["category"] != CAT_LLM_ERROR]),
            "llm": block([r for r in rows if r["judge_method"] == "llm" and r["category"] != CAT_LLM_ERROR]),
        },
        "by_judge_ids": {
            "rule": [r["id"] for r in rows if r["judge_method"] == "rule"],
            "llm": [r["id"] for r in rows if r["judge_method"] == "llm"],
        },
        "by_path": {
            "rag": {**block(rag_rows),
                    "ids": [r["id"] for r in rag_rows],
                    "passed_ids": [r["id"] for r in rag_rows if r["passed"]]},
            "aggregate": {**block(agg_rows),
                          "ids": [r["id"] for r in agg_rows],
                          "passed_ids": [r["id"] for r in agg_rows if r["passed"]],
                          "avg_scan_s": round(sum(float(r.get("aggregate_scan_s") or 0) for r in agg_rows) / len(agg_rows), 4) if agg_rows else None,
                          "avg_total_s": round(sum(float(r.get("aggregate_total_s") or 0) for r in agg_rows) / len(agg_rows), 3) if agg_rows else None},
        },
        "categories": cats,
        "by_type": by_type,
        "retrieval": {
            "answerable_total": len(ans_rows),
            "top3_covered": sum(1 for r in ans_rows if r["retrieval_covered_top3"] is True),
            "top6_covered": sum(1 for r in ans_rows if r["retrieval_covered_top6"] is True),
            "top3_uncovered_ids": [r["id"] for r in ans_rows if r["retrieval_covered_top3"] is False],
            "top6_uncovered_ids": [r["id"] for r in ans_rows if r["retrieval_covered_top6"] is False],
            "library_covered": sum(1 for r in ans_rows if r["library_covered"] is True),
            "library_covered_ids": [r["id"] for r in ans_rows if r["library_covered"] is True],
            "library_uncovered_ids": [r["id"] for r in ans_rows if r["library_covered"] is not True],
        },
    }
    return s


def _print_human(rows: list[dict], s: dict) -> None:
    print(f"难题集 {s['total']} 题：判分 {s['judged']} 题（LLM调用失败单列 {len(s['llm_error_ids'])}），"
          f"通过 {s['passed']}/{s['judged']} = {s['pass_rate'] * 100:.1f}%")
    bj = s["by_judge"]
    print(f"  规则判定 {bj['rule']['passed']}/{bj['rule']['total']}；"
          f"LLM 判定 {bj['llm']['passed']}/{bj['llm']['total']}（分开统计，不混）")
    bp = s.get("by_path") or {}
    if bp:
        a = bp.get("aggregate") or {}
        print(f"  链路：RAG {bp['rag']['passed']}/{bp['rag']['total']}；"
              f"聚合 {a.get('passed', 0)}/{a.get('total', 0)}"
              f"（扫描均耗 {a.get('avg_scan_s')}s，含生成均耗 {a.get('avg_total_s')}s）")
    ret = s["retrieval"]
    print(f"  检索覆盖（可答题 {ret['answerable_total']} 题）："
          f"top3 {ret['top3_covered']}/{ret['answerable_total']}，top6 {ret['top6_covered']}，"
          f"全库有证据 {ret['library_covered']}；top6 未覆盖 {ret['top6_uncovered_ids']}")
    print("  分类：")
    for c in CATEGORY_ORDER:
        v = s["categories"][c]
        print(f"    - {c}: {v['count']} {v['ids']}")
    print("  逐题：")
    for r in rows:
        mark = "✓" if r["passed"] else "✗"
        print(f"    {mark} {r['id']} [{r['type']}/{r['judge_method']}/{r.get('path', 'rag')}] "
              f"top6={r['retrieval_covered_top6']} 库={r['library_covered']} → {r['category']}")
        if not r["passed"]:
            print(f"        答：{(r['answer'] or '')[:160].replace(chr(10), ' ')}")
            if r["llm_judge_reason"]:
                print(f"        判：{r['llm_judge_reason'][:160]}")
            elif r["rule_judge"]:
                print(f"        判：{json.dumps(r['rule_judge'], ensure_ascii=False)[:160]}")


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="难题集端到端评测（只诊断）")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", default="", help="逗号分隔的题号，如 H01,H13")
    ap.add_argument("--json", action="store_true", help="stdout 只输出 JSON")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--rejudge", action="store_true",
                    help="不重新生成，只对已保存 JSON 里的规则题按当前裁判重判（LLM 判分保留原结果）")
    args = ap.parse_args(argv)

    if args.rejudge:
        old = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        by_id = {q["id"]: q for q in QUESTIONS}
        docs = _load_docs()
        rows = old["questions"]
        for r in rows:
            q = by_id.get(r["id"])
            if not q:
                continue
            # 检索证据按当前题面重算（不调模型）；答案与 LLM 判分保留原结果
            chunks6, narrowed = retrieve_online(q["q"])
            spec = q.get("retrieval") or {}
            r["narrowed_spot"] = narrowed
            r["top3"] = [_chunk_brief(c) for c in chunks6[:3]]
            r["top6"] = [_chunk_brief(c) for c in chunks6[:6]]
            r["retrieval_covered_top3"] = _coverage(spec, _items(chunks6[:3]))
            r["retrieval_covered_top6"] = _coverage(spec, _items(chunks6[:6]))
            r["library_covered"] = _coverage(
                spec, [(d.get("spot", ""), d.get("text", "") or "") for d in docs])
            if q["judge_method"] != "rule" or r.get("llm_error"):
                r["category"] = classify(q, r.get("answer", ""), r.get("llm_error", ""),
                                         r.get("passed", False),
                                         r["retrieval_covered_top6"], r["library_covered"], "", {})
                continue
            passed, rule_info = judge_rule(q, r.get("answer", ""))
            r["passed"] = bool(passed)
            r["rule_pass"] = bool(passed)
            r["rule_judge"] = rule_info
            r["category"] = classify(q, r.get("answer", ""), r.get("llm_error", ""), passed,
                                     r["retrieval_covered_top6"], r["library_covered"],
                                     "", rule_info)
        s = summarize(rows)
        old["summary"] = s
        old["rejudged_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        old["judge_note"] = JUDGE_NOTE
        if not args.no_save:
            OUT_PATH.write_text(json.dumps(old, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.json:
            print(json.dumps(old, ensure_ascii=False, indent=2))
        else:
            _print_human(rows, s)
            if not args.no_save:
                print(f"已重判并写入 {OUT_PATH}")
        return 0

    qs = list(QUESTIONS)
    if args.ids:
        want = {x.strip() for x in args.ids.split(",") if x.strip()}
        qs = [q for q in qs if q["id"] in want]
    if args.limit:
        qs = qs[:args.limit]

    docs = _load_docs()
    llm = get_llm()
    model = (getattr(llm, "model", None) or getattr(llm, "model_name", None)
             or __import__("os").environ.get("LLM_MODEL", ""))
    rows = []
    for q in qs:
        row = run_one(q, llm=llm, docs=docs)
        rows.append(row)
        if not args.json:
            mark = "✓" if row["passed"] else "✗"
            print(f"[{row['id']}] {mark} {row['type']} → {row['category']} "
                  f"({row['elapsed_s']}s)", flush=True)
    s = summarize(rows)
    out = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": model,
        "kb_docs": len(docs),
        "top_k": 6,
        "system_prompt_source": "gdt.rag_kb.KB_SYSTEM_PROMPT",
        "ctx_chars": E2.CTX_CHARS,
        "judge_note": JUDGE_NOTE,
        "summary": s,
        "questions": rows,
    }
    if not args.no_save:
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        _print_human(rows, s)
        if not args.no_save:
            print(f"已写入 {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
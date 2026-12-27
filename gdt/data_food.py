# 21 市美食内置库：必吃菜与觅食街区，供行程配餐推荐
"""城市美食内置库（离线兜底）：必吃菜 + 美食街区，供行程配餐推荐。"""
from __future__ import annotations

# city -> {"must": [(菜名, 一句话推荐)], "streets": [美食街区]}
CITY_FOOD: dict[str, dict] = {
    "广州": {"must": [("广式早茶", "虾饺、烧卖、叉烧包，体验'一盅两件'"), ("肠粉", "布拉肠，银记/源记都是老字号"), ("烧鹅", "皮脆肉嫩，深井烧鹅最出名"), ("白切鸡", "配姜葱蓉，粤菜之本"), ("艇仔粥", "西关传统粥品，料足绵滑"), ("云吞面", "竹升面配大地鱼汤底"), ("煲仔饭", "腊味饭焦香锅巴"), ("双皮奶", "南信甜品店招牌")],
             "streets": ["北京路惠福东路美食街", "上下九步行街", "永庆坊·恩宁路", "体育东商圈", "宝华路", "琶醍", "市桥"]},
    "深圳": {"must": [("椰子鸡", "深圳名片火锅，清甜椰子水锅底"), ("潮汕牛肉火锅", "吊龙/匙柄现切牛肉"), ("窑鸡", "大鹏所城特色，泥窑焗鸡"), ("沙井蚝", "本地生蚝，炭烧/蒸均可"), ("肠粉", "抽屉式肠粉，早餐首选")],
             "streets": ["东门町美食街", "八卦岭美食街", "海岸城", "华强北"]},
    "珠海": {"must": [("横琴蚝", "大只肥美，珠海一绝"), ("斗门重壳蟹", "一蟹两吃，蟹黄丰腴"), ("白蕉海鲈", "珠海地理标志海鲈鱼"), ("膏蟹粥", "海鲜粥底火锅")],
             "streets": ["湾仔海鲜街", "斗门旧街", "拱北口岸商圈"]},
    "汕头": {"must": [("手打牛肉丸", "弹牙爆汁，捶打上千次"), ("夜粥打冷", "潮汕夜宵文化，鱼饭+生腌"), ("蚝烙", "蚝仔煎蛋蘸鱼露"), ("粿汁", "米粉皮配卤味"), ("甜汤", "鸭母捻、姜薯甜汤")],
             "streets": ["小公园老城", "珠江路美食街", "十二中巷"]},
    "佛山": {"must": [("顺德鱼生", "《舌尖》推荐，拌料现捞现吃"), ("双皮奶", "顺德大良正宗发源地"), ("均安蒸猪", "整猪蒸制，皮爽肉滑"), ("伦教糕", "米浆发酵清甜糕点"), ("煎焗鱼嘴", "顺德鱼宴一鱼多吃"), ("煲仔饭", "猪杂/腊味锅巴焦香")],
             "streets": ["顺德华盖路步行街", "岭南天地", "东方广场"]},
    "韶关": {"must": [("冷水猪肚", "韶关名菜，爽脆无膻味"), ("爆炒山坑螺", "山泉水养的大田螺"), ("南雄酸笋鸭", "酸辣开胃"), ("腊味煲仔饭", "秋冬限定")],
             "streets": ["百年东街", "风度路步行街"]},
    "湛江": {"must": [("炭烧生蚝", "湛江生蚝天下闻名，蒜蓉炭烧"), ("湛江白切鸡", "信安/安铺走地鸡"), ("簸箕炊", "米粉蒸制切条淋酱"), ("沙虫汤", "鲜美海味")],
             "streets": ["赤坎老街", "霞山区工农路"]},
    "肇庆": {"must": [("裹蒸粽", "大只冬叶包裹，糯米绿豆五花肉"), ("茶油鸡", "山茶油蒸制"), ("文庆鲤", "七星湖特产鲤鱼")],
             "streets": ["宋城一路", "岩前村"]},
    "江门": {"must": [("古井烧鹅", "南宋宫廷秘方传承，荔枝木烧制"), ("黄鳝饭", "台山名物，鳝血焗饭"), ("陈皮宴", "新会陈皮入菜"), ("豆腐角", "开平赤坎小吃")],
             "streets": ["赤坎古镇美食街", "台山广海渔人码头"]},
    "惠州": {"must": [("东江盐焗鸡", "东江三宝之首"), ("客家酿豆腐", "猪肉酿入豆腐煲制"), ("梅菜扣肉", "惠州梅菜最正宗"), ("巽寮海鲜", "出海捕捞现加工")],
             "streets": ["水东街", "桥西市场"]},
    "梅州": {"must": [("盐焗鸡", "客家盐焗鸡发源地"), ("三及第汤", "枸杞叶猪肝瘦肉汤，配腌面"), ("客家腌面", "梅州早餐之王"), ("擂茶", "客家待客茶食")],
             "streets": ["客天下小吃街", "江北老街"]},
    "汕尾": {"must": [("菜茶", "汕尾节庆必备，蔬菜丁+茶汤"), ("层糕粿", "米浆分层蒸制"), ("薄饼", "甜咸两吃"), ("红海湾海鲜", "渔港直供")],
             "streets": ["二马路美食街"]},
    "河源": {"must": [("猪脚粉", "河源人早餐信仰"), ("万绿湖河鲜", "湖鱼鲜甜无泥味"), ("客家酿三宝", "酿苦瓜/茄子/豆腐")],
             "streets": ["太平古街", "新丰江美食街"]},
    "阳江": {"must": [("猪肠碌", "阳江招牌小吃，粉卷炒料"), ("一夜埕", "咸鱼蒸煮，咸鲜下饭"), ("海陵岛海鲜", "闸坡渔港现买现做"), ("鱼面", "鱼肉打制的面条")],
             "streets": ["闸坡渔港市场", "鸳鸯湖夜市"]},
    "清远": {"must": [("清远鸡", "白切最能吃出鸡味"), ("乌鬃鹅", "烧鹅/豉油鹅皆宜"), ("北江河鲜", "游船水上餐厅"), ("擂茶粥", "清新特色早餐")],
             "streets": ["城市广场美食街", "笔架河鲜街"]},
    "东莞": {"must": [("烧鹅濑粉", "东莞灵魂美食，烧鹅+濑粉汤"), ("道滘裹蒸粽", "咸蛋黄五花肉粽"), ("厚街腊肠", "短粗腊肠煲饭香")],
             "streets": ["光明路夜市", "下坝坊"]},
    "中山": {"must": [("石岐乳鸽", "脆皮乳鸽一鸽胜九鸡"), ("脆肉鲩", "鱼肉爽脆弹牙，火锅最佳"), ("杏仁饼", "咀香园老字号")],
             "streets": ["孙文西路步行街", "逢源商业街"]},
    "潮州": {"must": [("牛肉火锅", "现切黄牛肉，吊龙/胸口油三秒涮"), ("蚝烙", "潮州蚝仔煎，蘸鱼露"), ("鸭母捻", "潮州甜品汤圆"), ("咸水粿", "米粿盏配菜脯"), ("卤鹅", "狮头鹅卤制，鹅肝一流")],
             "streets": ["牌坊街", "西马路小吃街", "开元路"]},
    "揭阳": {"must": [("乒乓粿", "揭阳传统粿品"), ("粿汁", "早餐米粉配卤味"), ("蚝烙", "潮汕风味")],
             "streets": ["进贤门步行街"]},
    "云浮": {"must": [("罗定鱼腐", "炸鱼腐爽滑鲜甜"), ("新兴排米粉", "当地手工米粉"), ("石螺粥", "夜宵排档")],
             "streets": ["新兴县城东街"]},
    "茂名": {"must": [("隔水蒸鸡", "皮爽肉滑的原味鸡"), ("蚝炸", "电白小吃，蚝肉炸制"), ("簸箕炊", "粤西经典小吃")],
             "streets": ["光华南路小吃街"]},
}


BREAKFAST_WORDS = ("早茶", "早餐", "肠粉", "粥", "粿")

# 觅食街区元信息：district（所在区，用于按当天动线同区优先）+ 可选 WGS84 坐标
# （同区有多个街区时取离锚点最近的一个；没有坐标的只用 district 匹配）。
STREET_META: dict[str, dict[str, dict]] = {
    "广州": {
        "北京路惠福东路美食街": {"district": "越秀", "lat": 23.1246, "lng": 113.2648},
        "上下九步行街": {"district": "荔湾", "lat": 23.1168, "lng": 113.2445},
        "永庆坊·恩宁路": {"district": "荔湾", "lat": 23.1162, "lng": 113.2428},
        "体育东商圈": {"district": "天河", "lat": 23.1375, "lng": 113.3285},
        "宝华路": {"district": "荔湾", "lat": 23.1152, "lng": 113.2440},
        "琶醍": {"district": "海珠", "lat": 23.1067, "lng": 113.3340},
        "市桥": {"district": "番禺", "lat": 22.9375, "lng": 113.3630},
    },
    "深圳": {
        "东门町美食街": {"district": "罗湖"}, "八卦岭美食街": {"district": "福田"},
        "海岸城": {"district": "南山"}, "华强北": {"district": "福田"},
    },
    "珠海": {
        "湾仔海鲜街": {"district": "香洲"}, "斗门旧街": {"district": "斗门"},
        "拱北口岸商圈": {"district": "香洲"},
    },
    "汕头": {
        "小公园老城": {"district": "金平"}, "珠江路美食街": {"district": "金平"},
        "十二中巷": {"district": "金平"},
    },
    "佛山": {
        "顺德华盖路步行街": {"district": "顺德"}, "岭南天地": {"district": "禅城"},
        "东方广场": {"district": "禅城"},
    },
    "韶关": {"百年东街": {"district": "浈江"}, "风度路步行街": {"district": "浈江"}},
    "湛江": {"赤坎老街": {"district": "赤坎"}, "霞山区工农路": {"district": "霞山"}},
    "肇庆": {"宋城一路": {"district": "端州"}, "岩前村": {"district": "端州"}},
    "江门": {"赤坎古镇美食街": {"district": "开平"}, "台山广海渔人码头": {"district": "台山"}},
    "惠州": {"水东街": {"district": "惠城"}, "桥西市场": {"district": "惠城"}},
    "梅州": {"客天下小吃街": {"district": "梅江"}, "江北老街": {"district": "梅江"}},
    "汕尾": {"二马路美食街": {"district": "城区"}},
    "河源": {"太平古街": {"district": "源城"}, "新丰江美食街": {"district": "源城"}},
    "阳江": {"闸坡渔港市场": {"district": "江城"}, "鸳鸯湖夜市": {"district": "江城"}},
    "清远": {"城市广场美食街": {"district": "清城"}, "笔架河鲜街": {"district": "清城"}},
    "东莞": {"光明路夜市": {"district": "莞城"}, "下坝坊": {"district": "万江"}},
    "中山": {"孙文西路步行街": {"district": "石岐"}, "逢源商业街": {"district": "石岐"}},
    "潮州": {
        "牌坊街": {"district": "湘桥"}, "西马路小吃街": {"district": "湘桥"},
        "开元路": {"district": "湘桥"},
    },
    "揭阳": {"进贤门步行街": {"district": "榕城"}},
    "云浮": {"新兴县城东街": {"district": "新兴"}},
    "茂名": {"光华南路小吃街": {"district": "茂南"}},
}

for _city, _info in CITY_FOOD.items():
    _meta = STREET_META.get(_city, {})
    _info["street_meta"] = {s: _meta.get(s, {}) for s in _info["streets"]}


def street_meta(city: str, street: str) -> dict:
    """返回某个觅食街区的 district/坐标元信息（没有返回空 dict）。"""
    return dict(CITY_FOOD.get(city, {}).get("street_meta", {}).get(street, {}))


def _food_dist_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    import math
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def choose_food_street(city: str, meal: str = "lunch", district: str = "",
                       lat: float | None = None, lng: float | None = None,
                       anchors: list[dict] | None = None,
                       exclude: str = "") -> str:
    """按当天动线选觅食街区。

    优先级：同区街区 → 同区里离锚点最近（有坐标时）→ 无同区时按坐标最近 →
    都没有就保留原来的默认街区（午餐第 1 个 / 晚餐第 2 个）。
    anchors 可传多个锚点（如傍晚景点 + 夜游），同区候选按“离最近锚点”排序，
    例如广州塔(海珠)+珠江夜游(越秀)会选海珠琶醍，而不是越秀北京路。
    """
    info = CITY_FOOD.get(city)
    if not info:
        return ""
    streets = list(info.get("streets") or [])
    if not streets:
        return ""
    default = streets[1] if (meal == "dinner" and len(streets) > 1) else streets[0]
    candidates = [s for s in streets if not exclude or s != exclude] or streets
    meta = info.get("street_meta", {})
    pts: list[tuple[float, float]] = []
    if anchors:
        for a in anchors:
            if not isinstance(a, dict):
                continue
            try:
                if a.get("lat") is not None and a.get("lng") is not None:
                    pts.append((float(a["lat"]), float(a["lng"])))
            except (TypeError, ValueError):
                pass
    elif lat is not None and lng is not None:
        try:
            pts.append((float(lat), float(lng)))
        except (TypeError, ValueError):
            pass
    districts = {str(a.get("district") or "").strip() for a in (anchors or [])
                 if isinstance(a, dict) and str(a.get("district") or "").strip()}
    if district and district.strip():
        districts.add(district.strip())

    def _mindist(s: str) -> float:
        m = meta.get(s, {})
        if m.get("lat") is None or m.get("lng") is None or not pts:
            return float("inf")
        try:
            return min(_food_dist_km(float(m["lat"]), float(m["lng"]), la, ln)
                       for la, ln in pts)
        except (TypeError, ValueError):
            return float("inf")

    if districts:
        same = [s for s in candidates if meta.get(s, {}).get("district") in districts]
        if same:
            if pts:
                ranked = sorted(same, key=lambda s: (_mindist(s), candidates.index(s)))
                if _mindist(ranked[0]) < float("inf"):
                    return ranked[0]
            return same[0]
    if pts:
        ranked_all = sorted(candidates, key=lambda s: (_mindist(s), candidates.index(s)))
        if _mindist(ranked_all[0]) < float("inf"):
            return ranked_all[0]
    if default in candidates:
        return default
    return candidates[0]


def city_food_line(city: str, n_dishes: int = 3, meal: str = "", skip: int = 0,
                   district: str = "", lat: float | None = None,
                   lng: float | None = None,
                   anchors: list[dict] | None = None,
                   exclude: str = "") -> str:
    """生成一句话配餐推荐。

    meal="dinner" 时会避开早茶点心这类"早上吃才合适"的品类；
    skip 用于跳过午餐已经推荐过的菜，免得午餐和晚餐两行几乎一模一样。
    传 district/坐标（或 anchors）时，觅食街区按当天动线最近的同区/最近街区选；
    都不传则保留原来的默认街区（午餐第 1 个 / 晚餐第 2 个）。
    """
    info = CITY_FOOD.get(city)
    if not info:
        return f"{city}：建议使用联网搜索获取当地美食推荐"
    must = [d for d, _ in info["must"]]
    if meal == "dinner":
        pool = (must[skip:] if skip else must) or must
        hard = [d for d in pool if not any(w in d for w in BREAKFAST_WORDS)]
        dishes = "、".join((hard or pool)[:n_dishes])
        prefix = "晚餐推荐"
    else:
        dishes = "、".join(must[:n_dishes])
        prefix = "推荐"
    street = choose_food_street(city, meal or "lunch", district=district,
                                lat=lat, lng=lng, anchors=anchors, exclude=exclude)
    tail = f"（觅食去处：{street}）" if street else ""
    return f"{city}：{prefix} {dishes}{tail}"

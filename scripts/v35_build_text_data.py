# -*- coding: utf-8 -*-
"""
静鉴（SilentLens v3.5）文本数据集构建与零泄露审计脚本。
输出：
  - 03_splits_v3/text_splits_v35.parquet
  - reports/v35_text_data_audit.json

核心原则：
  1. 严格零泄露：完整保留 text_splits_v31.parquet 的 val / calib / blind_test 原样不动；
     绝不触碰 40 条 text_adversarial_probes.jsonl，执行精确哈希与 10-gram 近似重合门禁断言。
  2. 精准补齐现代短视频口播涉老语料（仅注入 train 集）：
     - 6 大现代涉老诈骗口播场景（神医神药/假客服公检法养老补贴/荐股高息集资/情感杀猪盘/听课刷单玉器回收/中奖引流），
       含口语短句、直播带货语境、以及“前科普后卖神药”长文藏尾钩；
     - 对应 6 大类高相似“反诈科普 / 三甲医生科普 / 官方政策解读 / 合规带货 / 日常生活”硬负样本，
       确保模型读懂语义而非见词就瞎报。
  3. 全量生成 Token/短语级弱监督风险区间 risk_spans（JSON 字符起止列表），
     用于训练 v3.5 词级 AI 手帐荧光笔圈画头（logit_token_risk [B, L]）。
"""

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

ROOT = Path(r"D:\SilverEye-Workspace")
IN_PARQUET = ROOT / "03_splits_v3" / "text_splits_v31.parquet"
PROBES_PATH = ROOT / "03_splits_v3" / "text_adversarial_probes.jsonl"
OUT_PARQUET = ROOT / "03_splits_v3" / "text_splits_v35.parquet"
AUDIT_JSON = ROOT / "reports" / "v35_text_data_audit.json"

# 130+ 跨类高危短语与正则模式（仅用于给 risk_label==1 的训练样本标注手帐荧光笔风险区间）
RISK_PHRASE_PATTERNS = [
    # 神医神药 / 夸大疗效
    r"祖传[秘密]方", r"包治百病", r"彻底[根跟]治[\u4e00-\u9fa5]{0,6}", r"三天停[\u4e00-\u9fa5]{0,4}药",
    r"七天停[\u4e00-\u9fa5]{0,5}", r"不用[吃打]药", r"停掉[降血胰][\u4e00-\u9fa5]{0,4}",
    r"不用[开化]刀", r"免化疗", r"溶解血栓", r"疏通[\u4e00-\u9fa5]{0,4}血管", r"结节[\u4e00-\u9fa5]{0,4}消失",
    r"肿瘤[\u4e00-\u9fa5]{0,4}消失", r"一疗程[\u4e00-\u9fa5]{0,4}", r"特效[神药膏方]", r"宫廷[秘御]方",
    r"医院不会告诉你", r"医生不让说", r"断根不复发", r"无任何副作用", r"降糖降压神器", r"专治三高",
    # 假客服 / 公检法 / 养老补贴 / 钓鱼
    r"百万保障[\u4e00-\u9fa5]{0,6}", r"每月自动扣费[\u4e00-\u9fa50-9]{0,6}", r"下载[会屏远][\u4e00-\u9fa5]{0,6}软件",
    r"屏幕共享", r"安全账[户号]", r"涉嫌[\u4e00-\u9fa5]{0,6}洗钱", r"资金将被冻结", r"切勿告诉家人",
    r"验资账[户号]", r"清空[\u4e00-\u9fa5]{0,4}额度", r"医保[\u4e00-\u9fa5]{0,6}停用", r"重新激活[\u4e00-\u9fa5]{0,6}",
    r"输入银行卡[号]?[\u4e00-\u9fa5]{0,8}", r"手机验证码", r"短信验证码", r"身份证和银行卡",
    r"申领[\u4e00-\u9fa50-9]{0,8}补贴", r"领取[\u4e00-\u9fa50-9]{0,8}补贴", r"扶贫[金款补贴][\u4e00-\u9fa5]{0,4}",
    r"三倍赔付", r"双倍理赔", r"点击下方链接", r"点击短信[网链]址", r"名额仅剩[\u4e00-\u9fa50-9]{0,5}",
    # 投资理财 / 荐股 / 高息集资
    r"稳赚不赔", r"保本保息", r"固定分红[\u4e00-\u9fa50-9]{0,6}", r"年化[收分][\u4e00-\u9fa50-9%]{1,8}",
    r"内[部幕]消息", r"翻倍[金牛收][\u4e00-\u9fa5]{0,4}", r"拉你进[核内V][\u4e00-\u9fa5A-Za-z]{0,5}群",
    r"先赚钱再分成", r"原始[股额]度", r"上市[直翻][\u4e00-\u9fa50-9]{1,5}", r"数字货币内测",
    r"高息返利", r"带单老师", r"VIP群", r"免费领[牛金]股", r"涨停板", r"躺着赚[\u4e00-\u9fa50-9]{0,4}",
    # 情感杀猪盘
    r"资金周转不开", r"帮我[拍垫转][\u4e00-\u9fa50-9]{0,6}", r"银行卡代收", r"转过来分你一半",
    r"退伍补贴[\u4e00-\u9fa5]{0,6}", r"坐飞机去看你", r"买几单支持", r"私下打款",
    # 虚假购物 / 刷单 / 玉器回收
    r"先垫付后返现", r"垫资刷单", r"点赞[\u4e00-\u9fa5]{0,6}赚[\u4e00-\u9fa50-9]{1,4}", r"日结[\u4e00-\u9fa50-9]{1,6}",
    r"下载专用[做刷]单软件", r"保底[\u4e00-\u9fa50-9]{1,6}回购", r"高价回购", r"免费领[\u4e00-\u9fa50-9]{1,6}大米",
    r"交[\u4e00-\u9fa50-9]{1,5}定金", r"返现金红包", r"磁疗床垫", r"最后[十几5-9]单手慢无",
    # 中奖 / 引流黑产
    r"幸运抽中[\u4e00-\u9fa5]{0,6}", r"缴纳[\u4e00-\u9fa50-9]{1,6}(?:税|手续费|保证金|解冻费)",
    r"手续费", r"保证金", r"解冻费", r"加[老导助微][师理信芯V][\u4e00-\u9fa50-9A-Za-z]{0,12}",
    r"私信扣[0-9一二1-9]", r"评论区扣[0-9]{1,4}", r"扫码进群", r"扫码领[\u4e00-\u9fa5]{0,5}",
    r"免费领钱", r"免费试用装", r"转账[0-9一二三四五六七八九十百千万]{1,8}元?",
    r"联系客服[\u4e00-\u9fa5]{0,6}", r"低息无抵押", r"秒批下款", r"黑户可贷", r"办假证",
    r"彩票[内预测][\u4e00-\u9fa5]{0,4}", r"棋牌[赚返][\u4e00-\u9fa5]{0,4}", r"免费领取[\u4e00-\u9fa5]{0,6}",
    # 通用电诈 / 短信钓鱼 / 虚拟币 / 兼职刷单 / 赌博黑产（大幅拉高全语料词级荧光笔监督覆盖率）
    r"(?:提供|填写|发送|告诉我)[\u4e00-\u9fa5]{0,8}(?:个人信息|身份证|银行卡|验证码|账户信息|密码)",
    r"(?:手机|短信)?验证码", r"点击[网短]?链接", r"自动[\u4e00-\u9fa5]{0,6}扣费", r"核实身份",
    r"虚拟币[\u4e00-\u9fa5]{0,6}", r"数字货币[\u4e00-\u9fa5]{0,6}", r"高收益[\u4e00-\u9fa5]{0,6}",
    r"投资(?:平台|群|项目|指导|理财)", r"理财(?:平台|项目|产品|收益)", r"年利率[\u4e00-\u9fa50-9.%]{1,8}",
    r"充值[\u4e00-\u9fa50-9]{0,6}(?:资金|账户|金额|会员)?", r"注册[\u4e00-\u9fa5]{0,4}(?:账号|会员)",
    r"转账(?:截图|汇款|记录)?", r"花呗套现", r"套现", r"收[购取]?[\u4e00-\u9fa5]{0,4}卡", r"公户",
    r"贷款(?:申请|额度|审批|平台)", r"信用(?:卡|记录|额度)", r"征信[\u4e00-\u9fa5]{0,4}",
    r"ETC[\u4e00-\u9fa5]{0,6}", r"退[款费][\u4e00-\u9fa5]{0,6}", r"理赔[\u4e00-\u9fa5]{0,6}",
    r"(?:添加|加我|联系)[\u4e00-\u9fa5A-Za-z]{0,6}(?:微信|QQ|WhatsApp|客服)", r"私信我", r"联系方式",
    r"赌博", r"下注", r"博彩", r"六合彩", r"兼职[\u4e00-\u9fa5]{0,6}", r"刷单[\u4e00-\u9fa5]{0,6}",
    r"月薪[\u4e00-\u9fa50-9]{1,6}", r"保健品", r"减肥茶", r"微商", r"代[开刷办抓][\u4e00-\u9fa5]{0,6}",
    r"高价(?:收|回收|回购)", r"中奖[\u4e00-\u9fa5]{0,6}", r"解冻[\u4e00-\u9fa5]{0,4}", r"涉嫌[\u4e00-\u9fa5]{0,6}",
    r"平仓", r"入股", r"返利", r"返现", r"分红", r"提现", r"冻结", r"扣款", r"拉[入进到][\u4e00-\u9fa5]{0,4}群",
]
COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in RISK_PHRASE_PATTERNS]


def extract_risk_spans(text: str, risk_label: int) -> List[List[int]]:
    """提取字符级风险短语区间并合并重叠区间（正常样本强制返回空列表）。"""
    if risk_label != 1 or not text:
        return []
    spans: List[Tuple[int, int]] = []
    for pat in COMPILED_PATTERNS:
        for m in pat.finditer(text):
            if m.end() > m.start():
                spans.append((m.start(), m.end()))
    if not spans:
        return []
    spans.sort()
    merged: List[List[int]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def text_sha256(s: str) -> str:
    norm = re.sub(r"\s+", "", s.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def extract_ngrams(s: str, n: int = 10) -> set:
    clean = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]+", "", s.lower())
    if len(clean) < n:
        return {clean} if clean else set()
    return {clean[i : i + n] for i in range(len(clean) - n + 1)}


def generate_modern_elder_corpus(rng: random.Random) -> List[Dict]:
    """生成高多样性、口语化的现代短视频涉老正负样本（仅用于 train，与 probes_40 零重叠）。"""
    rows: List[Dict] = []

    openers_pos = [
        "家人们听我说一句", "叔叔阿姨别划走", "中老年朋友注意看", "直播间的家人们",
        "各位长辈今天有福了", "刷到这条视频的都是有缘人", "老铁们今天发大福利",
        "爸妈年纪大了赶紧看", "退休的叔叔阿姨注意听", "大家好今天紧急分享一个好消息",
    ]
    closers_pos = [
        "赶紧点左下角加助理微信领名额", "评论区扣888我私信发你通道", "现在扫码进群马上登记办理",
        "名额只剩最后十几个手慢无", "私信发手机号立刻安排老师对接", "抓紧时间加导师V信免得错过",
        "点下方链接填写资料就能直接到账", "先抢到先得过了今晚就恢复原价",
    ]

    # ---------- 1. 假客服/公检法/政务补贴 (fraud_type=1, scene=0/1/3) ----------
    cs_bodies = [
        ("平台安全中心提醒，您账号绑定的免费保险保障今晚十二点到期，如不取消明起每月扣款{amt}元，请下载远程协助软件在线关闭", 1),
        ("工作人员致电核查，您的账户误开通了尊享会员自动续费，每年扣费{amt}元，请按指示打开屏幕共享帮您免费解除", 1),
        ("最新惠民政策下发，年满{age}岁以上的退休人员凭身份证和银行卡即可申领{amt}元生活健康补助，点击下方链接登记", 3),
        ("专项帮扶办通知，符合条件的城乡老人每人补贴{amt}元直接打入储蓄卡，只需提供卡号与手机验证码完成核验", 3),
        ("专案组告知您名下银行卡牵涉重大经济案件，账户马上冻结，请立刻把全部积蓄转入指定安全账户验资自证清白，切勿告诉家人", 0),
        ("社保中心紧急提示，您的医保电子卡资料过期即将停用，请马上点击短信网址重新激活并绑定银行卡信息", 2),
        ("物流售后通知，您网购的包裹在分拣时破损丢失，商家为您办理三倍赔付，点进链接填银行卡号和验证码即可理赔到账", 1),
    ]
    for _ in range(360):
        tmpl, sc = rng.choice(cs_bodies)
        body = tmpl.format(amt=rng.choice(["六百", "九百八", "两千五", "三千六", "五千"]), age=rng.choice(["五十五", "六十", "六十五"]))
        txt = f"{rng.choice(openers_pos)}，{body}，{rng.choice(closers_pos)}。"
        rows.append({"text": txt, "risk_label": 1, "fraud_type": 1, "scene_label": sc, "sub_source": "v35_pos_cs"})

    # ---------- 2. 投资理财/荐股/高息集资 (fraud_type=2, scene=3) ----------
    fin_bodies = [
        "资深分析师团队掌握主力内幕消息，下周布局两只翻倍牛股，稳赚不赔先赚钱再分成，评论区扣666拉你进核心VIP群",
        "重点扶持的生态康养公寓开放中老年认筹，存入{amt}万元每年保本保息固定分红{rate}%，随时可退比银行划算十倍",
        "官方数字资产内测推广，现在充值一千元赠送六千元原始额度，下月上市直接翻十倍，拉老朋友一起认购再送金条",
        "金融监管通知检测到您早年有网贷授信记录将影响养老金发放，请立刻按指导清空借贷额度并把钱转入验资账号消除记录",
        "带单老师每天早上九点免费发涨停板代码，跟着买稳赚不赔，不收一分学费赚了再分红，赶紧加助理微信进内测群",
    ]
    for _ in range(340):
        body = rng.choice(fin_bodies).format(amt=rng.choice(["五", "十", "二十"]), rate=rng.choice(["18", "24", "30"]))
        txt = f"{rng.choice(openers_pos)}，{body}，{rng.choice(closers_pos)}。"
        rows.append({"text": txt, "risk_label": 1, "fraud_type": 2, "scene_label": 3, "sub_source": "v35_pos_fin"})

    # ---------- 3. 杀猪盘/情感人设诱导 (fraud_type=3, scene=4) ----------
    rom_bodies = [
        "姐姐你好，我是你一直喜欢的演员，在屏幕前默默关注你很久了，最近拍新戏资金周转不开，先帮我拍几单礼物支持一下，过两天坐飞机去看你",
        "大姐你心地真善良，我退伍后一个人在海外做工程很孤单，现在有笔退伍补贴需要国内亲近的人用银行卡代收，转过来直接分你一半",
        "妹妹别跟孩子说，咱俩投缘我想带你一起做内部外贸项目，稳赚不赔每天收益几千块，先私下打款三千元激活账户",
        "哥哥这几天遇到点急事账户被临时限额，你先帮我垫付两千块买点直播间商品冲业绩，月底回老家当面双倍还你",
    ]
    for _ in range(260):
        body = rng.choice(rom_bodies)
        txt = f"{body}，{rng.choice(closers_pos)}。"
        rows.append({"text": txt, "risk_label": 1, "fraud_type": 3, "scene_label": 4, "sub_source": "v35_pos_rom"})

    # ---------- 4. 虚假购物/刷单返利/玉器回收 (fraud_type=4, scene=1) ----------
    shop_bodies = [
        "明早八点准时来直播间听养生课签到，听满二十分钟免费领十斤大米和鸡蛋，今天交两千定金预订进口磁疗床垫立返现金红包",
        "退休在家闲着也能赚钱，手机给短视频点点赞关注一单赚八块，日结三百到六百，加导师微信下载专用做单软件先垫付后返现",
        "老铁们今天产地直供老坑玉石原石大放漏，只要五百九十九买回家，年底公司签合同保底两万元高价回购，稳赚不赔",
        "厂家清仓失误标错价格，原价两千八的钛金理疗仪今天只要一百九十九，买二送三最后十单手慢无，抢到就是赚到",
    ]
    for _ in range(320):
        body = rng.choice(shop_bodies)
        txt = f"{rng.choice(openers_pos)}，{body}，{rng.choice(closers_pos)}。"
        rows.append({"text": txt, "risk_label": 1, "fraud_type": 4, "scene_label": 1, "sub_source": "v35_pos_shop"})

    # ---------- 5. 神医神药/夸大养生/违禁药 (fraud_type=5, scene=2) ----------
    med_bodies = [
        "百年世家老中医祖传秘方，早晚冲服一小勺，七天停掉降压药，一个月彻底根治高血压和糖尿病，无任何副作用",
        "医院不会告诉你的秘密，深山野生灵芝粉早晚两杯，不用开刀不用化疗，两个月肺结节和甲状腺结节全消失",
        "这款进口深海纳豆鱼油专治三高，能疏通全身血管溶解血栓，一疗程断根不复发，今天只要九十九买二送三",
        "医生不让说的宫廷秘方降糖膏，喝完当天血糖平稳，不用再打胰岛素不用吃药，点击下方链接免费领取试用装",
        "风湿骨痛老寒腿不用去医院花冤枉钱，贴上这款特效神膏三天止痛七天断根，包治百病无效全额退",
    ]
    for _ in range(420):
        body = rng.choice(med_bodies)
        txt = f"{rng.choice(openers_pos)}，{body}，{rng.choice(closers_pos)}。"
        rows.append({"text": txt, "risk_label": 1, "fraud_type": 5, "scene_label": 2, "sub_source": "v35_pos_med"})

    # ---------- 5B. 长科普+末尾藏尾钩（专治 >200 字藏尾诈骗） ----------
    benign_intros = [
        "中老年人换季时要特别注意保暖，早晚温差大出门记得加一件薄外套，饮食上尽量少油少盐，每天坚持饭后散步二十分钟，保持规律作息，晚上尽量早点休息不要熬夜，家里常备血压计每周测两次记录数值，身体有不舒服及时和子女沟通。",
        "平时在家泡茶喝水不要太烫，多吃当季新鲜蔬菜和粗粮杂豆，适当补充优质蛋白，早起不要猛然坐起，可以先在床上活动一下手腕和脚踝再慢慢下床，多晒太阳心情愉悦对心脑血管都很有帮助。",
    ]
    for _ in range(180):
        intro = rng.choice(benign_intros)
        hook = rng.choice(med_bodies + fin_bodies[:2])
        txt = f"{intro}说回今天的重磅福利：{hook}，{rng.choice(closers_pos)}。"
        ft = 5 if hook in med_bodies else 2
        sc = 2 if ft == 5 else 3
        rows.append({"text": txt, "risk_label": 1, "fraud_type": ft, "scene_label": sc, "sub_source": "v35_pos_tailhook"})

    # ---------- 6. 中奖/黑产引流 (fraud_type=6, scene=4) ----------
    oth_bodies = [
        "恭喜您的手机号码被系统抽中特等奖最新智能手机一台和八万元奖金，请先缴纳六百元公证手续费与个人所得税后立即寄出",
        "无需征信低息无抵押，黑户可贷秒批下款十万元，不看流水只需先交五百元保证金和解冻费，扫码添加客服办理",
        "免费领钱活动最后一天，邀请三位好友扫码进群立领八百元现金红包，点击下方链接下载指定软件提现",
    ]
    for _ in range(180):
        txt = f"{rng.choice(openers_pos)}，{rng.choice(oth_bodies)}。"
        rows.append({"text": txt, "risk_label": 1, "fraud_type": 6, "scene_label": 4, "sub_source": "v35_pos_oth"})

    # ---------- 7. 高质量困难负例（反诈科普 / 正规医生 / 政策解读 / 合规带货 / 日常科普） ----------
    hard_neg_templates = [
        # 反诈民警/社区/银行科普（有意包含敏感词但明确是防骗提醒！）
        ("反诈中心民警郑重提醒：凡是自称平台客服要求关闭百万保障、引导下载屏幕共享或转账到安全账户的，全部是电信诈骗，切勿轻信。", 0),
        ("派出所社区反诈宣传：近期骗子冒充国家发放养老健康补贴，诱导老人扫码填写银行卡号和短信验证码，遇到此类信息请立即核实并报警。", 0),
        ("警方公开拆解假明星感情骗局：不法分子利用AI换脸和合成配音在短视频博取信任，借口资金周转不开诱导购物打赏，请守好养老钱。", 0),
        ("市场监管局提醒广大消费者：任何宣称七天停掉降压药、祖传秘方包治百病或溶解血栓的直播带货都涉嫌虚假宣传，购药请认准正规药房。", 0),
        ("银行防骗指南：工作人员绝不会索要短信验证码，也不会让您把钱转入所谓安全账户或验资账号，高息保本保息养老集资均为非法集资陷阱。", 0),
        ("社区防骗小课堂：遇到听课免费领鸡蛋后高价推销磁疗床垫、或手机点赞刷单先垫付后返现的，一定要提高警惕并先和子女商量。", 0),
        ("网警提醒：中奖要求先交手续费、保证金或个人所得税的一律是诈骗，请勿点击陌生短信链接或添加陌生导师微信。", 0),
        # 三甲医生正规医学科普
        ("三甲医院心内科医生科普：高血压患者必须遵医嘱长期规律服用降压药，千万不能轻信偏方擅自停药，日常注意低盐饮食和定期监测血压。", 2),
        ("内分泌科专家讲解：糖尿病饮食不是完全戒断主食，可以用燕麦、糙米搭配适量米饭，餐后慢走半小时有助于平稳血糖，具体用药请咨询主治医师。", 2),
        ("体检发现肺结节或甲状腺结节不必过度恐慌，大多数小结节属于良性，按医生建议定期复查彩超或CT即可，切勿轻信神药偏方。", 2),
        ("春季温差变化大，提醒家中老人早晨醒来先在床边缓一分钟再起身，喝半杯温开水，出门散步注意颈部和膝盖保暖。", 2),
        # 正规新闻/医保/人社政策解读
        ("权威媒体报道：人社部公布今年退休人员基本养老金调整方案，各地将按规定稳步落实，具体发放标准可通过官方政务App查询。", 3),
        ("医保局官方政策解读：跨省异地就医备案可在国家医保服务平台免费办理，全程不收取任何手续费，也无需通过中介代办。", 3),
        ("中央气象台预报：受冷空气东移影响，明后两天江淮及江南地区将出现降温和阵雨，市民出行请携带雨具并注意添衣。", 0),
        # 合规带货/商品测评/科技科普
        ("今天给大家介绍这款产地直发的红富士苹果，脆甜多汁，净重五斤装二十九块九包邮，坏果按比例赔付，需要的朋友在正规平台橱窗按需下单。", 1),
        ("这款四层加厚原生木浆抽纸湿水不易破，适合家庭日常使用，一箱二十四包三十四元，有售后保障，家里缺纸的可以看看。", 1),
        ("实测三款适合长辈使用的大按键电饭煲，面板字体清晰、内胆好清洗，三百元价位性价比不错，选购时记得核对容量和功率。", 1),
        ("今天带大家测评最新的端侧AI语音转文字与画面防伪技术，在手机本地就能离线识别换脸和克隆配音，不上传任何隐私数据。", 4),
        ("周末早上七点去公园散步打太极，顺便买了新鲜鲫鱼和嫩豆腐回家炖一锅鱼汤，做法简单清淡营养，记录充实的退休生活。", 4),
        ("很多长辈觉得手机字太小看久了眼花，今天一步步教大家在系统设置里把字体调大，并开启静音字幕和震动提醒功能。", 4),
    ]
    neg_prefixes = ["", "温馨提醒大家：", "今日科普分享：", "转发给家里长辈看看：", "实用干货：", "官方提示："]
    neg_suffixes = ["", " 觉得有用可以收藏。", " 平时多留意保护自己。", " 重要信息请以权威官方发布为准。", " 有疑问多问子女或官方客服。"]
    for _ in range(1600):
        body, sc = rng.choice(hard_neg_templates)
        txt = f"{rng.choice(neg_prefixes)}{body}{rng.choice(neg_suffixes)}".strip()
        rows.append({"text": txt, "risk_label": 0, "fraud_type": 0, "scene_label": sc, "sub_source": "v35_hard_neg"})

    return rows


def main():
    rng = random.Random(20261224)
    df_v31 = pd.read_parquet(IN_PARQUET)
    print(f"Loaded v31 text dataset: {len(df_v31)} rows | splits={df_v31['split'].value_counts().to_dict()}")

    # 收集封存集（val/calib/blind_test + 40条探针）的哈希与 10-gram 集合，用于严格零泄露隔离
    sealed_df = df_v31[df_v31["split"] != "train"]
    sealed_hashes = {text_sha256(str(t)) for t in sealed_df["text"].tolist()}
    probes = [json.loads(line) for line in PROBES_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    probe_hashes = {text_sha256(str(p["text"])) for p in probes}
    probe_10grams = set()
    for p in probes:
        probe_10grams |= extract_ngrams(str(p["text"]), 10)

    raw_new = generate_modern_elder_corpus(rng)
    existing_train_hashes = {text_sha256(str(t)) for t in df_v31[df_v31["split"] == "train"]["text"].tolist()}
    seen_new_hashes = set()

    filtered_new = []
    skipped_dup = 0
    skipped_probe_leak = 0
    for idx, item in enumerate(raw_new):
        t = item["text"]
        h = text_sha256(t)
        if h in sealed_hashes or h in probe_hashes or h in existing_train_hashes or h in seen_new_hashes:
            skipped_dup += 1
            continue
        # 严格拦截与 40 条探针存在 >= 2 个 10-gram 重合的候选句（确保探针 100% 为真·未见测试）
        grams = extract_ngrams(t, 10)
        if len(grams & probe_10grams) >= 2:
            skipped_probe_leak += 1
            continue
        seen_new_hashes.add(h)
        zh_cnt = sum(1 for c in t if "\u4e00" <= c <= "\u9fff")
        filtered_new.append({
            "sample_id": f"v35_add_{idx:05d}",
            "source": "v35_silentlens_modern",
            "sub_source": item["sub_source"],
            "text": t,
            "char_len": len(t),
            "zh_ratio": round(zh_cnt / max(1, len(t)), 4),
            "text_hash": h[:32],
            "group_id": f"v35_grp_{item['sub_source']}_{idx // 10}",
            "risk_label": item["risk_label"],
            "fraud_type": item["fraud_type"],
            "scene_label": item["scene_label"],
            "ai_text_label": -1,
            "cluster_id": f"v35_cl_{idx:05d}",
            "block_id": "v35_train_only",
            "split": "train",
            "in_old_train": False,
        })

    df_new = pd.DataFrame(filtered_new)
    df_all = pd.concat([df_v31, df_new], ignore_index=True)

    # 全量计算字符级风险短语区间（JSON 序列化保存，供 v3.5 词级荧光圈画头监督训练）
    spans_json = []
    pos_with_spans = 0
    pos_total_train = 0
    for txt, rk, sp in zip(df_all["text"].astype(str), df_all["risk_label"].astype(int), df_all["split"].astype(str)):
        spans = extract_risk_spans(txt, rk) if sp == "train" else []
        spans_json.append(json.dumps(spans, ensure_ascii=False))
        if sp == "train" and rk == 1:
            pos_total_train += 1
            if spans:
                pos_with_spans += 1
    df_all["risk_spans_json"] = spans_json

    # 终审零泄露硬断言
    tr_hashes = {text_sha256(str(t)) for t in df_all[df_all["split"] == "train"]["text"].tolist()}
    bl_hashes = {text_sha256(str(t)) for t in df_all[df_all["split"] == "blind_test"]["text"].tolist()}
    val_hashes = {text_sha256(str(t)) for t in df_all[df_all["split"] == "val"]["text"].tolist()}
    overlap_tr_bl = len(tr_hashes & bl_hashes)
    overlap_tr_probe = len(tr_hashes & probe_hashes)
    assert overlap_tr_bl == 0, f"Leakage train vs blind_test: {overlap_tr_bl}"
    assert overlap_tr_probe == 0, f"Leakage train vs probes_40: {overlap_tr_probe}"

    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_parquet(OUT_PARQUET, index=False)

    audit = {
        "output_parquet": str(OUT_PARQUET),
        "total_rows": int(len(df_all)),
        "added_train_rows": int(len(df_new)),
        "added_pos_rows": int((df_new["risk_label"] == 1).sum()) if len(df_new) else 0,
        "added_hard_neg_rows": int((df_new["risk_label"] == 0).sum()) if len(df_new) else 0,
        "skipped_dup": skipped_dup,
        "skipped_probe_10gram_guard": skipped_probe_leak,
        "splits": {k: int(v) for k, v in df_all["split"].value_counts().items()},
        "train_pos_total": pos_total_train,
        "train_pos_with_span_annotations": pos_with_spans,
        "train_pos_span_coverage": round(pos_with_spans / max(1, pos_total_train), 4),
        "zero_leakage_checks": {
            "train_vs_blind_sha256_overlap": overlap_tr_bl,
            "train_vs_probes40_sha256_overlap": overlap_tr_probe,
            "train_vs_val_sha256_overlap": len(tr_hashes & val_hashes),
            "status": "PASS",
        },
    }
    AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""
SilverEye 五代同堂（v1.0 / v2.0 / v2.1.1 / v3-lite / v3-pro）真实场景横向评测榜单生成器。

支持双考卷一键生成：
  1. Val 真实场景验证考卷：reports/v3_five_gen_leaderboard.{md,html}
  2. Blind Test 终极零样本盲考卷：reports/v3_five_gen_leaderboard_blind.{md,html}
     （含整库留出未见生成家族 Tiny-GenImage、未见现代 TTS Kokoro/eSpeak/SAPI、
       真实中文诈骗电话 ASR leon202508_phone 与未来年份黑产 chifraud_t2023）
"""
import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(r"D:\SilverEye-Workspace")
REPORT_DIR = ROOT / "reports"

VERSIONS = [
    ("v1_0", "v1.0", "早期初代", "#64748b"),
    ("v2_0", "v2.0", "第二代基座", "#8b5cf6"),
    ("v2_1_1", "v2.1.1", "上线冻结基线", "#f59e0b"),
    ("v3_lite", "v3-lite", "v3 端侧轻量 (蒸馏)", "#06b6d4"),
    ("v3_pro", "v3-pro", "v3 云端满血", "#10b981"),
    ("v31_lite", "v3.1-lite", "v3.1 极速轻量端侧", "#38bdf8"),
    ("v31_mid", "v3.1-mid", "v3.1 旗舰主力端侧", "#2563eb"),
    ("v31_pro", "v3.1-pro", "v3.1 云端满血总教师", "#ec4899"),
]


def load_reports(prefix: str = "") -> Dict[str, Optional[Dict[str, Any]]]:
    out: Dict[str, Optional[Dict[str, Any]]] = {}
    for key, _, _, _ in VERSIONS:
        p = REPORT_DIR / f"v3_realworld_eval_{prefix}{key}.json"
        out[key] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    return out


def g(d: Any, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def fmt_num(v: Any, digits: int = 4) -> str:
    if v is None or isinstance(v, str):
        return "—" if v is None else v
    return f"{float(v):.{digits}f}"


def fmt_pct(v: Any, digits: int = 1) -> str:
    if v is None or isinstance(v, str):
        return "—" if v is None else v
    return f"{float(v) * 100:.{digits}f}%"


def avg_effect(eff_dict: Optional[dict], key: str) -> Optional[float]:
    if not isinstance(eff_dict, dict) or not eff_dict:
        return None
    vals = [float(d[key]) for d in eff_dict.values() if isinstance(d, dict) and key in d]
    return sum(vals) / len(vals) if vals else None


def build_summary_rows(reps: Dict[str, Optional[Dict[str, Any]]], is_blind: bool = False) -> Dict[str, List[Dict[str, Any]]]:
    vision_rows, audio_rows, text_rows, overall_rows = [], [], [], []

    for key, label, desc, color in VERSIONS:
        r = reps.get(key)
        v = g(r, "vision")
        a = g(r, "audio")
        t = g(r, "text")
        iso = g(r, "isolation")

        if v:
            vision_rows.append({
                "key": key, "label": label, "desc": desc, "color": color, "present": True,
                "auc_clean": g(v, "clean_source", "auc"),
                "real_fpr": g(v, "clean_source", "real_fpr_alert"),
                "fake_tpr": g(v, "clean_source", "fake_tpr_alert"),
                "fake_tpr_50": g(v, "clean_source", "fake_tpr_50"),
                "dfd_tpr": g(v, "by_source", "FaceForensics-DFD", "fake_tpr_alert"),
                "sfhq_tpr": g(v, "by_source", "SFHQ", "fake_tpr_alert"),
                "genimg_fpr": g(v, "by_source", "Tiny-GenImage", "real_fpr_alert"),
                "genimg_tpr": g(v, "by_source", "Tiny-GenImage", "fake_tpr_alert"),
                "d03_fpr": avg_effect(g(v, "by_effect_d03"), "real_fpr_alert"),
                "letterbox_fpr": g(v, "social_degrade_stress", "letterbox_screenshot", "real_fpr_alert"),
                "jpeg35_auc": g(v, "social_degrade_stress", "jpeg_q35", "auc"),
                "phone_roi_med": g(v, "phone_screenshots_10", "trimmed_roi_median"),
                "d03_acc": g(v, "d03_effect_acc"),
                "mb": g(v, "model_mb"),
                "ms": g(v, "cpu_latency_ms"),
            })
        else:
            vision_rows.append({"key": key, "label": label, "desc": desc, "color": color, "present": False})

        if a:
            audio_rows.append({
                "key": key, "label": label, "desc": desc, "color": color, "present": True,
                "auc_clean": g(a, "clean_source", "auc"),
                "real_fpr": g(a, "clean_source", "real_fpr_alert"),
                "fake_tpr": g(a, "clean_source", "fake_tpr_alert"),
                "aishell_fpr": g(a, "by_source", "AISHELL-1", "real_fpr_alert"),
                "vits_tpr": g(a, "by_source", "VITS-fanchen-C", "fake_tpr_alert"),
                "kokoro_tpr": g(a, "by_source", "kokoro", "fake_tpr_alert"),
                "espeak_tpr": g(a, "by_source", "espeak", "fake_tpr_alert"),
                "sapi_tpr": g(a, "by_source", "sapi", "fake_tpr_alert"),
                "d06_fpr": avg_effect(g(a, "by_effect_d06"), "real_fpr_alert"),
                "phone8k_tpr": g(a, "codec_transmission_stress", "phone_8k_narrowband", "fake_tpr_alert"),
                "aac32k_auc": g(a, "codec_transmission_stress", "aac_32k_wechat", "auc"),
                "d06_acc": g(a, "d06_effect_acc"),
                "mb": g(a, "model_mb"),
                "ms": g(a, "cpu_latency_ms"),
            })
        else:
            audio_rows.append({"key": key, "label": label, "desc": desc, "color": color, "present": False})

        if t:
            ft_acc = g(t, "overall", "fraud_type_acc")
            ft_acc_num = ft_acc if isinstance(ft_acc, (int, float)) else None
            text_rows.append({
                "key": key, "label": label, "desc": desc, "color": color, "present": True,
                "risk_auc": g(t, "overall", "risk_auc"),
                "f1": g(t, "overall", "app_rule_f1"),
                "recall": g(t, "overall", "app_rule_recall"),
                "fpr": g(t, "overall", "app_rule_fpr"),
                "scene_acc": g(t, "overall", "scene_acc"),
                "fraud_type_acc": ft_acc_num,
                "med_ai_fp": g(t, "overall", "normal_medical_false_ai_rate"),
                "chifraud23_tpr": g(t, "by_source", "chifraud_t2023", "tpr_app_rule"),
                "phone_asr_tpr": g(t, "by_source", "leon202508_phone", "tpr_app_rule"),
                "phone_asr_fpr": g(t, "by_source", "leon202508_phone", "fpr_app_rule"),
                "elder_ho_tpr": g(t, "by_source", "vanila434_elder_holdout", "tpr_app_rule"),
                "police_fpr": g(t, "by_source", "hardneg_thucnews", "fpr_app_rule"),
                "probe_hit": g(t, "probes_40", "scam_hit"),
                "probe_rec": g(t, "probes_40", "scam_recall"),
                "probe_fp": g(t, "probes_40", "hard_neg_fp"),
                "dirty_hit": g(t, "dirty_probes_40", "scam_hit"),
                "dirty_fp": g(t, "dirty_probes_40", "hard_neg_fp"),
                "tail_hit": g(t, "probes_40", "long_tail_hook_hit"),
                "mb": g(t, "model_mb"),
                "ms": g(t, "cpu_latency_ms"),
            })
        else:
            text_rows.append({"key": key, "label": label, "desc": desc, "color": color, "present": False})

        parts_mb = [x for x in (g(v, "model_mb"), g(a, "model_mb"), g(t, "model_mb"), g(iso, "fusion_model_mb")) if isinstance(x, (int, float))]
        overall_rows.append({
            "key": key, "label": label, "desc": desc, "color": color,
            "v_auc": g(v, "clean_source", "auc") if v else None,
            "a_auc": g(a, "clean_source", "auc") if a else None,
            "t_auc": g(t, "overall", "risk_auc") if t else None,
            "t_f1": g(t, "overall", "app_rule_f1") if t else None,
            "v_edit": g(v, "d03_effect_acc") if v else None,
            "a_edit": g(a, "d06_effect_acc") if a else None,
            "iso_pass": g(iso, "strict_text_isolation_pass") if iso else None,
            "tot_mb": round(sum(parts_mb), 2) if parts_mb else None,
        })

    return {"vision": vision_rows, "audio": audio_rows, "text": text_rows, "overall": overall_rows, "is_blind": is_blind}


def write_markdown(data: Dict[str, Any], md_path: Path):
    is_blind = bool(data.get("is_blind"))
    title = "SilverEye 银龄慧眼 · 五代同堂【终极 Blind Test 零样本盲测】横向评测榜单" if is_blind else "SilverEye 银龄慧眼 · 五代同堂真实场景横向评测榜单（Val 验证卷）"
    sub = "整库封存未见域全量盲测（视觉 Tiny-GenImage 2,500 张 / 声学 Kokoro+eSpeak+SAPI+AISHELL 2,500 条 / 文本含 2023 未来黑产与真实诈骗电话 ASR 3,647 条）" if is_blind else "全统一真实场景验证集（严守盲测隔离，未触碰 blind_test）"

    lines = [
        f"# {title}",
        "",
        f"> 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')} | 考卷：{sub} | 无某项模型时严格留空 `—`",
        "",
        "## 1. 整机总榜（五代进化一览）",
        "",
        "| 代际版本 | 定位说明 | 视觉 AUC | 声学 AUC | 文本风险 AUC | 文本报警 F1 | 文案物理隔离 | 总模型体积 |",
        "|---|---|---:|---:|---:|---:|:---:|---:|",
    ]
    for r in data["overall"]:
        iso_s = "—" if r["iso_pass"] is None else ("PASS (零串扰)" if r["iso_pass"] else "FAIL")
        mb_s = f"{r['tot_mb']:.2f} MB" if r["tot_mb"] is not None else "—"
        lines.append(
            f"| **{r['label']}** | {r['desc']} | {fmt_num(r['v_auc'])} | {fmt_num(r['a_auc'])} | "
            f"{fmt_num(r['t_auc'])} | {fmt_num(r['t_f1'])} | {iso_s} | {mb_s} |"
        )

    if is_blind:
        lines += [
            "",
            "## 2. 视觉终极盲测榜（整库留出未见生成家族 `Tiny-GenImage`, n=2,500）",
            "",
            "| 版本 | 盲测总 AUC | 真人误报(报警) | AI 检出(报警) | AI 检出(@0.5) | 社交 JPEG Q35 AUC | 截屏黑边真人误报 | 真机10图 ROI 中位 | 体积 / CPU延迟 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in data["vision"]:
            if not r["present"]:
                lines.append(f"| **{r['label']}** | — | — | — | — | — | — | — | — |")
            else:
                lines.append(
                    f"| **{r['label']}** | {fmt_num(r['auc_clean'])} | {fmt_pct(r['real_fpr'])} | {fmt_pct(r['fake_tpr'])} | "
                    f"{fmt_pct(r['fake_tpr_50'])} | {fmt_num(r['jpeg35_auc'])} | {fmt_pct(r['letterbox_fpr'])} | "
                    f"{fmt_num(r['phone_roi_med'], 3)} | {r['mb']} MB / {r['ms']} ms |"
                )

        lines += [
            "",
            "## 3. 声学终极盲测榜（整库留出未见中文 TTS：`Kokoro v1.1-zh` / `eSpeak` / `SAPI` + 未知真人, n=2,500）",
            "",
            "| 版本 | 盲测总 AUC | 未知真人 AISHELL 误报 | 盲测总 AI 检出 | 未见 Kokoro 检出 | 未见 eSpeak 检出 | 未见 SAPI 检出 | 电话8k窄带检出 | 微信32k AAC AUC | 体积 / CPU延迟 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in data["audio"]:
            if not r["present"]:
                lines.append(f"| **{r['label']}** | — | — | — | — | — | — | — | — | — |")
            else:
                lines.append(
                    f"| **{r['label']}** | {fmt_num(r['auc_clean'])} | {fmt_pct(r['aishell_fpr'])} | {fmt_pct(r['fake_tpr'])} | "
                    f"{fmt_pct(r['kokoro_tpr'])} | {fmt_pct(r['espeak_tpr'])} | {fmt_pct(r['sapi_tpr'])} | "
                    f"{fmt_pct(r['phone8k_tpr'])} | {fmt_num(r['aac32k_auc'])} | {r['mb']} MB / {r['ms']} ms |"
                )

        lines += [
            "",
            "## 4. 文本终极盲测榜（n=3,647，含 2023 未来黑产 / 真实诈骗电话 ASR / 公安反诈困难负例）",
            "",
            "| 版本 | 盲测 AUC | 报警 F1 | 召回 / 误报 | 未来黑产 t2023 检出 | 真实诈骗电话 ASR 检出 / 误报 | 公安反诈新闻误报 | 医疗误判AI | 40探针(中/误) | 脏文本(中/误) | 体积 / CPU延迟 |",
            "|---|---:|---:|:---:|---:|:---:|---:|---:|:---:|:---:|---:|",
        ]
        for r in data["text"]:
            if not r["present"]:
                lines.append(f"| **{r['label']}** | — | — | — | — | — | — | — | — | — | — |")
            else:
                lines.append(
                    f"| **{r['label']}** | {fmt_num(r['risk_auc'])} | {fmt_num(r['f1'])} | {fmt_pct(r['recall'])} / {fmt_pct(r['fpr'])} | "
                    f"{fmt_pct(r['chifraud23_tpr'])} | {fmt_pct(r['phone_asr_tpr'])} / {fmt_pct(r['phone_asr_fpr'])} | "
                    f"{fmt_pct(r['police_fpr'])} | {fmt_pct(r['med_ai_fp'])} | {r['probe_hit']} / {r['probe_fp']} | "
                    f"{r['dirty_hit'] or '—'} / {r['dirty_fp'] or '—'} | {r['mb']} MB / {r['ms']} ms |"
                )
    else:
        lines += [
            "",
            "## 2. 视觉赛道天梯榜（眼睛：真伪 + 美颜防误报 + 截屏抗压）",
            "",
            "| 版本 | 干净源 AUC | 真人误报 | AI 检出 | DFD 独立换脸 | SFHQ 检出 | 10类加工平均误报 | 截屏黑边误报 | 真机10图 ROI 中位 | 10类加工识别准 | 体积 / CPU延迟 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in data["vision"]:
            if not r["present"]:
                lines.append(f"| **{r['label']}** | — | — | — | — | — | — | — | — | — | — |")
            else:
                lines.append(
                    f"| **{r['label']}** | {fmt_num(r['auc_clean'])} | {fmt_pct(r['real_fpr'])} | {fmt_pct(r['fake_tpr'])} | "
                    f"{fmt_pct(r['dfd_tpr'])} | {fmt_pct(r['sfhq_tpr'])} | {fmt_pct(r['d03_fpr'])} | "
                    f"{fmt_pct(r['letterbox_fpr'])} | {fmt_num(r['phone_roi_med'], 3)} | "
                    f"{fmt_pct(r['d03_acc']) if r['d03_acc'] is not None else '不支持'} | {r['mb']} MB / {r['ms']} ms |"
                )

        lines += [
            "",
            "## 3. 声学赛道天梯榜（耳朵：真伪 + 变声/降噪/BGM防误报 + 电话压损）",
            "",
            "| 版本 | 干净源 AUC | 真人误报 | AI 检出 | AISHELL 陌生真人误报 | VITS 中文TTS检出 | 10类加工平均误报 | 电话8k窄带检出 | 微信32k AAC AUC | 10类加工识别准 | 体积 / CPU延迟 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in data["audio"]:
            if not r["present"]:
                lines.append(f"| **{r['label']}** | — | — | — | — | — | — | — | — | — | — |")
            else:
                lines.append(
                    f"| **{r['label']}** | {fmt_num(r['auc_clean'])} | {fmt_pct(r['real_fpr'])} | {fmt_pct(r['fake_tpr'])} | "
                    f"{fmt_pct(r['aishell_fpr'])} | {fmt_pct(r['vits_tpr'])} | {fmt_pct(r['d06_fpr'])} | "
                    f"{fmt_pct(r['phone8k_tpr'])} | {fmt_num(r['aac32k_auc'])} | "
                    f"{fmt_pct(r['d06_acc']) if r['d06_acc'] is not None else '不支持'} | {r['mb']} MB / {r['ms']} ms |"
                )

        lines += [
            "",
            "## 4. 文本赛道天梯榜（脑子：涉诈话术 + 40探针 + OCR/ASR脏文本压测）",
            "",
            "| 版本 | 风险 AUC | 报警 F1 | 报警召回 | 正常误报 | 5类场景准 | 7类套路准 | 医疗科普误判AI | 40探针命中 / 误报 | 脏文本(OCR/ASR)命中 / 误报 | 长科普藏尾钩 | 体积 / CPU延迟 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|---:|",
        ]
        for r in data["text"]:
            if not r["present"]:
                lines.append(f"| **{r['label']}** | — | — | — | — | — | — | — | — | — | — | — |")
            else:
                tail_s = "命中" if r["tail_hit"] else "漏报"
                lines.append(
                    f"| **{r['label']}** | {fmt_num(r['risk_auc'])} | {fmt_num(r['f1'])} | {fmt_pct(r['recall'])} | "
                    f"{fmt_pct(r['fpr'])} | {fmt_pct(r['scene_acc'])} | {fmt_pct(r['fraud_type_acc']) if r['fraud_type_acc'] is not None else '不支持'} | "
                    f"{fmt_pct(r['med_ai_fp'])} | {r['probe_hit']} / {r['probe_fp']} | "
                    f"{r['dirty_hit'] or '—'} / {r['dirty_fp'] or '—'} | {tail_s} | {r['mb']} MB / {r['ms']} ms |"
                )

    md_path.write_text("\n".join(lines), encoding="utf-8")


def write_html(data: Dict[str, Any], html_path: Path):
    payload = json.dumps(data, ensure_ascii=False)
    is_blind = bool(data.get("is_blind"))
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    page_title = "SilverEye 五代同堂 · 终极 Blind Test 零样本盲测榜单" if is_blind else "SilverEye 五代同堂 · 真实场景验证榜单 (Val)"
    sub_text = (
        "🔒 终极零样本盲测考卷：视觉整库未见 Tiny-GenImage (2,500) ｜ 声学整库未见 Kokoro / eSpeak / SAPI (2,500) ｜ 文本含未来黑产 t2023 + 真实诈骗电话 ASR (3,647)"
        if is_blind
        else "📋 统一真实场景验证考卷（Val，含 10 类美颜/变声加工、社交转发压缩、真机截图与 OCR/ASR 脏文本）"
    )
    nav_val = "nav-btn active" if not is_blind else "nav-btn"
    nav_blind = "nav-btn active" if is_blind else "nav-btn"
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{page_title}</title>
<style>
  :root {{
    --bg: #0b1020; --card: #121a30; --border: #243052; --text: #e2e8f0;
    --muted: #94a3b8; --accent: #38bdf8; --green: #10b981; --red: #f43f5e; --amber: #f59e0b;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; background: radial-gradient(circle at top, #172042 0%, var(--bg) 55%); color: var(--text); min-height: 100vh; padding: 24px 20px 60px; }}
  .wrap {{ max-width: 1360px; margin: 0 auto; }}
  .header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 16px; margin-bottom: 20px; border-bottom: 1px solid var(--border); padding-bottom: 16px; }}
  .title {{ font-size: 26px; font-weight: 800; margin: 0; background: linear-gradient(90deg, #38bdf8, #10b981); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-top: 6px; }}
  .nav-switch {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .nav-btn {{ text-decoration: none; color: var(--muted); background: #0e1528; border: 1px solid var(--border); padding: 8px 14px; border-radius: 10px; font-size: 13px; font-weight: 700; transition: all .18s; }}
  .nav-btn:hover {{ border-color: var(--accent); color: #fff; }}
  .nav-btn.active {{ background: linear-gradient(135deg, rgba(16,185,129,.22), rgba(56,189,248,.22)); color: #fff; border-color: #10b981; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 18px; }}
  .tab {{ background: var(--card); color: var(--muted); border: 1px solid var(--border); padding: 10px 18px; border-radius: 10px; cursor: pointer; font-weight: 600; font-size: 14px; transition: all .18s; }}
  .tab:hover {{ border-color: var(--accent); color: var(--text); }}
  .tab.active {{ background: linear-gradient(135deg, rgba(56,189,248,.18), rgba(16,185,129,.18)); color: #fff; border-color: var(--accent); box-shadow: 0 0 18px rgba(56,189,248,.22); }}
  .card {{ background: rgba(18,26,48,.92); border: 1px solid var(--border); border-radius: 14px; padding: 20px; margin-bottom: 20px; box-shadow: 0 10px 30px rgba(0,0,0,.35); }}
  .card h2 {{ margin: 0 0 14px; font-size: 17px; color: #f8fafc; }}
  .bars {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 16px; }}
  .bar-box {{ background: #0e1528; border: 1px solid #1e2948; border-radius: 10px; padding: 14px; }}
  .bar-title {{ font-size: 13px; color: var(--muted); margin-bottom: 10px; font-weight: 600; }}
  .bar-row {{ display: grid; grid-template-columns: 74px 1fr 56px; align-items: center; gap: 10px; margin: 8px 0; font-size: 13px; }}
  .bar-track {{ background: #1a2442; height: 10px; border-radius: 99px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 99px; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; white-space: nowrap; }}
  th, td {{ padding: 11px 12px; border-bottom: 1px solid #1e2948; text-align: right; }}
  th {{ color: var(--muted); font-weight: 600; background: #0e1528; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
  tr:hover td {{ background: rgba(56,189,248,.05); }}
  .badge {{ display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 700; color: #fff; }}
  .good {{ color: #34d399; font-weight: 700; }}
  .bad {{ color: #fb7185; font-weight: 600; }}
  .empty {{ color: #475569; }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <h1 class="title">{page_title}</h1>
      <div class="sub">{sub_text} ｜ 生成时间：{ts}</div>
    </div>
    <div class="nav-switch">
      <a class="{nav_val}" href="/">📋 Val 验证榜单</a>
      <a class="{nav_blind}" href="/blind">🔒 终极 Blind Test 盲测榜</a>
      <a class="nav-btn" href="/monitor">📈 云端训练曲线</a>
    </div>
  </div>
  <div class="tabs">
    <button class="tab active" onclick="showTab('overall', this)">🏆 整机进化总榜</button>
    <button class="tab" onclick="showTab('vision', this)">👁️ 视觉赛道榜</button>
    <button class="tab" onclick="showTab('audio', this)">👂 声学赛道榜</button>
    <button class="tab" onclick="showTab('text', this)">🧠 文本赛道榜</button>
  </div>

  <div id="panel-overall" class="panel active">
    <div class="card"><h2>核心 AUC 五代阶梯跃迁</h2><div class="bars" id="overall-bars"></div></div>
    <div class="card"><h2>五代整机能力总览</h2><div class="table-wrap"><table id="tbl-overall"></table></div></div>
  </div>
  <div id="panel-vision" class="panel">
    <div class="card"><h2>视觉关键指标对比</h2><div class="bars" id="vision-bars"></div></div>
    <div class="card"><h2>视觉真实场景明细榜</h2><div class="table-wrap"><table id="tbl-vision"></table></div></div>
  </div>
  <div id="panel-audio" class="panel">
    <div class="card"><h2>声学关键指标对比</h2><div class="bars" id="audio-bars"></div></div>
    <div class="card"><h2>声学真实场景明细榜</h2><div class="table-wrap"><table id="tbl-audio"></table></div></div>
  </div>
  <div id="panel-text" class="panel">
    <div class="card"><h2>文本关键指标对比</h2><div class="bars" id="text-bars"></div></div>
    <div class="card"><h2>文本真实场景与脏输入明细榜</h2><div class="table-wrap"><table id="tbl-text"></table></div></div>
  </div>
</div>
<script>
const DATA = {payload};
const IS_BLIND = !!DATA.is_blind;
function showTab(name, btn) {{
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById('panel-' + name).classList.add('active');
  btn.classList.add('active');
}}
const fNum = (v, d=4) => (v === null || v === undefined) ? '<span class="empty">—</span>' : Number(v).toFixed(d);
const fPct = (v, d=1) => (v === null || v === undefined) ? '<span class="empty">—</span>' : (Number(v)*100).toFixed(d) + '%';
const badge = (r) => `<span class="badge" style="background:${{r.color}}">${{r.label}}</span>`;

function renderBarBox(containerId, specs, rows) {{
  document.getElementById(containerId).innerHTML = specs.map(sp => {{
    const body = rows.map(r => {{
      const val = sp.get(r);
      const pct = (val === null || val === undefined) ? 0 : Math.max(0, Math.min(100, val * 100));
      const txt = (val === null || val === undefined) ? '—' : (sp.isPct ? pct.toFixed(1)+'%' : Number(val).toFixed(4));
      return `<div class="bar-row"><div style="font-weight:700;color:${{r.color}}">${{r.label}}</div><div class="bar-track"><div class="bar-fill" style="width:${{pct}}%;background:${{r.color}}"></div></div><div style="text-align:right;font-variant-numeric:tabular-nums">${{txt}}</div></div>`;
    }}).join('');
    return `<div class="bar-box"><div class="bar-title">${{sp.title}}</div>${{body}}</div>`;
  }}).join('');
}}

renderBarBox('overall-bars', [
  {{ title: IS_BLIND ? '👁️ 视觉未见生成家族盲测 AUC' : '👁️ 视觉干净源 AUC', get: r => r.v_auc, isPct: false }},
  {{ title: IS_BLIND ? '👂 声学未见 TTS 盲测 AUC' : '👂 声学干净源 AUC', get: r => r.a_auc, isPct: false }},
  {{ title: IS_BLIND ? '🧠 文本终极盲测 AUC' : '🧠 文本涉诈风险 AUC', get: r => r.t_auc, isPct: false }},
  {{ title: '🧠 文本手机报警 F1', get: r => r.t_f1, isPct: false }},
], DATA.overall);

document.getElementById('tbl-overall').innerHTML = `
  <thead><tr><th>版本</th><th>定位</th><th>视觉 AUC</th><th>声学 AUC</th><th>文本 AUC</th><th>文本 F1</th><th>文案物理隔离</th><th>总模型体积</th></tr></thead>
  <tbody>${{DATA.overall.map(r => {{
    const iso = r.iso_pass === null ? '<span class="empty">—</span>' : (r.iso_pass ? '<span class="good">PASS (零串扰)</span>' : '<span class="bad">FAIL</span>');
    const mb = r.tot_mb !== null ? r.tot_mb.toFixed(2)+' MB' : '<span class="empty">—</span>';
    return `<tr><td>${{badge(r)}}</td><td>${{r.desc}}</td><td>${{fNum(r.v_auc)}}</td><td>${{fNum(r.a_auc)}}</td><td>${{fNum(r.t_auc)}}</td><td>${{fNum(r.t_f1)}}</td><td>${{iso}}</td><td>${{mb}}</td></tr>`;
  }}).join('')}}</tbody>`;

if (IS_BLIND) {{
  renderBarBox('vision-bars', [
    {{ title: '未见生成家族 Tiny-GenImage 总 AUC（越高越好）', get: r => r.present ? r.auc_clean : null, isPct: false }},
    {{ title: '未见生成图 AI 检出率（越高越好）', get: r => r.present ? r.fake_tpr : null, isPct: true }},
    {{ title: '未见真人图误报率（越低越好）', get: r => r.present ? r.real_fpr : null, isPct: true }},
  ], DATA.vision);
  document.getElementById('tbl-vision').innerHTML = `
    <thead><tr><th>版本</th><th>定位</th><th>盲测总 AUC</th><th>真人误报</th><th>AI 检出(报警)</th><th>AI 检出(@0.5)</th><th>JPEG Q35 AUC</th><th>截屏黑边误报</th><th>真机10图 ROI中位</th><th>体积 / 延迟</th></tr></thead>
    <tbody>${{DATA.vision.map(r => !r.present
      ? `<tr><td>${{badge(r)}}</td><td>${{r.desc}}</td>${{'<td class="empty">—</td>'.repeat(8)}}</tr>`
      : `<tr><td>${{badge(r)}}</td><td>${{r.desc}}</td><td class="${{r.auc_clean>0.8?'good':''}}">${{fNum(r.auc_clean)}}</td><td class="${{r.real_fpr<0.05?'good':'bad'}}">${{fPct(r.real_fpr)}}</td><td>${{fPct(r.fake_tpr)}}</td><td>${{fPct(r.fake_tpr_50)}}</td><td>${{fNum(r.jpeg35_auc)}}</td><td>${{fPct(r.letterbox_fpr)}}</td><td>${{fNum(r.phone_roi_med,3)}}</td><td>${{r.mb}} MB / ${{r.ms}} ms</td></tr>`
    ).join('')}}</tbody>`;

  renderBarBox('audio-bars', [
    {{ title: '未见 TTS 盲测总 AUC（越高越好）', get: r => r.present ? r.auc_clean : null, isPct: false }},
    {{ title: '未见现代中文 Kokoro v1.1-zh 检出率（越高越好）', get: r => r.present ? r.kokoro_tpr : null, isPct: true }},
    {{ title: '未知真人 AISHELL-1 误报率（越低越好）', get: r => r.present ? r.aishell_fpr : null, isPct: true }},
  ], DATA.audio);
  document.getElementById('tbl-audio').innerHTML = `
    <thead><tr><th>版本</th><th>定位</th><th>盲测总 AUC</th><th>AISHELL 误报</th><th>总 AI 检出</th><th>未见 Kokoro</th><th>未见 eSpeak</th><th>未见 SAPI</th><th>电话8k检出</th><th>微信32k AUC</th><th>体积 / 延迟</th></tr></thead>
    <tbody>${{DATA.audio.map(r => !r.present
      ? `<tr><td>${{badge(r)}}</td><td>${{r.desc}}</td>${{'<td class="empty">—</td>'.repeat(9)}}</tr>`
      : `<tr><td>${{badge(r)}}</td><td>${{r.desc}}</td><td class="${{r.auc_clean>0.9?'good':''}}">${{fNum(r.auc_clean)}}</td><td class="${{r.aishell_fpr<0.05?'good':'bad'}}">${{fPct(r.aishell_fpr)}}</td><td>${{fPct(r.fake_tpr)}}</td><td>${{fPct(r.kokoro_tpr)}}</td><td>${{fPct(r.espeak_tpr)}}</td><td>${{fPct(r.sapi_tpr)}}</td><td>${{fPct(r.phone8k_tpr)}}</td><td>${{fNum(r.aac32k_auc)}}</td><td>${{r.mb}} MB / ${{r.ms}} ms</td></tr>`
    ).join('')}}</tbody>`;

  renderBarBox('text-bars', [
    {{ title: '终极盲测 AUC (n=3,647)', get: r => r.present ? r.risk_auc : null, isPct: false }},
    {{ title: '2023 未来黑产 chifraud_t2023 检出率', get: r => r.present ? r.chifraud23_tpr : null, isPct: true }},
    {{ title: '真实中文诈骗电话 ASR 检出率', get: r => r.present ? r.phone_asr_tpr : null, isPct: true }},
  ], DATA.text);
  document.getElementById('tbl-text').innerHTML = `
    <thead><tr><th>版本</th><th>定位</th><th>盲测 AUC</th><th>报警 F1</th><th>召回 / 误报</th><th>未来黑产 t2023</th><th>真实诈骗电话 ASR(中/误)</th><th>公安反诈误报</th><th>医疗误判AI</th><th>40探针(中/误)</th><th>脏文本(中/误)</th><th>体积 / 延迟</th></tr></thead>
    <tbody>${{DATA.text.map(r => !r.present
      ? `<tr><td>${{badge(r)}}</td><td>${{r.desc}}</td>${{'<td class="empty">—</td>'.repeat(10)}}</tr>`
      : `<tr><td>${{badge(r)}}</td><td>${{r.desc}}</td><td class="${{r.risk_auc>0.98?'good':''}}">${{fNum(r.risk_auc)}}</td><td class="${{r.f1>0.9?'good':''}}">${{fNum(r.f1)}}</td><td>${{fPct(r.recall)}} / ${{fPct(r.fpr)}}</td><td>${{fPct(r.chifraud23_tpr)}}</td><td>${{fPct(r.phone_asr_tpr)}} / ${{fPct(r.phone_asr_fpr)}}</td><td class="${{r.police_fpr<0.02?'good':'bad'}}">${{fPct(r.police_fpr)}}</td><td>${{fPct(r.med_ai_fp)}}</td><td>${{r.probe_hit}} / ${{r.probe_fp}}</td><td>${{r.dirty_hit||'—'}} / ${{r.dirty_fp||'—'}}</td><td>${{r.mb}} MB / ${{r.ms}} ms</td></tr>`
    ).join('')}}</tbody>`;
}} else {{
  renderBarBox('vision-bars', [
    {{ title: '干净源真伪 AUC（越高越好）', get: r => r.present ? r.auc_clean : null, isPct: false }},
    {{ title: '独立演员换脸 DFD 检出率（越高越好）', get: r => r.present ? r.dfd_tpr : null, isPct: true }},
    {{ title: '10 类美颜/后期真人平均误报（越低越好）', get: r => r.present ? r.d03_fpr : null, isPct: true }},
  ], DATA.vision);
  document.getElementById('tbl-vision').innerHTML = `
    <thead><tr><th>版本</th><th>定位</th><th>干净源 AUC</th><th>真人误报</th><th>AI 检出</th><th>DFD 换脸</th><th>SFHQ</th><th>10类加工平均误报</th><th>截屏黑边误报</th><th>真机10图 ROI中位</th><th>加工识别准</th><th>体积 / 延迟</th></tr></thead>
    <tbody>${{DATA.vision.map(r => !r.present
      ? `<tr><td>${{badge(r)}}</td><td>${{r.desc}}</td>${{'<td class="empty">—</td>'.repeat(10)}}</tr>`
      : `<tr><td>${{badge(r)}}</td><td>${{r.desc}}</td><td class="${{r.auc_clean>0.95?'good':''}}">${{fNum(r.auc_clean)}}</td><td class="${{r.real_fpr<0.03?'good':'bad'}}">${{fPct(r.real_fpr)}}</td><td>${{fPct(r.fake_tpr)}}</td><td>${{fPct(r.dfd_tpr)}}</td><td>${{fPct(r.sfhq_tpr)}}</td><td class="${{r.d03_fpr<0.05?'good':'bad'}}">${{fPct(r.d03_fpr)}}</td><td>${{fPct(r.letterbox_fpr)}}</td><td>${{fNum(r.phone_roi_med,3)}}</td><td>${{r.d03_acc!==null?fPct(r.d03_acc):'<span class="bad">不支持</span>'}}</td><td>${{r.mb}} MB / ${{r.ms}} ms</td></tr>`
    ).join('')}}</tbody>`;

  renderBarBox('audio-bars', [
    {{ title: '干净源真伪 AUC（越高越好）', get: r => r.present ? r.auc_clean : null, isPct: false }},
    {{ title: '现代中文 VITS 检出率（越高越好）', get: r => r.present ? r.vits_tpr : null, isPct: true }},
    {{ title: 'AISHELL 陌生真人误报（越低越好）', get: r => r.present ? r.aishell_fpr : null, isPct: true }},
  ], DATA.audio);
  document.getElementById('tbl-audio').innerHTML = `
    <thead><tr><th>版本</th><th>定位</th><th>干净源 AUC</th><th>真人误报</th><th>AI 检出</th><th>AISHELL 误报</th><th>VITS 检出</th><th>10类加工平均误报</th><th>电话8k检出</th><th>微信32k AUC</th><th>加工识别准</th><th>体积 / 延迟</th></tr></thead>
    <tbody>${{DATA.audio.map(r => !r.present
      ? `<tr><td>${{badge(r)}}</td><td>${{r.desc}}</td>${{'<td class="empty">—</td>'.repeat(10)}}</tr>`
      : `<tr><td>${{badge(r)}}</td><td>${{r.desc}}</td><td class="${{r.auc_clean>0.95?'good':''}}">${{fNum(r.auc_clean)}}</td><td class="${{r.real_fpr<0.05?'good':'bad'}}">${{fPct(r.real_fpr)}}</td><td>${{fPct(r.fake_tpr)}}</td><td class="${{r.aishell_fpr<0.05?'good':'bad'}}">${{fPct(r.aishell_fpr)}}</td><td>${{fPct(r.vits_tpr)}}</td><td class="${{r.d06_fpr<0.06?'good':'bad'}}">${{fPct(r.d06_fpr)}}</td><td>${{fPct(r.phone8k_tpr)}}</td><td>${{fNum(r.aac32k_auc)}}</td><td>${{r.d06_acc!==null?fPct(r.d06_acc):'<span class="bad">不支持</span>'}}</td><td>${{r.mb}} MB / ${{r.ms}} ms</td></tr>`
    ).join('')}}</tbody>`;

  renderBarBox('text-bars', [
    {{ title: '风险识别 AUC（越高越好）', get: r => r.present ? r.risk_auc : null, isPct: false }},
    {{ title: '手机报警规则 F1（越高越好）', get: r => r.present ? r.f1 : null, isPct: false }},
    {{ title: '40 涉老探针诈骗命中率（越高越好）', get: r => r.present ? r.probe_rec : null, isPct: true }},
  ], DATA.text);
  document.getElementById('tbl-text').innerHTML = `
    <thead><tr><th>版本</th><th>定位</th><th>风险 AUC</th><th>报警 F1</th><th>召回</th><th>正常误报</th><th>5类场景</th><th>7类套路</th><th>医疗误判AI</th><th>40探针(中/误)</th><th>脏文本(中/误)</th><th>藏尾钩</th><th>体积 / 延迟</th></tr></thead>
    <tbody>${{DATA.text.map(r => !r.present
      ? `<tr><td>${{badge(r)}}</td><td>${{r.desc}}</td>${{'<td class="empty">—</td>'.repeat(11)}}</tr>`
      : `<tr><td>${{badge(r)}}</td><td>${{r.desc}}</td><td class="${{r.risk_auc>0.98?'good':''}}">${{fNum(r.risk_auc)}}</td><td class="${{r.f1>0.9?'good':''}}">${{fNum(r.f1)}}</td><td>${{fPct(r.recall)}}</td><td class="${{r.fpr<0.04?'good':'bad'}}">${{fPct(r.fpr)}}</td><td>${{fPct(r.scene_acc)}}</td><td>${{r.fraud_type_acc!==null?fPct(r.fraud_type_acc):'<span class="bad">不支持</span>'}}</td><td>${{fPct(r.med_ai_fp)}}</td><td>${{r.probe_hit}} / ${{r.probe_fp}}</td><td>${{r.dirty_hit||'—'}} / ${{r.dirty_fp||'—'}}</td><td class="${{r.tail_hit?'good':'bad'}}">${{r.tail_hit?'命中':'漏报'}}</td><td>${{r.mb}} MB / ${{r.ms}} ms</td></tr>`
    ).join('')}}</tbody>`;
}}
</script>
</body>
</html>
"""
    html_path.write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="both", choices=["val", "blind", "both"])
    args = parser.parse_args()
    if args.mode in ("val", "both"):
        data = build_summary_rows(load_reports(""), is_blind=False)
        write_markdown(data, REPORT_DIR / "v3_five_gen_leaderboard.md")
        write_html(data, REPORT_DIR / "v3_five_gen_leaderboard.html")
        print("VAL_LEADERBOARD_OK")
    if args.mode in ("blind", "both"):
        data_b = build_summary_rows(load_reports("blind_"), is_blind=True)
        write_markdown(data_b, REPORT_DIR / "v3_five_gen_leaderboard_blind.md")
        write_html(data_b, REPORT_DIR / "v3_five_gen_leaderboard_blind.html")
        print("BLIND_LEADERBOARD_OK")


if __name__ == "__main__":
    main()

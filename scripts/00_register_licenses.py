"""
开源数据集许可自动核验与留痕脚本。
自动抓取每个选用数据集的 README/LICENSE 存档，生成 00_manifests/license_registry.csv，
便于竞赛申报与个人研究台账（03 样本与许可）直接复核引用。
"""
import csv
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(r"D:\SilverEye-Workspace\src")))
from silvereye.env_config import MANIFEST_DIR, setup_d_drive_env

setup_d_drive_env()

from huggingface_hub import HfApi, hf_hub_download

SELECTED_DATASETS = [
    {
        "modality": "vision",
        "repo_id": "ComplexDataLab/OpenFakeTiny",
        "role": "AI 整图生成与真实图主数据集（含生成器模型标签，支持跨生成器留出盲测）",
        "declared_license": "见同源 OpenFake (cc-by-nc-4.0)，需复核 README",
        "usage_scope": "训练/校准/验证/未知生成器盲测",
    },
    {
        "modality": "vision",
        "repo_id": "thenewsupercell/with_id_celeb-df-image-dataset",
        "role": "人脸换脸/深度伪造帧数据（含 original_file_name，可按源视频严格分组）",
        "declared_license": "衍生自 Celeb-DF 学术许可，需复核 README",
        "usage_scope": "训练/验证/盲测（人脸伪造补充）",
    },
    {
        "modality": "vision",
        "repo_id": "JoyCN/ai-generated-ecommerce-images",
        "role": "电商带货场景 AI 生成商品图补充",
        "declared_license": "cc0-1.0",
        "usage_scope": "带货场景视觉训练与测试补充",
    },
    {
        "modality": "audio",
        "repo_id": "SpeechAntiSpoofingBenchmarks/CFAD",
        "role": "中文伪造语音基准（含多声码器与噪声条件）",
        "declared_license": "cc-by-4.0",
        "usage_scope": "中文声学鉴伪训练/校准/验证/盲测",
    },
    {
        "modality": "audio",
        "repo_id": "AISHELL/AISHELL-1",
        "role": "开源中文多说话人纯真人语音库（补齐真人训练样本与按说话人隔离）",
        "declared_license": "apache-2.0",
        "usage_scope": "中文真人声学底座与困难负样本池",
    },
    {
        "modality": "audio",
        "repo_id": "SpeechAntiSpoofingBenchmarks/InTheWild",
        "role": "真实复杂野外环境深度伪造语音（含说话人字段）",
        "declared_license": "apache-2.0",
        "usage_scope": "跨环境鲁棒训练与独立盲测",
    },
    {
        "modality": "bgm_noise",
        "repo_id": "FluidInference/musan",
        "role": "免版权背景音乐与环境噪声库（短视频 BGM 混音退化模拟）",
        "declared_license": "cc-by-4.0 (OpenSLR MUSAN)",
        "usage_scope": "训练期与测试期短视频配乐干扰增强",
    },
    {
        "modality": "text",
        "repo_id": "Hello-SimpleAI/HC3-Chinese",
        "role": "中文人类 vs AI 文本检测主数据集",
        "declared_license": "cc-by-sa-4.0",
        "usage_scope": "AI 文本识别分支训练与测试",
    },
    {
        "modality": "text",
        "repo_id": "Tongjilibo/THUCNews",
        "role": "中文新闻/金融/娱乐场景文本语料",
        "declared_license": "apache-2.0",
        "usage_scope": "独立场景分类训练与测试",
    },
    {
        "modality": "text",
        "repo_id": "BillGPT/Chinese-medical-dialogue-data",
        "role": "中文医疗问答场景语料",
        "declared_license": "mit",
        "usage_scope": "独立场景分类（医疗）训练与测试",
    },
    {
        "modality": "text",
        "repo_id": "lansinuote/ChnSentiCorp",
        "role": "中文商品/消费评论语料（带货场景补充）",
        "declared_license": "学术公开语料，需复核 README",
        "usage_scope": "独立场景分类（带货/消费）",
    },
    {
        "modality": "text",
        "repo_id": "Olivi-9/Chinese-Spam-Dataset",
        "role": "中文垃圾营销与可疑话术文本",
        "declared_license": "公开研究语料，需复核 README",
        "usage_scope": "诈骗与误导风险线索分支",
    },
    {
        "modality": "text",
        "repo_id": "vanila434/chinese-american-elder-fraud-qa",
        "role": "老年人群反诈话术与风险核实语料（筛选简体中文子集）",
        "declared_license": "cc-by-4.0",
        "usage_scope": "诈骗与误导风险线索分支",
    },
]


def main() -> None:
    api = HfApi()
    lic_dir = MANIFEST_DIR / "licenses"
    lic_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for item in SELECTED_DATASETS:
        repo = item["repo_id"]
        safe_name = repo.replace("/", "__")
        card_license = ""
        saved_files = []
        status = "ok"
        try:
            info = api.dataset_info(repo, files_metadata=False)
            if info.card_data and info.card_data.get("license"):
                card_license = str(info.card_data.get("license"))
            for fname in ("README.md", "LICENSE", "LICENSE.txt"):
                try:
                    p = hf_hub_download(repo_id=repo, filename=fname, repo_type="dataset")
                    dst = lic_dir / f"{safe_name}__{fname}"
                    dst.write_bytes(Path(p).read_bytes())
                    saved_files.append(str(dst))
                except Exception:
                    pass
        except Exception as e:
            status = f"error: {e}"

        rows.append(
            {
                "checked_at": now,
                "modality": item["modality"],
                "repo_id": repo,
                "url": f"https://huggingface.co/datasets/{repo}",
                "hf_card_license": card_license or "(未在 YAML 卡片声明，见归档 README)",
                "note_license": item["declared_license"],
                "role": item["role"],
                "usage_scope": item["usage_scope"],
                "archived_docs": "; ".join(saved_files),
                "status": status,
            }
        )
        print(f"[{status}] {repo} -> card_license={card_license or 'N/A'} | docs={len(saved_files)}")

    out_csv = MANIFEST_DIR / "license_registry.csv"
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved license registry to: {out_csv}")


if __name__ == "__main__":
    main()

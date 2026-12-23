"""Synthetic data in the same schema as the real raw data.

The generator writes every raw input the pipeline consumes: destination metadata, raw posts
(including posts that screening should remove), photographs, an image manifest with face flags,
expert-panel ratings, human-coder files, simulated annotation-model responses, and simulated
CLIP probe scores. Effects follow the hypothesized pattern (meaning-narrative elements raise
expressed place identity more; sensory-aesthetic elements have larger direct links that grow
from nostalgia to pleasure) so that downstream tables are interpretable, but every number
produced from this data is illustrative only.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import expit
from scipy.stats import norm

from design_emotion.constructs import (
    CANDIDATES,
    DIMENSIONS,
    EPI_CRITERIA,
    GROUPS,
    MEDIATOR,
    NARRATIVE,
    OUTCOMES,
    PLATFORMS,
    SENSORY,
    VISUAL_DIMENSIONS,
)
from design_emotion.utils.config import load_resource
from design_emotion.utils.io import ensure_dir
from design_emotion.validation.sampling import stratified_sample

log = logging.getLogger(__name__)

PROVINCES = {
    "Zhejiang": 9,
    "Jiangsu": 7,
    "Chongqing": 8,
    "Sichuan": 4,
    "Fujian": 3,
    "Anhui": 4,
    "Jiangxi": 3,
    "Hunan": 3,
    "Guizhou": 2,
    "Yunnan": 2,
}

SNIPPETS = {
    "D1": ["青石板路被磨得很光滑", "夯土墙上还能看到稻草", "手工竹编的栏杆很有质感", "老木头门窗的纹理很细"],
    "D2": ["油菜花和灰瓦屋顶配在一起", "傍晚灯笼把小巷照得很暖", "梯田里的茶树一层层的绿", "白墙黛瓦配上竹林"],
    "D3": ["一路都能听到溪水声", "巷子里飘着桂花香", "把手伸进清凉的泉水里", "踩在木栈道上咯吱作响"],
    "D4": ["每家门上都有剪纸图案", "招牌用的是老县城的书法", "广场上到处是石磨造型", "墙上画着本地的蓝印花纹样"],
    "D5": ["修复的粮仓讲了公社存粮的故事", "墙上写着挑盐人的历史", "老油坊还保留着当年的样子", "展陈介绍了村里种茶的历史"],
    "D6": ["我们在作坊里自己做豆腐", "孩子可以踩水车", "晚上跟村民一起在广场跳舞", "报名参加了扎染体验课"],
    MEDIATOR: ["感觉像回到了外婆家的村子", "这就是属于我的地方", "很亲切，像自己的家乡", "这里让我觉得和自己有关"],
}
OPENERS = ["周末和朋友来村里走走", "带家人来古镇住了一晚", "第一次来这个村", "趁假期来这边看看", "开车来古镇玩了一天"]
FILLERS = [
    "整体体验不错", "慢慢逛半天刚好", "民宿干净", "路上风景很好", "适合拍照", "小巷不长但很有味道",
    "早上人比较少", "中午在村口吃了农家菜", "停车场离入口有点远", "下次想住久一点", "导航有点绕",
    "周边还有几个点可以走", "门口有接驳车", "建议穿运动鞋", "傍晚的时候光线最好", "节假日人会多一些",
]

JUNK = {
    "transactional": ["订单已经付款，申请退款还没到账", "价格比上次贵了，发票怎么开", "退票流程太慢，订单一直没处理"],
    "promotional": ["限时优惠券，加微信领取", "团购价最低，点击链接下单", "代购门票请联系 vx 客服"],
    "unrelated": ["今天公司加班到很晚，好累", "新买的手机电池不太行", "下周要考试了好紧张"],
}


@dataclass
class SyntheticSpec:
    """Size and noise settings for the synthetic data."""

    n_destinations: int = 45
    entries_mean: int = 70
    entries_min: int = 45
    entries_max: int = 100
    junk_rate: float = 0.1
    photo_rate: float = 0.634
    extra_images_mean: float = 0.95
    face_rate: float = 0.066
    image_size: int = 24
    validation_n: int = 600
    n_experts: int = 13
    seed: int = 2026


# Generating parameters (latent scale; illustrative, not targets).
MENTION_RATES = np.array([0.38, 0.43, 0.29, 0.35, 0.32, 0.26])
A_PATH = np.array([0.45, 0.25, 0.35, 0.65, 0.85, 0.60])
B_PATH = np.array([0.34, 0.28, 0.23, 0.20])
DIRECT = np.array(
    [
        [0.10, 0.08, 0.07, 0.09, 0.07, 0.06],  # nostalgia
        [0.16, 0.18, 0.12, 0.08, 0.07, 0.09],  # immersion
        [0.15, 0.17, 0.13, 0.05, 0.04, 0.06],  # restoration
        [0.18, 0.20, 0.14, 0.08, 0.06, 0.08],  # pleasure
    ]
)
INTERCEPTS = np.array([0.85, 1.05, 1.15, 1.30])
AFFECT_LOADING = np.array([0.55, 0.8, 0.8, 0.8])


def _destinations(spec: SyntheticSpec, rng: np.random.Generator) -> pd.DataFrame:
    provinces = [p for p, k in PROVINCES.items() for _ in range(k)][: spec.n_destinations]
    while len(provinces) < spec.n_destinations:
        provinces.append(list(PROVINCES)[len(provinces) % len(PROVINCES)])
    rows = []
    sources = ["design practice report", "public reporting", "local cultural and tourism bulletin"]
    for i, prov in enumerate(provinces, start=1):
        year = int(rng.integers(2014, 2023))
        rows.append(
            {
                "destination_id": f"S{i:02d}",
                "name": f"Town{i:02d}",
                "province": prov,
                "operation_start": f"{year}-{int(rng.integers(1, 13)):02d}-01",
                "intervention_record": sources[i % 3],
                "n_public_posts": int(rng.integers(120, 900)),
                "onsite_photos": 1,
            }
        )
    # Three candidates that fail one criterion each.
    fails = [
        {"operation_start": "2025-03-01", "intervention_record": sources[0], "n_public_posts": 300},
        {"operation_start": "2018-05-01", "intervention_record": "", "n_public_posts": 300},
        {"operation_start": "2017-05-01", "intervention_record": sources[1], "n_public_posts": 60},
    ]
    for j, f in enumerate(fails, start=spec.n_destinations + 1):
        rows.append({"destination_id": f"S{j:02d}", "name": f"Town{j:02d}", "province": "Zhejiang", "onsite_photos": 1, **f})
    return pd.DataFrame(rows)


def _latent_entries(spec: SyntheticSpec, dest_ids: list[str], rng: np.random.Generator) -> pd.DataFrame:
    """Draw true codes for genuine entries."""
    n_d = len(dest_ids)
    sizes = np.clip(rng.poisson(spec.entries_mean, n_d), spec.entries_min, spec.entries_max)
    dest = np.repeat(dest_ids, sizes)
    n = len(dest)
    d_index = np.repeat(np.arange(n_d), sizes)

    u_mention = rng.normal(0, 0.25, (n_d, 6))
    u_epi = rng.normal(0, 0.45, n_d)
    u_out = rng.normal(0, 0.27, (n_d, 4))

    platform = rng.choice(PLATFORMS, size=n, p=[0.45, 0.22, 0.33])
    start = pd.Timestamp("2023-10-01").value // 10**9
    end = pd.Timestamp("2026-09-30").value // 10**9
    posted = pd.to_datetime(rng.integers(start, end, n), unit="s").strftime("%Y-%m-%d")
    has_photo = (rng.random(n) < spec.photo_rate).astype(int)

    common = rng.normal(size=(n, 1))
    z = np.sqrt(0.5) * common + np.sqrt(0.5) * rng.normal(size=(n, 6)) + u_mention[d_index]
    D = (z > norm.ppf(1 - MENTION_RATES)).astype(int)

    # Target text length is drawn independently of content; texts are padded with filler up to it.
    target_len = np.exp(rng.normal(np.log(150), 0.35, n))
    length_z = (np.log(target_len) - np.log(target_len).mean()) / np.log(target_len).std()
    eta = -2.05 + D @ A_PATH + 0.12 * length_z + 0.15 * has_photo + u_epi[d_index]
    epi = (rng.random(n) < expit(eta)).astype(int)

    affect = rng.normal(0, 0.75, n)
    ystar = (
        INTERCEPTS[None, :]
        + D @ DIRECT.T
        + epi[:, None] * B_PATH[None, :]
        + 0.05 * length_z[:, None]
        + affect[:, None] * AFFECT_LOADING[None, :]
        + u_out[d_index]
        + rng.normal(0, 0.42, (n, 4))
    )
    y = np.clip(np.rint(ystar), 0, 3).astype(int)

    df = pd.DataFrame({"destination_id": dest, "platform": platform, "posted_at": posted, "has_photo": has_photo, "target_len": target_len})
    for k, d in enumerate(DIMENSIONS):
        df[d] = D[:, k]
    df[MEDIATOR] = epi
    for k, o in enumerate(OUTCOMES):
        df[o] = y[:, k]
    return df


def _emotion_phrases(level: int, emotion: str, lexicon: dict, rng: np.random.Generator) -> list[str]:
    terms = list(lexicon["emotions"][emotion])
    out = []
    for _ in range(level):
        if rng.random() < 0.85:
            out.append("很" + terms[int(rng.integers(len(terms)))])
    if level == 0 and rng.random() < 0.08:
        out.append("并不" + terms[int(rng.integers(len(terms)))])
    return out


def _compose_text(row: pd.Series, lexicon: dict, rng: np.random.Generator, used: set[str]) -> str:
    for _ in range(50):
        parts = [OPENERS[int(rng.integers(len(OPENERS)))]]
        for d in list(DIMENSIONS) + [MEDIATOR]:
            if row[d] == 1:
                bank = SNIPPETS[d]
                parts.append(bank[int(rng.integers(len(bank)))])
        for o in OUTCOMES:
            parts.extend(_emotion_phrases(int(row[o]), o, lexicon, rng))
        while sum(len(x) + 1 for x in parts) < row["target_len"]:
            parts.append(FILLERS[int(rng.integers(len(FILLERS)))])
        head, tail = parts[0], parts[1:]
        tail = [tail[i] for i in rng.permutation(len(tail))]
        parts = [head] + tail + [f"{int(rng.integers(1, 13))}月{int(rng.integers(1, 29))}号来的"]
        text = "，".join(parts) + "。"
        if text not in used:
            used.add(text)
            return text
    return text


def _image(rng: np.random.Generator, d: np.ndarray, size: int) -> np.ndarray:
    """Draw a small RGB image whose color and texture depend on D1-D3."""
    if d[1]:
        base = np.array([rng.uniform(60, 120), rng.uniform(140, 200), rng.uniform(60, 110)])
    else:
        g = rng.uniform(110, 160)
        base = np.array([g, g, g]) + rng.normal(0, 8, 3)
    img = np.ones((size, size, 3)) * base
    amp = 45 if d[0] else 8
    img += rng.normal(0, amp, (size, size, 1))
    if d[2] and rng.random() < 0.5:
        rows = rng.choice(size, size=3, replace=False)
        img[rows] = img[rows] * 0.6 + np.array([70, 130, 210]) * 0.4
    img += rng.normal(0, 6, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _expert_files(spec: SyntheticSpec, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    fields = ["landscape design"] * 4 + ["architectural design"] * 3 + ["cultural studies"] * 3 + ["rural planning"] * 3
    fields = (fields * (spec.n_experts // len(fields) + 1))[: spec.n_experts]
    experts = [f"E{i:02d}" for i in range(1, spec.n_experts + 1)]
    ratings = []
    for c in CANDIDATES:
        n_ess = int(rng.integers(spec.n_experts - 1, spec.n_experts + 1)) if c in DIMENSIONS else int(rng.integers(5, 10))
        ess = set(rng.choice(spec.n_experts, size=n_ess, replace=False).tolist())
        for i, e in enumerate(experts):
            r = int(rng.integers(6, 8)) if i in ess else int(rng.choice([2, 3, 4, 5], p=[0.1, 0.2, 0.35, 0.35]))
            ratings.append({"expert_id": e, "field": fields[i], "candidate": c, "rating": r})
    groups = []
    for d in DIMENSIONS:
        n_agree = int(rng.integers(10, spec.n_experts + 1))
        agree = set(rng.choice(spec.n_experts, size=n_agree, replace=False).tolist())
        other = NARRATIVE if GROUPS[d] == SENSORY else SENSORY
        for i, e in enumerate(experts):
            groups.append({"expert_id": e, "dimension": d, "group": GROUPS[d] if i in agree else other})
    return pd.DataFrame(ratings), pd.DataFrame(groups)


def _model_responses(truth: pd.DataFrame, rng: np.random.Generator, runs: int = 3) -> list[dict]:
    """Simulated annotation-model output: a systematic per-entry error plus per-run noise."""
    records = []
    sys_bin = rng.random((len(truth), 7)) < 0.055
    sys_grd = rng.random((len(truth), 4)) < 0.12
    sys_dir = rng.choice([-1, 1], size=(len(truth), 4))
    bvars = list(DIMENSIONS) + [MEDIATOR]
    for i, (_, row) in enumerate(truth.iterrows()):
        for r in range(runs):
            resp = {}
            for k, v in enumerate(bvars):
                val = int(row[v]) ^ int(sys_bin[i, k])
                if rng.random() < 0.04:
                    val = 1 - val
                resp[v] = val
            for k, o in enumerate(OUTCOMES):
                val = int(row[o]) + (sys_dir[i, k] if sys_grd[i, k] else 0)
                if rng.random() < 0.08:
                    val += int(rng.choice([-1, 1]))
                resp[o] = int(np.clip(val, 0, 3))
            records.append({"entry_id": row["post_id"], "run": r, "response": json.dumps(resp)})
    return records


def _flip(x: np.ndarray, p: float, rng: np.random.Generator) -> np.ndarray:
    return np.where(rng.random(x.shape) < p, 1 - x, x)


def _shift(x: np.ndarray, p: float, rng: np.random.Generator) -> np.ndarray:
    s = np.where(rng.random(x.shape) < p, rng.choice([-1, 1], size=x.shape), 0)
    return np.clip(x + s, 0, 3)


def generate(out_root: str | Path, spec: SyntheticSpec | None = None) -> dict[str, int]:
    """Write a complete synthetic raw-data folder under ``out_root/raw``.

    Returns counts of the generated objects.
    """
    spec = spec or SyntheticSpec()
    rng = np.random.default_rng(spec.seed)
    raw = ensure_dir(Path(out_root) / "raw")
    img_dir = ensure_dir(raw / "images")
    for old in img_dir.glob("*.png"):
        old.unlink()
    lexicon = load_resource("lexicon")

    dests = _destinations(spec, rng)
    dests.to_csv(raw / "destinations.csv", index=False)
    eligible_ids = dests["destination_id"].iloc[: spec.n_destinations].tolist()

    truth = _latent_entries(spec, eligible_ids, rng)
    truth.insert(0, "post_id", [f"P{i:06d}" for i in range(1, len(truth) + 1)])
    used: set[str] = set()
    truth["text"] = [_compose_text(r, lexicon, rng, used) for _, r in truth.iterrows()]
    truth["user_id"] = [f"user{int(u)}" for u in rng.integers(1, int(len(truth) * 0.8), len(truth))]

    # Photographs, face flags, and simulated CLIP probe scores.
    manifest, clip_rows, photo_files = [], [], []
    for _, row in truth.iterrows():
        if not row["has_photo"]:
            photo_files.append("")
            continue
        d = row[list(VISUAL_DIMENSIONS)].to_numpy(int)
        files = []
        for j in range(1 + rng.poisson(spec.extra_images_mean)):
            name = f"{row['post_id']}_{j}.png"
            Image.fromarray(_image(rng, d, spec.image_size)).save(img_dir / name, optimize=True)
            files.append(name)
            manifest.append({"image_file": name, "post_id": row["post_id"], "has_face": int(rng.random() < spec.face_rate)})
            latent = rng.normal()
            clip_rows.append(
                {
                    "image_file": name,
                    "D1": 0.030 * d[0] + 0.006 * latent + rng.normal(0, 0.012),
                    "D2": 0.032 * d[1] + 0.006 * latent + rng.normal(0, 0.012),
                    "D3": 0.018 * d[2] + 0.006 * latent + rng.normal(0, 0.014),
                }
            )
        photo_files.append(";".join(files))
    truth["photo_files"] = photo_files

    # Raw posts = genuine posts + posts that screening should remove.
    genuine_cols = ["post_id", "platform", "destination_id", "user_id", "posted_at", "text", "photo_files"]
    posts = truth[genuine_cols].copy()
    n_junk = int(round(spec.junk_rate * len(posts)))
    kinds = rng.choice(["transactional", "promotional", "unrelated", "duplicate", "out_of_window"], size=n_junk)
    junk = []
    for i, kind in enumerate(kinds):
        base = posts.iloc[int(rng.integers(len(posts)))]
        row = base.to_dict()
        row["post_id"] = f"Q{i:06d}"
        row["user_id"] = f"user{int(rng.integers(1, 10**6))}"
        row["photo_files"] = ""
        if kind == "duplicate":
            later = pd.Timestamp(base["posted_at"]) + pd.Timedelta(days=int(rng.integers(0, 30)))
            row["posted_at"] = min(later, pd.Timestamp("2026-09-30")).strftime("%Y-%m-%d")
        elif kind == "out_of_window":
            row["posted_at"] = f"2023-{int(rng.integers(1, 9)):02d}-15"
        else:
            bank = JUNK[kind]
            row["text"] = bank[int(rng.integers(len(bank)))]
        junk.append(row)
    posts = pd.concat([posts, pd.DataFrame(junk)], ignore_index=True)
    posts = posts.iloc[rng.permutation(len(posts))].reset_index(drop=True)
    posts.to_csv(raw / "raw_posts.csv", index=False)
    pd.DataFrame(manifest).to_csv(raw / "image_manifest.csv", index=False)
    pd.DataFrame(clip_rows).to_csv(raw / "clip_scores.csv", index=False)

    # Expert panel.
    ratings, groups = _expert_files(spec, rng)
    ratings.to_csv(raw / "expert_ratings.csv", index=False)
    groups.to_csv(raw / "expert_groups.csv", index=False)

    # Simulated annotation-model responses for genuine posts.
    with open(raw / "synthetic_responses.jsonl", "w", encoding="utf-8") as fh:
        for rec in _model_responses(truth, rng):
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Human coders on a stratified validation sample (consensus = adjudicated true code).
    sample = stratified_sample(truth, spec.validation_n, seed=spec.seed)
    coder = pd.DataFrame({"entry_id": sample["post_id"]})
    for v in list(DIMENSIONS) + [MEDIATOR]:
        x = sample[v].to_numpy(int)
        coder[f"consensus_{v}"] = x
        coder[f"coder1_{v}"] = _flip(x, 0.03, rng)
        coder[f"coder2_{v}"] = _flip(x, 0.03, rng)
    for o in OUTCOMES:
        x = sample[o].to_numpy(int)
        coder[f"consensus_{o}"] = x
        coder[f"coder1_{o}"] = _shift(x, 0.07, rng)
        coder[f"coder2_{o}"] = _shift(x, 0.07, rng)
    coder.to_csv(raw / "coder_validation.csv", index=False)

    # Blind EPI criteria judgments (pool over all genuine entries; the drawn 400 are looked up).
    p_present = np.array([0.80, 0.74, 0.66, 0.47])
    p_absent = np.array([0.24, 0.15, 0.30, 0.12])
    epi = truth[MEDIATOR].to_numpy(int)[:, None]
    met = (rng.random((len(truth), 4)) < np.where(epi == 1, p_present, p_absent)).astype(int)
    epi_df = pd.DataFrame({"entry_id": truth["post_id"]})
    for k, c in enumerate(EPI_CRITERIA):
        epi_df[f"consensus_{c}"] = met[:, k]
        epi_df[f"coder1_{c}"] = _flip(met[:, k], 0.05, rng)
        epi_df[f"coder2_{c}"] = _flip(met[:, k], 0.05, rng)
    epi_df.to_csv(raw / "coder_epi.csv", index=False)

    # Blind salience judgments of probe-scored images (pool over all images).
    clip_df = pd.DataFrame(clip_rows)
    probe = pd.DataFrame({"image_file": clip_df["image_file"]})
    for v in VISUAL_DIMENSIONS:
        s = clip_df[v].to_numpy()
        sal = (rng.random(len(s)) < expit((s - 0.015) / 0.01)).astype(int)
        probe[f"consensus_{v}"] = sal
        probe[f"coder1_{v}"] = _flip(sal, 0.05, rng)
        probe[f"coder2_{v}"] = _flip(sal, 0.05, rng)
    probe.to_csv(raw / "coder_probes.csv", index=False)

    counts = {"destinations": len(dests), "genuine_posts": len(truth), "raw_posts": len(posts), "images": len(manifest)}
    log.info("synthetic data: %s", counts)
    return counts

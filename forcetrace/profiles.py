"""Versioned, label-free settings for current tools and archived demonstrations."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from .policy import EXPAND, FINE, VERSION, decide


@dataclass(frozen=True)
class Profile:
    model: str
    policy: str
    short: str
    full: str
    expand: float
    fine: float
    cards: dict

    def decide(self, scores, points):
        return decide(scores, points, expand=self.expand, fine=self.fine)

    def estimator(self, points):
        if points not in (5, 15):
            raise ValueError("Bad window size")
        return self.short if points == 5 else self.full


CARDS = json.loads(Path(__file__).with_name("cards.json").read_text(encoding="utf-8"))
LEGACY = Profile("dev-fold1-stats-rf160-s42-v1", VERSION, "stats", "default", EXPAND, FINE, CARDS)


def selected_profile():
    raw = Path(__file__).with_name("selected.json").read_bytes()
    if (
        sha256(raw).hexdigest()
        != "b2d37c17af214e4797f0f73006e37096305c00171e2e6f3299502daad05691a6"
    ):
        raise ValueError("开发选型文件与已验收版本不一致")
    cfg = json.loads(raw)
    expand, fine = cfg["expand"], cfg["fine"]
    policy = cfg["id"] + "-policy"
    card = {
        "version": policy + "-card1",
        "source": "ForceTrace v0.3 · docs/PROTOCOL.md §2",
        "text": f"力迹开发选型规则。快速初筛前 5 点的前两名分差小于 {expand} 且授权足够时可补全，受限时只报告初筛。"
        f"15 点时，细类和大类首位唯一且一致、细类分差至少 {fine} 方可报告细类倾向。"
        "否则若碰撞大类唯一居首、合计得分至少 0.50 且大类分差至少 0.15，只报碰撞倾向，位置待复核。"
        "其余转人工复核。阈值由力迹项目在开发集上选定，尚未做独立测试。",
    }
    return Profile(
        cfg["id"] + "-fold1-raw-balanced-rf160-s42",
        policy,
        cfg["short"],
        cfg["full"],
        expand,
        fine,
        {**CARDS, "policy": card},
    )


CURRENT = selected_profile()


def profile_for(version):
    for profile in (LEGACY, CURRENT):
        if version == profile.model:
            return profile
    raise ValueError("未知模型版本，不能推断其决策规则")

# -*- coding: utf-8 -*-
"""Rule Card → CrimpVision 限值文件 转换 CLI。

核心逻辑已收进 workbench/backend/ai/rulecard.py（后端上传规格书时用同一份，
两处不会再分叉）。本脚本只是命令行包装，离线批量转换用：

    python rulecard_to_limits.py                    # 转换 rule_cards/ 下所有卡片
    python rulecard_to_limits.py rule_cards/HSD-0.64.json

名称映射/输出位置与后端完全一致：
    Ch → CH, Cw → CWM, La → LA, alphaW → AW（单位 deg）
    BaseThickness → base_thickness_mm 元数据（BT 物理标定锚点，不进限值表）
    输出 workbench/backend/ai/limits_<型号>.json，不动全局 limits.json。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from workbench.backend.ai import rulecard  # noqa: E402


def main(argv):
    card_dir = rulecard.CARD_DIR
    cards = [Path(p) for p in argv[1:]] or sorted(card_dir.glob("*.json"))
    if not cards:
        print("没有找到 Rule Card: %s" % card_dir)
        return 1
    for card_path in cards:
        try:
            card = rulecard.validate_card(
                json.loads(card_path.read_text(encoding="utf-8")))
            saved = rulecard.save_card(card)
        except (rulecard.RulecardError, ValueError) as exc:
            print("跳过 %s: %s" % (card_path.name, exc))
            continue
        print("%s -> %s" % (card_path.name, saved["limits_path"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

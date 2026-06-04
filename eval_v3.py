"""Run evaluation on the trained EfficientNet model."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from automate_pipeline import (  # noqa: E402
    _gen_holdout_images,
    _load_predictor,
    evaluate_holdout,
    evaluate_user_images,
)


def main() -> int:
    checkpoint = PROJECT_ROOT / "checkpoints_v3_effnet" / "best_v3.pth"
    holdout = PROJECT_ROOT / "dataset_holdout_v3"

    print("Generating holdout images ...")
    _gen_holdout_images(holdout, n_per_class=2)
    print(f"  Holdout count: {len(list(holdout.glob('*.png')))}")

    print(f"Loading predictor from {checkpoint} ...")
    predictor = _load_predictor(checkpoint)
    print(f"  backbone: {predictor.backbone}")
    print(f"  classes ({len(predictor.classes)}): {predictor.classes}")

    print("\nEvaluating holdout ...")
    holdout_results = evaluate_holdout(predictor, holdout)
    total = holdout_results["overall_total"]
    correct = holdout_results["overall_correct"]
    print(f"\nHoldout acc: {correct}/{total} = {100*correct/max(1,total):.2f}%")

    print("\nEvaluating user images ...")
    user_results = evaluate_user_images(predictor)

    summary = {
        "checkpoint": str(checkpoint),
        "backbone": "efficientnet_b0",
        "holdout": holdout_results,
        "user_images": user_results,
    }
    summary_path = checkpoint.parent / "eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nSummary saved to {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

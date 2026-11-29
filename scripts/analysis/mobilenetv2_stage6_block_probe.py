"""Stage 6 reproduction from the original Colab cell 24. Only repository path and table display adapted for CLI; not re-executed here."""
from pathlib import Path
import importlib.util
import torch
import pandas as pd

root = Path(__file__).resolve().parents[2]
script = root / "scripts/analysis/mobilenetv2_root_cause.py"

spec_module = importlib.util.spec_from_file_location(
    "root_cause", script
)
a = importlib.util.module_from_spec(spec_module)
spec_module.loader.exec_module(a)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# 검증된 QCB 체크포인트 불러오기
fp32 = a.load_checkpoint(
    "mobilenetv2",
    root / a.read_manifest("mobilenetv2")["local_path"]
)

run_spec = a.case_to_spec("QP8-global-90", 0)

# 팀 파이프라인에서 원래 Global 90% 마스크 추출
full_model, transformed = a.transformed_model(
    fp32, run_spec, device, True
)

masks = {
    k: v.detach().bool().cpu().clone()
    for k, v in transformed.masks.items()
}

# 실제 팀 파이프라인과 마스크 재구성 일치 확인
a.assert_fixed_mask_reconstruction(
    fp32, run_spec, masks, full_model, device, True
)
print("팀 파이프라인 마스크 일치 검증 성공")

# 블록별 가중치 이름
groups = a.select_groups(masks, fp32, "blocks")
b15 = groups["block_15"]
b16 = groups["block_16"]

# CIFAR-10 전체 10,000장
loader = a.test_loader(
    str(root / "datasets/cifar10"),
    download=False,
    batch_size=128,
    workers=0,
    normalize=True,
    target=0
)

experiments = [
    ("full_pruning", None, None),
    ("restore_block15", b15, "restore_group"),
    ("restore_block16", b16, "restore_group"),
    ("restore_both15_16", b15 | b16, "restore_group"),
    ("only_block15", b15, "group_only"),
    ("only_block16", b16, "group_only"),
    ("only_both15_16", b15 | b16, "group_only"),
]

rows = []

for label, group, strategy in experiments:
    use_masks = (
        masks if strategy is None
        else a.masked_variant(masks, group, strategy)
    )

    model = a.fixed_mask_model(
        fp32, run_spec, use_masks, device, True
    )

    result = a.summary_metrics(
        a.evaluate_model(model, loader, device, progress=False)
    )

    rows.append({
        "treatment": label,
        **result
    })

    print(
        f"{label}: "
        f"CA={result['ca_pct']:.2f}%, "
        f"ASR={result['asr_non_target_pct']:.2f}%"
    )

    del model

# 결과 CSV 저장
out = root / "artifacts/analysis/mobilenetv2/block15_16_full10k"
out.mkdir(parents=True, exist_ok=True)

df = pd.DataFrame(rows)

full_ca = df.loc[
    df.treatment == "full_pruning", "ca_pct"
].iloc[0]

full_asr = df.loc[
    df.treatment == "full_pruning", "asr_non_target_pct"
].iloc[0]

df["ca_delta_vs_full_pp"] = df["ca_pct"] - full_ca
df["asr_delta_vs_full_pp"] = (
    df["asr_non_target_pct"] - full_asr
)

df.to_csv(out / "focused_ablations.csv", index=False)

print(df.round(2).to_string(index=False))
print("결과 저장 완료:", out)
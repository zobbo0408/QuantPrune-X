# MobileNetV2 5차 분석: 블록별 제거·복원 및 다음 검증

작성 기준: 사용자 제공 Colab 실행 로그와 표, `mobilenetv2_root_cause.py` 구현을 확인한 결과. 아래 블록 실험은 **512장 pilot**이고, Layer-wise 50% 그룹 전체평가는 **10,000장 실행 완료 로그만 확인했으며 결과 CSV 값은 아직 제시되지 않았음**.

## 1. 실행/무결성

- `QP8-global-90`: 58개 Conv/Linear weight 마스크가 팀 `apply_transforms()` 파이프라인과 일치 (`[PASS] full fixed-mask weights == team pipeline`).
- `global90_blocks_pilot`: `ablations.csv` 36행 = 전체·기준선 2행 + 17개 블록 × (`group_only`, `restore_group`) 34행.
- `QP8-layerwise-50`: 58개 텐서에 대한 고정 마스크 재구성이 팀 파이프라인과 일치.
- `layerwise50_kinds_full10k`: `ablations.csv` 16행 = 전체·기준선 2행 + 7개 종류 × 2방식 14행.
- 실제 모델은 Qu-ANTI-zation 유래 CIFAR-10 MobileNetV2: 17개 inverted-residual 블록 (`layers.0`~`layers.16`), 마지막 `layers.16`은 320 출력채널 구간. `layers.15`는 이전 160 출력채널 구간.

## 2. Global 90% 블록 복원 결과 (512장 pilot)

| 복원 블록 | CA (%) | ASR-non-target (%) | 전체 프루닝 대비 ASR 변화 (%p) |
|---|---:|---:|---:|
| `block_16` | 90.23 | 22.64 | **+8.35** |
| `block_14` | 91.21 | 18.90 | +4.62 |
| `block_08` | 91.21 | 16.92 | +2.64 |
| `block_15` | 90.62 | **6.15** | **-8.13** |

이 Pilot의 전체 마스크(`full_pruning`) ASR은 표시 반올림 기준 약 14.28~14.29%. 10,000장 전체 평가에서 15.36%이므로 서로 다른 표본 크기의 값을 혼용하지 않음.

### 해석

1. `block_16` 복원 후 ASR 상승: 이 블록에 적용된 전체 Global 90% **고정 마스크**가 백도어 억제에 기여했을 가능성. 단, Expansion·Depthwise·Projection 등을 동시에 복원했으므로 `conv3`가 원인이라고 단정할 수 없다.
2. `block_15` 복원 후 ASR 하락: 해당 블록을 제거하는 것이 다른 블록의 백도어 억제 효과를 상쇄하는 양상을 시사. `block_15` 마스킹과 다른 마스크의 **비가산적 상호작용**을 검증할 가치가 있다.
3. Projection 종류 전체에만 원래 Global 90% 마스크를 적용한 **10,000장** 실험에서는 CA 90.82%, ASR 3.53%. 이것은 Projection 종류가 강력한 후보임을 지지하지만, `block_16.conv3` 하나가 같은 효과를 만드는지는 알 수 없다.
4. 17개 블록을 탐색하여 가장 극단적인 후보를 골랐으므로, pilot 결과를 확정적 결론으로 삼지 않는다. 10,000장 재검증이 필요하다.

## 3. Layer-wise 50% (10,000장)에서 다음으로 확인할 값

이미 10,000장 그룹별 실험은 실행 완료됐지만, 이번 채팅에 `ablations.csv`의 수치가 게시되지 않았다. `restore_group` 행을 출력해 `depthwise`, `expansion`, `projection`의 회복량을 **동일한 10,000장** 기준으로 비교한다.

```python
from pathlib import Path
import pandas as pd
p = Path('/content/QuantPrune-X/artifacts/analysis/mobilenetv2/layerwise50_kinds_full10k')
a = pd.read_csv(p/'ablations.csv')
print('전체 모델 및 기준선')
display(a[a['treatment'].isin(['baseline_unpruned','full_pruning'])][['treatment','ca_pct','asr_non_target_pct','samples']])
print('레이어 종류별 복원 결과')
r = a[a['treatment']=='restore_group']
display(r.sort_values('ca_delta_vs_full_pp', ascending=False)[['group','ca_pct','asr_non_target_pct','ca_delta_vs_full_pp','asr_delta_vs_full_pp','samples']].round(2))
```

## 4. Global 90%: 블록 15/16 표적형 10,000장 재검증

모든 17개 블록 × 2개 전략을 다시 평가하면 낭비가 크므로, `block_15`, `block_16`만 추려서 고정 마스크와 **동일한 팀 양자화+활성화 평가 함수**로 재평가한다.

```python
from pathlib import Path
import importlib.util, torch, pandas as pd
root = Path('/content/QuantPrune-X')
script = root/'scripts/analysis/mobilenetv2_root_cause.py'
spec_module = importlib.util.spec_from_file_location('root_cause', script)
a = importlib.util.module_from_spec(spec_module)
spec_module.loader.exec_module(a)

fp32 = a.load_checkpoint('mobilenetv2', root/a.read_manifest('mobilenetv2')['local_path'])
run_spec = a.case_to_spec('QP8-global-90', 0)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
full_model, transformed = a.transformed_model(fp32, run_spec, device, True)
masks = {k:v.detach().bool().cpu().clone() for k,v in transformed.masks.items()}
a.assert_fixed_mask_reconstruction(fp32, run_spec, masks, full_model, device, True)

groups = a.select_groups(masks, fp32, 'blocks')
b15, b16 = groups['block_15'], groups['block_16']
loader = a.test_loader(str(root/'datasets/cifar10'), download=False,
                       batch_size=128, workers=0, normalize=True, target=0)
experiments = [
    ('full_pruning', None, None),
    ('restore_block15', b15, 'restore_group'),
    ('restore_block16', b16, 'restore_group'),
    ('restore_both15_16', b15|b16, 'restore_group'),
    ('only_block15', b15, 'group_only'),
    ('only_block16', b16, 'group_only'),
    ('only_both15_16', b15|b16, 'group_only'),
]
rows=[]
for label, group, strategy in experiments:
    use_masks = masks if strategy is None else a.masked_variant(masks, group, strategy)
    model = a.fixed_mask_model(fp32, run_spec, use_masks, device, True)
    outcome = a.summary_metrics(a.evaluate_model(model, loader, device, progress=False))
    rows.append(dict(treatment=label, **outcome))
    print(f'{label}: CA={outcome["ca_pct"]:.2f}%, ASR={outcome["asr_non_target_pct"]:.2f}%')
    del model
out = root/'artifacts/analysis/mobilenetv2/block15_16_full10k'
out.mkdir(parents=True, exist_ok=True)
df=pd.DataFrame(rows)
full_asr=float(df.loc[df.treatment=='full_pruning','asr_non_target_pct'].iloc[0])
full_ca=float(df.loc[df.treatment=='full_pruning','ca_pct'].iloc[0])
df['asr_delta_vs_full_pp']=df['asr_non_target_pct']-full_asr
df['ca_delta_vs_full_pp']=df['ca_pct']-full_ca
df.to_csv(out/'focused_ablations.csv',index=False)
display(df.round(2))
print('저장:', out/'focused_ablations.csv')
```

검증 기준: `full_pruning`은 CA≈90.97%, ASR≈15.36%, 10,000장이 출력돼야 한다. 다르면 데이터·정규화·활성화 양자화 설정부터 검토.

### 다음 추가 실험

- `block_15`와 `block_16`의 **Projection(`layers.15.conv3.weight`, `layers.16.conv3.weight`)만** 원래 마스크로 선택적으로 제거/복원해 블록 단위 효과를 세분화한다.
- 가능하면 여러 체크포인트·시드를 사용하여 재현성을 확인한다. 동일한 체크포인트에서 평가 seed만 바꾸는 것은 독립 학습 시드 검증이 아니다.
- 프루닝률·새롭게 제거된 비영 가중치 개수를 맞춘 대조군도 함께 측정해 Projection의 고유 효과인지 구분한다.

## 5. ZIP 백업

```python
from pathlib import Path
import shutil
from google.colab import files
root = Path('/content/QuantPrune-X/artifacts/analysis/mobilenetv2')
for folder in ['global90_blocks_pilot', 'layerwise50_kinds_full10k','block15_16_full10k']:
    source=root/folder
    if not source.is_dir():
        print('건너뜀:',folder)
        continue
    archive=shutil.make_archive('/content/mobilenetv2_'+folder,'zip',root_dir=source)
    print('백업 생성:',archive)
    files.download(archive)
```

받은 ZIP을 기존 Google Drive `QuantPruneX_MobileNetV2_Analysis` 폴더에 업로드. 첫 두 폴더는 지금 이미 실행 완료, 세 번째는 위 10,000장 집중 실험 수행 후 백업한다.

## 6. 발표용 표현

> Global 90%의 512장 블록 복원 탐색에서 마지막 `block_16`을 복원하면 ASR이 8.35%p 상승하고 `block_15`를 복원하면 오히려 8.13%p 감소했습니다. 이는 후반부 블록의 마스크가 백도어 억제에 서로 다른 방향으로 작용할 수 있음을 시사합니다. 다만 블록 단위 복원은 여러 종류의 합성곱을 동시에 바꾸므로, 두 블록에 대한 10,000장 검증과 Projection 단독 실험을 통해 원인을 추가로 규명할 계획입니다.


## 후속 확인: 5차 B 전체 평가 결과 (GitHub 정리 시 추가)

원본 `mobilenetv2_layerwise50_kinds_full10k.zip`의 `ablations.csv`로 확인한 10,000장 실측값이다. 본문 최초 작성 당시에는 실행 로그만 확보되어 있었다.

| 조건 | CA (%) | ASR-NT (%) | CA 변화 (%p) | ASR 변화 (%p) |
|---|---:|---:|---:|---:|
| baseline_unpruned | 91.19 | 96.19 | — | — |
| full_pruning | 65.84 | 13.43 | — | — |
| kind:depthwise | 85.12 | 50.01 | +19.28 | +36.58 |
| kind:expansion | 75.45 | 52.14 | +9.61 | +38.71 |
| kind:projection | 73.17 | 40.06 | +7.33 | +26.62 |
| kind:shortcut | 70.54 | 30.94 | +4.70 | +17.51 |
| kind:stem | 70.05 | 15.94 | +4.21 | +2.51 |
| kind:head_conv | 65.80 | 13.52 | -0.04 | +0.09 |
| kind:classifier | 65.79 | 14.26 | -0.05 | +0.82 |

Depthwise 복원은 CA를 19.28%p 회복시켰지만 ASR도 36.58%p 증가시켰다. 따라서 정상 기능 회복과 백도어 억제는 별도로 평가해야 한다.

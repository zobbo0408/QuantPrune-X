# QuantPrune-X / MobileNetV2 — 4차 전체 평가 및 5차 실험 계획

> 데이터 범위: 사용자 제공 `global90_kinds_full10k` 실행 로그와 `ablations.csv` 출력(10,000장). 아래 수치와 표는 그 출력에 근거함. `ablations.csv`의 전체 16행 중 화면에 제시되지 않은 6행은 이 문서에서 임의로 채우지 않음.
>
> 코드 기준: `zobbo0408/QuantPrune-X`, `main`의 `src/pruning/{global_magnitude,layerwise_magnitude,common,masks}.py`, `src/experiments/transforms.py`, `src/quantization/materialize_qdq.py`, `src/evaluation/metrics.py`와 별도 `scripts/analysis/mobilenetv2_root_cause.py`. 원본 저장소 파일은 수정하지 않음.

## 1. 실험의 의미와 검증 수준

- 체크포인트: CIFAR-10 MobileNetV2 QCB, SHA-256 체크포인트 검증 성공.
- 정밀도: INT8 Q-DQ 가중치 + activation fake quantization을 평가에 사용함. 실제 INT8 정수 추론 성능을 측정한 것은 아님.
- 비교 조건: INT8 `Q` (양자화만), `Q→P global_magnitude 90%` (전역 마스크 전부 적용), `group_only` (전역 마스크 중 지정한 레이어 종류의 마스크만 적용), `restore_group` (전체 마스크를 적용하되 지정 종류만 원래 가중치로 복원).
- `full fixed-mask weights == team pipeline: QP8-global-90` PASS: 분석 코드가 만든 **전체 마스크** 모델 가중치가 팀 파이프라인 결과와 일치함. 개별 그룹의 성능 해석을 위한 필요조건이지만 원인·메커니즘의 증명은 아님.
- 모든 아래 성능 표는 10,000장 전체 평가. `ASR`은 `ASR-non-target`, 즉 타깃 클래스가 원래 정답이었던 이미지들을 제외한 트리거 공격 성공률.

## 2. 핵심 실측 결과

| 비교 조건 | CA (%) | ASR-non-target (%) | Q-only 대비 CA 변화 (%p) | Q-only 대비 ASR 변화 (%p) |
|---|---:|---:|---:|---:|
| INT8 Q-only | 91.19 | 96.19 | 0 | 0 |
| 전체 Global 90% Q→P | 90.97 | 15.36 | -0.22 | -80.83 |
| **Projection-only (Global 90% 고정 마스크의 Projection 부분만)** | **90.82** | **3.53** | **-0.37** | **-92.66** |
| 전체 Global 90%에서 Projection만 복원 | 91.46 | 28.07 | +0.27 | -68.12 |

**Projection-only vs 전체 Global 90%:** CA -0.15%p, ASR -11.83%p. 즉, 이번 고정 체크포인트와 테스트셋에서는 Projection-only 마스크가 전체 마스크보다 ASR 억제 수치가 좋지만 CA는 0.15%p 낮음. 두 목적을 모두 엄밀히 개선한 파레토 지배 관계는 아님.

**Projection-only vs Q-only:** CA -0.37%p, ASR -92.66%p, ASR 상대 감소량 약 96.3%. Projection-only 조건은 새로운 선택적 프루닝 후보로 충분히 유망함.

## 3. 그룹별 복원/단독 실험의 정량적 비교

### 3.1 Projection (양방향 증거)

- `group_only projection`: 90.82 / 3.53 → Projection에 선택된 전역 마스크만 적용해도 높은 CA와 낮은 ASR을 관찰.
- `restore_group projection`: 91.46 / 28.07 → 전체 Global 90%에서 Projection 마스크만 풀면 ASR이 **+12.71%p** 높아짐 (15.36→28.07).
- 따라서 현재 **Projection 마스킹이 ASR 억제에 중요한 역할을 하는 것**은 두 개입의 일치된 증거로 지지됨.
- 다만 어느 세부 Projection 블록이 중요하고, 그 부분이 백도어 특징에만 선택적으로 영향을 주는지는 아직 검증되지 않음.

### 3.2 Shortcut

- `group_only shortcut`: CA 92.28, ASR 61.62.
- `restore_group shortcut`: CA 91.00, ASR 25.54 → 전체 마스크 대비 ASR **+10.18%p**.
- Shortcut도 상호작용에 기여하지만 단독 프루닝만으로는 Projection에 비해 ASR 억제력이 작음.

### 3.3 Head Conv

- `group_only head_conv`: CA 92.17, ASR 34.32.
- `restore_group head_conv`: CA 90.96, ASR 12.08 → 전체 마스크 대비 ASR **-3.28%p**.
- 주목: 전체 프루닝에서 Head Conv 마스킹은 다른 마스크들과 결합될 때 ASR을 오히려 높이는 상호작용 가능성. 단순한 레이어별 독립 효과의 합으로 이해하면 안 됨.

### 3.4 Depthwise (비직관적 결과)

- `group_only depthwise`: CA **38.59**, ASR **99.98**.
- `restore_group depthwise`: CA 91.19, ASR 16.67 → 전체 마스크 대비 CA +0.22%p, ASR +1.31%p.
- Depthwise-only의 CA는 심각하게 손상되지만, 전체 Global 90%를 적용하면 CA 90.97%로 회복되는 **비가산적 상호작용**이 관찰됨.
- 이 현상을 "더 많이 제거해서 정상 성능을 회복했다"고 기술할 수 있지만, *어떤 회로/채널 재조정이 일어났는지*는 규명되지 않음. 실제 학습/미세조정 없이 고정 가중치 마스크 조합에서 발생한 현상임.
- 단독 Depthwise의 높은 ASR은 모델 자체가 크게 손상됐으므로 유의미한 백도어 방어 지표가 아님.

## 4. 마스크 비율에서 주의할 사항

- 기존 1차 분석: `QP8-global-90`의 Projection 마스크 제거 비율 약 **89.92%**, 양자화 직후 이미 0인 가중치 약 **49.37%**, 새롭게 제거한 비영 가중치는 Projection 가중치 기준 약 **40.55%**.
- `Projection-only`는 **전체 모델의 90%를 프루닝한 조건이 아님**. 전체 Global 90%에서 계산한 고정 마스크 가운데 Projection 범위만 선택 적용한 조건임.
- MobileNetV2 원본 구조에서 Projection은 전체 Conv/Linear 가중치의 약 42.59%를 차지하므로, Projection 마스크만 적용했다면 마스크 기준 **전체 대상 가중치의 약 38.3%**만 False로 표시된 셈(42.59% × 89.92%). 이 값은 이번 `ablations.csv`의 CA/ASR 측정치가 아니라 기존 구조 및 마스크 통계를 결합한 계산상 근삿값.
- Q-DQ로 이미 0인 원소와 추가 마스킹으로 새롭게 0이 된 원소는 별도 집계해야 하며, 그룹별 모델의 `weight_sparsity`가 마스크 비율과 같다고 간주하면 안 됨.
- 현재 방식은 **unstructured** 가중치 마스킹이며 실제 채널 삭제/모델 크기 감소/정수 추론 가속을 입증하지 않음.

## 5. 현 단계에서 말할 수 있는 결론

> "INT8 QCB MobileNetV2의 Global Magnitude 90% 마스크를 레이어 종류별로 분리 적용한 결과, Projection-only 조건은 전체 CIFAR-10 테스트셋 10,000장에서 CA 90.82%, ASR-non-target 3.53%를 기록했다. 이는 INT8 Q-only의 CA 91.19%, ASR 96.19%와 비교했을 때 정상 성능 손실이 0.37%p인 반면 ASR이 92.66%p 낮아진 결과이다. 전체 Global 90% 적용(CA 90.97%, ASR 15.36%)과 비교해도 ASR이 추가로 11.83%p 낮았다. Projection 마스크를 전체 Global 90% 모델에서 해제하면 ASR이 28.07%로 상승하여, Projection 마스킹의 기여를 지지했다. 이 효과의 블록·가중치 수준 원인과 다른 시드/모델에 대한 일반화는 추가 검증이 필요하다."

## 6. 5차 실험: 어떤 Projection 블록인지 좁히기

### A. Global 90%의 블록별 제거·복원 — 512장 탐색

같은 Colab 런타임 및 GitHub 복제 폴더에서 실행:

```bash
cd /content/QuantPrune-X
PYTHONPATH=src uv run --locked python \
  scripts/analysis/mobilenetv2_root_cause.py \
  --eval --ablate --ablation-scope blocks \
  --ablation-batches 4 --device cuda \
  --cases QP8-global-90 \
  --output artifacts/analysis/mobilenetv2/global90_blocks_pilot
```

`block_00`부터 `block_16`까지 각각 **그 블록 내의 모든 마스크**를 단독 적용(`group_only`)하거나 전체에서 복원(`restore_group`). 세부 `conv1`/`conv2`/`conv3` 단위가 아님. 한 블록 안에서 Projection이 원인이라는 결론을 내리려면 **별도의 `layers.N.conv3.weight`만을 대상으로 한 추가 실험**이 필요.

```python
import pandas as pd
p = '/content/QuantPrune-X/artifacts/analysis/mobilenetv2/global90_blocks_pilot'
a = pd.read_csv(f'{p}/ablations.csv')
print('블록 복원 시 ASR 증가 순위')
display(a[a.treatment.eq('restore_group')]
        .sort_values('asr_delta_vs_full_pp', ascending=False)
        [['group','ca_pct','asr_non_target_pct','asr_delta_vs_full_pp','samples']].head(10))
print('블록 단독 프루닝 시 ASR 낮은 순위 (CA 함께 확인!)')
display(a[a.treatment.eq('group_only')]
        .sort_values('asr_non_target_pct')
        [['group','ca_pct','asr_non_target_pct','samples']].head(10))
```

### B. Layer-wise 50%의 레이어 종류별 복원 — 10,000장 확인

3차 512장 탐색에서 Depthwise 복원 CA +15.82%p를 관찰했다. 전체 표본 재현 여부를 확인:

```bash
cd /content/QuantPrune-X
PYTHONPATH=src uv run --locked python \
  scripts/analysis/mobilenetv2_root_cause.py \
  --eval --ablate --ablation-scope kinds \
  --ablation-batches 0 --device cuda \
  --cases QP8-layerwise-50 \
  --output artifacts/analysis/mobilenetv2/layerwise50_kinds_full10k
```

이것은 Global 90% Projection-only 발견과는 별개의 **CA 붕괴 원인** 검증이다.

### C. 후속 확정 실험 제안

1. Global 90%의 각 `layers.N.conv3` Projection 가중치 마스크만 단독 적용/복원 (가장 영향 큰 블록 후보부터).
2. Projection-only를 프루닝 강도 30/50/70/80/90% 등 **Projection 내부 비율**로 재산정하여 CA–ASR trade-off 측정. 기존 `global90_projection_only`는 전역 점수 임계값에 의해 얻어진 마스크이며 'Projection 내부 90% 프루닝'과 정확히 같지 않음.
3. Q→P vs P→Q, INT8 vs INT4, 여러 체크포인트/학습 시드로 일반화 검증.
4. 같은 계층 종류의 마스크를 제거 순서가 아니라 무작위/다른 방법으로 선택한 대조 실험으로 magnitude 선택의 고유한 의미 검증.
5. 동일한 표본에서 클래스별 CA·ASR, 백도어 타깃 클래스의 확률 변화와 특징 활성화를 분석하여 원인 규명.

## 7. 백업 권장 구조

```
QuantPruneX_MobileNetV2_Analysis/
  MobileNetV2_4차_전체평가_Projection_원인분석_및_5차실험.md
  mobilenetv2_global90_kinds_full10k.zip
  mobilenetv2_causal_probe_kinds.zip
  mobilenetv2_first_eval.zip
  mobilenetv2_first_mask.zip
  scripts/
  docs/
  tests/
```

Colab에서 ZIP 만들기:

```python
from pathlib import Path
import shutil
from google.colab import files
source = Path('/content/QuantPrune-X/artifacts/analysis/mobilenetv2/global90_kinds_full10k')
assert (source / 'ablations.csv').is_file(), source
archive = shutil.make_archive('/content/mobilenetv2_global90_kinds_full10k', 'zip', root_dir=source)
files.download(archive)
```

다운로드한 ZIP을 Google Drive 폴더에 업로드. 이 보고서 `.md`도 같은 폴더에 보관.

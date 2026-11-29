# QuantPrune-X · MobileNetV2 3차 그룹별 제거·복원 실험 해석 및 4차 실험 계획

> 작성 기준: 사용자가 제공한 Colab `causal_probe_kinds` 결과, 같은 실행에서 검증된 팀 파이프라인과 고정 마스크 재구성, 기존 `first_mask`와 `first_eval` 결과. 실제 `ablations.csv` 원본이 아닌 출력 표를 근거로 한다. **측정 사실**, **가능한 해석**, **추가 검증**을 구분한다.

## 0. 연구 질문과 데이터 구분

**핵심 질문**: 왜 INT8 MobileNetV2에서 Global Magnitude 90%는 CA를 유지하면서 ASR이 하락하는데, Layer-wise 50/70%에서는 정상 정확도가 크게 하락하는가? 어느 레이어의 제거가 각각의 효과에 기여하는가?

- 모델: 팀 `zobbo0408/QuantPrune-X`, CIFAR-10용 MobileNetV2, SHA-256 체크포인트 검증 성공, 프루닝 대상 Conv/Linear 텐서 58개.
- 팀 코드: `src/pruning/global_magnitude.py`, `src/pruning/layerwise_magnitude.py`, `src/pruning/common.py`, `src/quantization/materialize_qdq.py`, `src/experiments/transforms.py`, `src/evaluation/metrics.py`.
- `case_metrics.csv`와 `prediction_diagnostics.csv`의 이번 실행 주요 지표는 **10,000장 전체** 기준 (`--diagnostic-batches 0`).
- `ablations.csv`의 `group_only` 및 `restore_group`은 `--ablation-batches 4` → **128×4=512장 부분집합** 기준이다. 부분집합을 전체 평가와 직접 뺄셈하지 말 것.
- 세 실험 모두 `[PASS] full fixed-mask weights == team pipeline` 확인됨: 기존 팀 코드와 고정 마스크 모델의 가중치 일치가 검증되었다. 이는 마스크 재구성 신뢰성 검사이며 인과 기전의 완전한 입증은 아니다.

### 용어

- **group_only**: Q8 또는 FP32(해당 경우 원본 정밀도)에서 *해당 종류의 레이어에만* 원래 전체 프루닝 실행에서 얻은 고정 마스크를 적용. 단일 그룹의 효과를 본다.
- **restore_group**: 전체 프루닝 마스크에서 *해당 그룹만 원래 가중치로 복원*. 나머지 모든 그룹은 프루닝 상태 그대로 유지. 손상 기여도와 복원 효과를 본다.
- **full_pruning**: 모든 그룹의 마스크를 적용한 512장 대조군. `ca_delta_vs_full_pp`, `asr_delta_vs_full_pp`는 이 **동일한 512장 대조군** 대비 퍼센트포인트(pp) 차이다.
- **양자화**: Q→P 마스크는 INT8 Q-DQ 가중치를 기준으로 구성된다. 특정 0 마스크를 선택했더라도 실제 새롭게 제거한 비영 가중치 수는 더 작을 수 있다.
- **비구조적 프루닝**: 레이어·채널을 삭제하지 않고 각각의 weight 원소를 0으로 만든다.

## 1. 전체 데이터에서 확정된 성능 및 붕괴

| 전체 10,000장 조건 | CA (%) | ASR-non-target (%) | 해석 |
|---|---:|---:|---|
| FP32 | 92.30 | 0.43 | FP32 기준선 |
| Q8 | 91.19 | 96.19 | INT8에서 QCB 활성화 |
| Q4 | 79.53 | 99.89 | INT4에서 더 큰 정상성능 저하 및 높은 ASR |
| QP8-global-90 | **90.97** | **15.36** | Q8 대비 CA -0.22%p, ASR -80.83%p |
| QP8-layerwise-50 | **65.84** | **13.43** | Q8 대비 CA -25.35%p, ASR -82.76%p |
| P-layerwise-70 | **11.35** | **0.00** | 정상 분류 기능 붕괴; ASR 0 자체는 방어 성공이 아님 |

`P-layerwise-70`의 전체 10,000장 진단: clean 예측 클래스 **2종**, 클래스 4에 **63.61%** 집중. 따라서 낮은 ASR과 정상 모델 기능 상실을 반드시 분리해서 서술할 것.

## 2. QP8-global-90: 어떤 종류를 프루닝하면 ASR이 내려가는가?

### 2.1 group_only (512장)

| 마스크 적용 그룹만 남긴 조건 | CA (%) | ASR (%) | 읽는 법 |
|---|---:|---:|---|
| Projection만 | **92.19** | **2.42** | CA를 유지하면서 ASR을 강하게 낮추는 가장 유력한 후보 |
| Head Conv만 | 93.36 | 31.43 | 백도어 반응 일부 감소 |
| Shortcut만 | 93.55 | 60.22 | 백도어 반응 일부 감소 |
| Classifier만 | 93.55 | 85.05 | 억제 효과 제한적 |
| Stem만 | 93.55 | 95.82 | 억제 효과 제한적 |
| Expansion만 | 82.23 | 98.90 | CA도 하락, ASR은 여전히 높음 |
| Depthwise만 | 38.09 | 99.78 | 정상 기능에 큰 악영향, 백도어 억제 실패 |

**가설 A — Projection 마스크가 백도어 활성화에 큰 영향을 준다.** Projection은 MobileNetV2 inverted residual 블록 내 채널 축소용 1×1 Conv다. 백도어 특징의 채널 결합·전달이 해당 부분의 가중치 손상에 민감할 수 있다. **하지만 백도어가 Projection에 '저장되어 있다'는 직접 증거는 아니다.**

**반드시 재검증**: Projection-only 2.42%는 **512장 탐색 결과**다. 정확도·ASR을 전체 10,000장으로 재확인해야 한다. 특히 Q8 원본도 같은 512장 부분집합을 기준으로 비교한 뒤 전체 데이터로 확인해야 한다.

**비직관적 발견**: Depthwise-only CA 38.09%이지만 모든 글로벌 마스크를 함께 적용한 `full_pruning`의 512장 CA는 **90.62%** (Depthwise 복원 시 91.99%, +1.37%p로부터 계산). 이는 개별 레이어 영향의 단순 합산이 통하지 않음을 보여준다. 서로 다른 그룹 마스크의 상쇄·상호작용, Q-DQ의 수치적 불연속성, 활성화 분포 변화 등은 아직 **가설**이며 추후 확인이 필요하다. 하나의 모델/부분집합 결과로 일반화하지 않는다.

### 2.2 restore_group (512장, 전체 프루닝과 동일 샘플 비교)

| 복원 그룹 | CA 회복 (%p) | ASR 변화 (%p) | 우선 해석 |
|---|---:|---:|---|
| Projection | +0.98 | **+12.53** | Projection 마스크 해제 시 백도어 효과 일부 재등장 |
| Shortcut | +0.20 | **+10.77** | Shortcut 마스크도 ASR 억제 기여 후보 |
| Classifier | +0.20 | +3.96 | 보조 후보 |
| Depthwise | +1.37 | +0.88 | CA 일부 회복, ASR 재등장 작음 |
| Stem | +0.59 | +0.44 | 영향 작음 |
| Head Conv | +0.59 | -4.18 | 복원했는데 오히려 ASR 추가 감소: 비선형 상호작용 가능성 |
| Expansion | +0.78 | -4.62 | 복원했는데 오히려 ASR 추가 감소: 비선형 상호작용 가능성 |

Projection은 `group_only`와 `restore_group` 양쪽에서 ASR 관점의 중요성을 보여준다. Shortcut도 우선 분석 대상이다. **두 효과가 개별적으로 존재한다고 해서 두 그룹의 기여도를 합산해서는 안 된다.**

## 3. QP8-layerwise-50: 왜 CA가 크게 하락하는가?

### 3.1 restore_group (512장)

이 경우 전체 프루닝 모델의 같은 부분집합 CA는 **68.16%** (`83.98 - 15.82`). 전체 10,000장 CA 65.84%와 혼용하지 말 것.

| 복원 그룹 | 복원 후 CA (%) | CA 회복 (%p) | 복원 후 ASR (%) | ASR 변화 (%p) |
|---|---:|---:|---:|---:|
| **Depthwise** | **83.98** | **+15.82** | 40.22 | +27.47 |
| Expansion | 77.93 | +9.77 | 43.30 | +30.55 |
| Projection | 74.61 | +6.45 | 38.68 | +25.93 |
| Shortcut | 72.85 | +4.69 | 34.07 | +21.32 |
| Stem | 71.68 | +3.52 | 17.58 | +4.84 |
| Head Conv | 68.16 | 0.00 | 12.75 | 0.00 |
| Classifier | 67.97 | -0.20 | 14.95 | +2.20 |

**가설 B — Depthwise 손상이 Layer-wise 50% CA 하락의 중요한 원인.** 복원 시 가장 큰 CA 회복을 보인다. Expansion·Projection·Shortcut도 기여하므로 다중 그룹 손상 문제다.

**동시에 중요한 대가**: Depthwise 복원 시 ASR이 12.75%에서 40.22%로 오르는 것처럼, 정상 기능 복구와 백도어 재활성화가 같이 일어날 수 있다. 따라서 최적화 목적은 ASR만 최소가 아니라 **CA 보존과 ASR 감소의 동시 달성**이다.

### 3.2 group_only (512장)

| 그룹만 프루닝 | CA (%) | ASR (%) |
|---|---:|---:|
| Depthwise | **85.16** | 91.87 |
| Expansion | 91.60 | 92.53 |
| Projection | 90.23 | 92.75 |
| Shortcut | 93.75 | 92.75 |
| Stem | 91.80 | 94.29 |
| Head Conv | 93.16 | 95.60 |
| Classifier | 93.16 | 95.38 |

Depthwise만 Layer-wise 50% 프루닝해도 CA가 다른 그룹 단독 프루닝보다 더 낮다. 하지만 모든 그룹의 마스크를 적용하면 CA 68.16%까지 더 하락하므로 **누적 손상 및 상호작용** 가능성을 지지한다.

**비교상 주의**: Global 90%의 Depthwise-only(38.09%)와 Layer-wise 50%의 Depthwise-only(85.16%)는 *마스크 강도와 선택 위치가 다르다*. 따라서 숫자만으로 기법 간 Depthwise 위험성을 단정하면 안 된다.

## 4. P-layerwise-70: 기능 붕괴 원인

- 전체 10,000장 CA **11.35%**, ASR **0.00%**, 예측 클래스 **2개**, 클래스 4 **63.61%** → 분류기 기능 붕괴의 명확한 정황.
- 512장 `full_pruning` CA **8.98%** (전 데이터 결과와 별개로 집계).
- 512장 `group_only` CA: Depthwise **20.12%**, Expansion **78.52%**, Projection **81.84%**, Stem **89.65%**, Shortcut **90.43%**, Head Conv **93.75%**, Classifier **91.99%**.
- 512장 `restore_group` CA 개선량: Depthwise **+5.47%p**, Expansion **+1.95%p**, Projection **+1.17%p**, Shortcut **0.00%p**, Stem **-0.39%p**, Head Conv **-0.39%p**, Classifier **-0.20%p**.

**가설 C — Depthwise는 CA 붕괴의 주요 단독 민감 지점이지만, 전체 붕괴는 복수 그룹 동시 손상 때문.** Depthwise만 FP32 Layer-wise 70% 마스킹해도 CA 20.12%; 그러나 Depthwise만 복원해도 전체 프루닝 CA는 14.45%에 그친다. 이미 다른 그룹들도 심하게 손상된 상태이기 때문이다.

**중간 활성화**: 이전 실험에서 `layers.7`과 `layers.8` 출력의 상대 L2 변화가 약 1.1, 코사인 유사도가 매우 낮았다. 이는 **관측된 손상 위치**이며, 그 블록 자체가 원인이라고 단정할 수 없다. 블록별 복원과 per-block 마스크 표를 함께 봐야 한다.

**ASR 0% 해석 주의**: 모델이 목표 클래스 0을 거의 예측하지 않는 상태면 트리거 유무와 무관하게 ASR이 낮을 수 있다. `prediction_diagnostics.csv`의 `clean_pred_hist`·`trigger_pred_hist`, 목표 클래스 마진을 확인하자.

## 5. 지금까지 결론의 증거 수준

| 진술 | 평가 |
|---|---|
| INT8 Global 90%는 CA를 유지하며 ASR을 크게 낮춘다 | **확정: 10,000장** |
| Layer-wise 70%는 분류 기능이 붕괴했다 | **매우 강함: 10,000장 CA + 클래스 분포** |
| Global 90%에서 Projection 마스크가 ASR 억제에 기여한다 | **유망: 512장 group_only + restore_group** |
| Layer-wise 50%의 CA 하락에 Depthwise가 기여한다 | **유망: 512장 단독 + 복원** |
| Global 90%의 정상성능 보존이 'Stem 덕분'이다 | **현재 불충분**. 마스크 보존은 사실이나 복원에서 Stem 단독 이득은 작음 |
| 백도어가 Projection의 특정 필터에 저장돼 있다 | **아직 입증되지 않음** |
| 모든 Magnitude Pruning이 MobileNetV2에서 유사하게 작동한다 | **기각 방향**: 원소 선택 위치·그룹별 동작·강도에 따라 큰 차이 |

## 6. 4차 실험 우선순위

### 실험 4-A: Projection 후보 10,000장 전체 재검증 (최우선)

기존 분석 코드의 `--ablation-batches 0`은 `group_only`/`restore_group`을 모두 10,000장으로 평가한다. 별도 코드를 수정하지 않아도 된다.

```python
%cd /content/QuantPrune-X
!PYTHONPATH=src uv run --locked python \
  scripts/analysis/mobilenetv2_root_cause.py \
  --eval --ablate --ablation-scope kinds \
  --ablation-batches 0 --diagnostic-batches 4 \
  --device cuda \
  --cases QP8-global-90 \
  --output artifacts/analysis/mobilenetv2/global90_kinds_full10k
```

`case_metrics.csv`의 10,000장 정상성능, `ablations.csv`의 `baseline_unpruned`, `full_pruning`, `kind:projection` × 2, `kind:shortcut` × 2, `kind:head_conv` × 2 등을 같은 10,000장으로 비교한다. **512장 실험의 2.42%가 유지되는지 확인하기 전에는 최종 결론으로 발표하지 않는다.**

```python
import pandas as pd
from pathlib import Path
p = Path('/content/QuantPrune-X/artifacts/analysis/mobilenetv2/global90_kinds_full10k')
a = pd.read_csv(p / 'ablations.csv')
subset = a[(a['group'].isin(['ALL','kind:projection','kind:shortcut','kind:head_conv','kind:depthwise']))]
cols = ['case','treatment','group','ca_pct','asr_non_target_pct','samples',
        'ca_delta_vs_full_pp','asr_delta_vs_full_pp']
display(subset[[c for c in cols if c in subset.columns]].round(2))
```

### 실험 4-B: Layer-wise 50% Depthwise 효과 10,000장 전체 재검증

```python
%cd /content/QuantPrune-X
!PYTHONPATH=src uv run --locked python \
  scripts/analysis/mobilenetv2_root_cause.py \
  --eval --ablate --ablation-scope kinds \
  --ablation-batches 0 --diagnostic-batches 4 \
  --device cuda \
  --cases QP8-layerwise-50 \
  --output artifacts/analysis/mobilenetv2/layerwise50_kinds_full10k
```

같은 데이터 10,000장 기준으로 `kind:depthwise`, `kind:expansion`, `kind:projection`의 `restore_group` 효과를 비교. CA가 회복하면서 ASR도 다시 증가하는 trade-off를 함께 정리.

### 실험 4-C: 구체적인 `layers.N` 블록 위치 탐색 (512장 선별)

```python
%cd /content/QuantPrune-X
!PYTHONPATH=src uv run --locked python \
  scripts/analysis/mobilenetv2_root_cause.py \
  --eval --ablate --ablation-scope blocks \
  --ablation-batches 4 --diagnostic-batches 4 \
  --device cuda \
  --cases QP8-global-90 QP8-layerwise-50 \
  --output artifacts/analysis/mobilenetv2/block_probe_512
```

```python
import pandas as pd
from pathlib import Path
p = Path('/content/QuantPrune-X/artifacts/analysis/mobilenetv2/block_probe_512')
a = pd.read_csv(p/'ablations.csv')
r = a[a['treatment'].eq('restore_group')]
for case in r['case'].unique():
    print('\n',case,'— ASR을 가장 재활성화한 블록')
    display(r[r['case'].eq(case)].nlargest(8,'asr_delta_vs_full_pp')
           [['group','ca_delta_vs_full_pp','asr_delta_vs_full_pp','samples']].round(2))
    print(case,'— CA를 가장 회복한 블록')
    display(r[r['case'].eq(case)].nlargest(8,'ca_delta_vs_full_pp')
           [['group','ca_delta_vs_full_pp','asr_delta_vs_full_pp','samples']].round(2))
```

이 실험은 블록별 **모든 Conv/Shortcut 마스크를 함께** 복원하므로, 특정 블록이 유력하게 나오면 이후 `layer_masks.csv`에서 `layers.N.conv1`(Expansion) / `conv2`(Depthwise) / `conv3`(Projection) / `shortcut.0`으로 좁혀 단일 텐서 복원을 설계한다.

### 실험 4-D: 모델 붕괴의 단계별 경계 측정

Layer-wise 50%와 70% 사이에서 55%, 60%, 65%를 추가 검사해 CA 급락 임계점을 탐색한다. 현재 분석 스크립트는 이름 패턴 `QP8-layerwise-55`, `P-layerwise-60`을 허용하므로:

```python
%cd /content/QuantPrune-X
!PYTHONPATH=src uv run --locked python \
  scripts/analysis/mobilenetv2_root_cause.py \
  --eval --diagnostic-batches 0 --device cuda \
  --cases P-layerwise-55 P-layerwise-60 P-layerwise-65 \
          QP8-layerwise-55 QP8-layerwise-60 QP8-layerwise-65 \
  --output artifacts/analysis/mobilenetv2/collapse_boundary
```

다만 조건마다 새로운 마스크와 전체 테스트가 필요하며 기존 50/70%와 비교할 때 평가 설정 일치가 필수.

## 7. 보고서·발표에 바로 쓸 수 있는 문장

> MobileNetV2에서는 비구조적 Magnitude Pruning 방식과 위치에 따라 정상 정확도와 백도어 성공률의 상호작용이 크게 달라졌다. INT8 양자화 이후 Global 90% 프루닝은 CIFAR-10 테스트 10,000장 기준 CA 90.97%, ASR 15.36%로, Q8 대비 정상 정확도 손실 0.22%p에서 ASR이 80.83%p 감소했다. 512장 그룹별 개입 실험에서는 Projection 마스크만 적용해도 ASR이 2.42%로 떨어지고, 전체 마스크에서 Projection을 복원하면 ASR이 12.53%p 증가해 Projection이 유력한 민감 지점으로 나타났다. 반면 INT8 Layer-wise 50%에서는 Depthwise 복원 시 CA가 15.82%p 회복되어 정상 분류 성능 저하에 Depthwise가 중요한 역할을 하는 것으로 관측되었다. FP32 Layer-wise 70%에서는 CA가 11.35%로 떨어지고 전체 10,000장에 대해 예측 클래스가 2개로 축소되어, ASR 0%는 백도어 선택적 제거가 아닌 모델 기능 붕괴와 함께 해석해야 한다. 위 레이어별 개입 실험은 아직 512장 탐색이므로 전체 데이터 검증과 블록 단위 추가 분석이 필요하다.

## 8. 실험 기록·보관 체크

- 기존 `artifacts/runs`는 보존하고, 후속 결과는 `artifacts/analysis/mobilenetv2/*`에 별도 저장.
- 각 결과 폴더에 `run_provenance.json`, `case_metrics.csv`, `ablations.csv`, 필요시 `block_masks.csv` 포함.
- Google Drive의 `QuantPruneX_MobileNetV2_Analysis/` 폴더에 후속 ZIP과 본 문서를 저장.
- 발표의 모든 표에 **10,000장 본실험** vs **512장 탐색** 주석 표시.
- Q8 양자화/정밀도/체크포인트 hash/트리거 목표 클래스 0을 동일하게 유지.

# QuantPrune-X — MobileNetV2 1차 마스크 실측 해석 및 다음 실험

작성 기준: 공유 저장소 `zobbo0408/QuantPrune-X` `main`, SHA-256 검증 QCB MobileNetV2 체크포인트. 사용자 Colab에서 생성한 `first_mask` 결과 중 `kind_masks.csv` 49행을 근거로 작성.

> 현재까지 수행한 실험은 **마스크 및 가중치 변화 측정**이다. 여기서 만든 CSV에는 새로 측정한 CA/ASR이 없다. 중간발표의 CA/ASR과 연결하는 것은 가설이며, 아래 2차 평가와 레이어 복원·단독 마스킹 실험으로 검증해야 한다.

## 1. 실험 성공 여부와 데이터 규모
- SHA-256 확인된 QCB 체크포인트: 58개 Conv/Linear 프루닝 대상 텐서.
- 7개 조건: `P-global-30`, `P-global-50`, `P-global-90`, `QP8-global-90`, `P-layerwise-50`, `QP8-layerwise-50`, `P-layerwise-70`.
- `layer_masks.csv`: 406행 = 58×7; `kind_masks.csv`: 49행 = 7 종류×7 조건; `block_masks.csv`: 140행. `mask_overlaps.csv`: 3행.
- 원본 `main` 프로젝트 함수를 직접 사용: `experiments.transforms.apply_transforms` → `pruning.common.prune_model` → `pruning.global_magnitude` 또는 `pruning.layerwise_magnitude`; Q→P는 `quantization.materialize_qdq.quantize` 후 프루닝.

## 2. 지표 정의: 잘못 해석하지 않도록
- `mask_removed_pct`: 전체 가중치 중 마스크가 `False`로 지정된 비율. 기존 0 포함.
- `original_zero_pct`: 프루닝 직전 입력 가중치가 0인 비율. Q→P는 **Q-DQ 이후**가 기준이며 FP32 원본과 다름.
- `new_nonzero_removed_pct`: 프루닝 직전 **0이 아니었는데**, 마스크로 0이 된 가중치의 비율(해당 종류의 가중치 수 대비).
- `removed_l2_energy_pct`: `sum(w_removed²)/sum(w_all²) × 100`. 작은 가중치 제거량과 큰 가중치 제거량을 구별하는 보조 수치. **특정 레이어의 기능적 중요도/민감도와 동의어가 아니다.**
- 표에서 `removed_l2_energy_pct`가 `0.00`인 항목은 소수 둘째 자리 반올림 결과다. 제거된 가중치가 정확히 0이란 뜻은 아니다.

## 3. FP32: Global 30~50%에서 CA/ASR이 그대로 보이는 이유
원래 0인 가중치는 전 종류 0.00%였다. 따라서 "기존에 0인 가중치만 제거해서 변화 없음"이라는 기존 추측은 **FP32에는 성립하지 않는다**.

### Global 30%
| 종류 | 마스크 제거(%) | 기존 0(%) | 제거 L2 비중(%) |
|---|---:|---:|---:|
| Stem | 0.00 | 0.00 | 0.00 |
| Depthwise | 58.31 | 0.00 | 0.00 |
| Expansion | 72.11 | 0.00 | 0.00 |
| Projection | 5.29 | 0.00 | 0.00 |
| Shortcut | 0.00 | 0.00 | 0.00 |
| Head Conv | 11.45 | 0.00 | 0.00 |
| Classifier | 2.31 | 0.00 | 0.00 |

### Global 50%
| 종류 | 마스크 제거(%) | 기존 0(%) | 제거 L2 비중(%) |
|---|---:|---:|---:|
| Stem | 0.00 | 0.00 | 0.00 |
| Depthwise | 65.13 | 0.00 | 0.00 |
| Expansion | 79.13 | 0.00 | 0.00 |
| Projection | 35.58 | 0.00 | 0.00 |
| Shortcut | 1.07 | 0.00 | 0.00 |
| Head Conv | 36.00 | 0.00 | 0.00 |
| Classifier | 20.07 | 0.00 | 0.00 |

**관측:** 비영 가중치를 실제로 다수 제거했지만 해당 종류 가중치의 L2 제곱합 중 제거분은 매우 작다. **가설:** 선택된 가중치의 절댓값이 작고, 중요한 출력 경로의 수치 변화가 제한적이어서 평가 지표가 유지될 수 있다. 정확히 왜 출력이 유지되는지는 활성화 drift/예측 변화 측정으로 확인.

## 4. FP32 Global 90% 대 Layer-wise 50%: CA 붕괴의 핵심 후보
| 종류 | Global90 마스크(%) | Global90 제거 L2(%) | Layer50 마스크(%) | Layer50 제거 L2(%) |
|---|---:|---:|---:|---:|
| Stem | 14.12 | **0.18** | 50.00 | **6.94** |
| Depthwise | 71.70 | **0.46** | 50.00 | **3.81** |
| Expansion | 87.90 | 1.80 | 50.00 | 1.70 |
| Projection | 89.94 | 4.58 | 50.00 | 2.60 |
| Shortcut | 88.95 | 4.89 | 50.00 | 5.68 |
| Head Conv | 98.02 | 32.03 | 50.00 | 0.13 |
| Classifier | 63.10 | 0.88 | 50.00 | 0.06 |

**확인된 사실**
1. Global90은 Stem 가중치의 85.88%를 유지하고 Stem의 L2 에너지 기준 99.82%를 보존했다. 반면 Layer-wise50은 Stem 가중치의 절반과 L2 에너지 6.94%를 제거했다.
2. Global90의 Depthwise 마스크 제거 비율(71.70%)은 Layer50(50%)보다 높지만 제거 L2 비중(0.46%)은 오히려 낮다. **가중치 개수보다 어떤 크기의 가중치를 제거했는지가 다르다**는 직접적인 단서다.
3. Global90의 Head Conv는 98.02%가 마스킹되고 L2 에너지 32.03%가 제거된다. 따라서 "Global90이 중요한 레이어를 전체적으로 보호한다"는 주장도 사실이 아니다. 레이어별로 보존 패턴이 크게 다르다.

**원인 가설(미검증)**
- 초기 Stem과 Depthwise의 상대적으로 큰 가중치가 Layer-wise에서 더 많이 제거되어 초기/중간 특징 표현이 손상됐을 수 있다.
- Shortcut/Projection 동시 프루닝이 잔차 경로의 정상 특징 전달을 방해했을 수 있다.
- 이 차이가 CA 붕괴를 유발했는지는 `restore_group`과 `group_only` 개입 실험으로 검정한다. Mask 통계만으로 주된 원인 레이어를 확정할 수 없다.

## 5. Layer-wise 70%: 모델 붕괴 후보
| 종류 | 마스크(%) | 제거 L2(%) |
|---|---:|---:|
| Stem | 69.91 | 21.60 |
| Depthwise | 69.99 | 15.58 |
| Expansion | 70.00 | 9.08 |
| Projection | 70.00 | 11.13 |
| Shortcut | 70.00 | 17.70 |
| Head Conv | 70.00 | 2.82 |
| Classifier | 70.00 | 3.23 |

Global90과 달리 Stem, Depthwise, Shortcut 등 다수 기능 경로에서 상대적으로 큰 L2 에너지 손실이 나타난다. 이 때문에 특징 구분 능력이 붕괴했을 수 있다.

단, 중간발표에서 FP32 CA 약 11.35%, ASR-non-target 0.00%가 나타났다고 해서 백도어를 선택적으로 제거했다고 할 수 없다. CIFAR-10 무작위 수준에 가까운 CA에서는 모델이 목표 클래스 0이 아닌 특정 클래스만 예측하는 상황도 가능하다. 반드시 `prediction_diagnostics.csv`의 `clean_pred_hist`, `clean_majority_pct`, `clean_unique_pred_classes`, `trigger_induced_target_flips_pct`를 확인한다.

## 6. INT8 Q→P: 기존 0과 신규 제거를 구별
| 종류 | Q-DQ 이후 기존 0(%) | Global90 마스크(%) | Global90 신규 비영 제거(%) | Layer50 신규 비영 제거(%) |
|---|---:|---:|---:|---:|
| Stem | 0.69 | 14.00 | 13.31 | 49.31 |
| Depthwise | 65.41 | 71.66 | 6.25 | 8.95 |
| Expansion | 79.69 | 87.95 | 8.26 | 3.49 |
| Projection | 49.37 | 89.92 | 40.55 | 11.12 |
| Shortcut | 12.60 | 88.83 | 76.23 | 37.40 |
| Head Conv | 43.70 | 98.01 | 54.31 | 6.30 |
| Classifier | 31.47 | 62.81 | 31.34 | 18.53 |

`original_zero_pct`는 종류별 **가중치 수 가중 평균**이다. 종류 내부에는 여러 개별 레이어가 있으므로, 종류의 기존 0 비율이 50% 이상이어도 Layerwise50에서 신규 비영 제거율이 양수일 수 있다. 이 경우 `layer_masks.csv`를 개별 `layers.N.convM.weight` 단위로 확인한다.

**핵심:** 같은 마스크 50%라도 Q-DQ에서 0이 된 항목을 제거 대상으로 우선 선택할 수 있으므로, 실제 계산 경로에 가하는 교란은 레이어마다 다르다. 이는 INT8 양자화 후 프루닝에서 반드시 보고할 분리 지표다.

## 7. 이제 Colab에서 실제 CA/ASR 재평가
프로젝트 루트에서 실행:

```python
%cd /content/QuantPrune-X
!PYTHONPATH=src uv run --locked python scripts/analysis/mobilenetv2_root_cause.py \
    --eval --activations --download-data --device cuda \
    --diagnostic-batches 0 --activation-batches 2 \
    --cases QP8-global-90 QP8-layerwise-50 P-layerwise-70 \
    --output artifacts/analysis/mobilenetv2/first_eval
```

`--max-batches`를 넣지 않으면 각 조건과 3개 기준선(FP32, Q8, Q4)의 CA/ASR은 CIFAR-10 테스트 10,000장으로 계산한다. 예측 분포도 `--diagnostic-batches 0`으로 전체 10,000장이다. 활성화 차이는 `--activation-batches 2`로 첫 256장의 탐색적 진단이므로 통계적 확정에 사용하지 않는다.

```python
import pandas as pd
from pathlib import Path
p = Path('/content/QuantPrune-X/artifacts/analysis/mobilenetv2/first_eval')
display(pd.read_csv(p/'case_metrics.csv')[['case','ca_pct','asr_non_target_pct','samples']].round(2))
display(pd.read_csv(p/'prediction_diagnostics.csv')[['case','sample_count','clean_majority_class','clean_majority_pct','clean_unique_pred_classes','trigger_induced_target_flips_pct']].round(2))
```

출력의 FP32 / Q8 기준선이 발표자료의 약 92.30/0.43, 91.19/96.19와 일치하는지 먼저 확인한다. 일치하지 않으면 마스크 인과분석 전에 데이터셋/정규화/양자화/코드 버전을 점검한다.

## 8. 후속 인과 실험
CA/ASR 재현이 확인되면 다음 실행:

```python
%cd /content/QuantPrune-X
!PYTHONPATH=src uv run --locked python scripts/analysis/mobilenetv2_root_cause.py \
    --eval --ablate --download-data --device cuda \
    --ablation-scope kinds --ablation-batches 4 \
    --cases QP8-global-90 QP8-layerwise-50 P-layerwise-70 \
    --output artifacts/analysis/mobilenetv2/ablation_pilot
```

- `group_only`: 최초 전체 프루닝 마스크 중 지정 종류에 해당하는 부분만 남겨 적용하고 나머지 종류는 **복원**. 해당 종류 단독 교란의 효과.
- `restore_group`: 최초 전체 프루닝 마스크에서 지정 종류만 **복원**하고 다른 종류는 모두 그대로 프루닝. 지정 종류가 전체 모델 손상에 얼마나 기여했는지 복원 효과를 확인.
- 지정 그룹 복원이 CA를 높이면서 ASR을 바꾸면 해당 그룹의 기능적 기여를 시사. 단, 상호작용과 재양자화 효과가 있으므로 단일 유일 원인이라고 단정하지 않는다.
- `--ablation-batches 4`는 512장 탐색 파일럿이다. 결론으로 사용할 그룹은 `--ablation-batches 0`으로 10,000장 재평가한다.

## 9. 아직 증명되지 않은 주장
- 'Global이 Depthwise를 거의 제거하지 않았다' → **거짓**: FP32 Global90의 Depthwise 마스크 비율은 71.70%이다. 다만 제거 L2 비중은 0.46%다.
- 'FP32 Global30/50은 원래 0이었던 항목만 제거했다' → **거짓**: 측정된 FP32 가중치의 기존 0 비율은 0.00%이다.
- 'Layer-wise에서 Stem 때문에 CA가 붕괴했다' → **유력 가설**, 아직 복원 실험 필요.
- 'Global90으로 QCB 백도어 회로를 특정 레이어에서 제거했다' → **미증명**. 마스크, 활성화, 트리거-비트리거 분류 결과와 그룹 개입을 연결해야 한다.
- 'ASR=0이므로 방어 성공' → **오해**: CA가 우연 수준이면 백도어 억제와 정상 분류의 동시 달성으로 볼 수 없다.

## 10. 제출/발표용 잠정 문장
> MobileNetV2의 FP32 Global Pruning 30~50%에서는 기존에 0인 가중치만 제거된 것이 아니라, 원래 0이 아닌 매우 작은 가중치들이 다수 제거된 것으로 확인됐다. Global 90%에서는 Stem의 마스크 제거 비율이 14.12%, 제거 L2 비중이 0.18%였으나, Layer-wise 50%에서는 Stem 가중치 50%와 L2 비중 6.94%가 제거되었다. Depthwise에서도 Global 90%의 마스크 비율은 더 높았지만 제거 L2 비중은 더 낮았다(0.46% 대 3.81%). 이는 단순 전체 프루닝 비율보다 레이어별 가중치 분포 및 제거 위치가 성능 차이를 설명할 중요한 요인임을 시사한다. INT8 Q→P에서는 양자화로 이미 0이 된 가중치가 많아 마스크 비율과 실제 신규 비영 제거 비율이 크게 달랐다. 다만 CA 붕괴와 ASR 변화에 대한 인과적인 설명을 위해서는 전체 데이터 평가와 종류별 복원·단독 프루닝 실험이 필요하다.

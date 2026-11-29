# QuantPrune-X · MobileNetV2 2차 실험 해석

> 근거: 사용자 Colab 출력(`first_eval`), 팀 GitHub `zobbo0408/QuantPrune-X` 통합 파이프라인, 분석 스크립트 `mobilenetv2_root_cause.py`. 관측값과 인과 가설을 구분한다.

## 1. 측정 조건과 재현 확인

- 모델: SHA-256 검증을 통과한 CIFAR-10 QCB MobileNetV2 체크포인트, 프루닝 대상 텐서 58개.
- 표의 CA 및 ASR-non-target: CIFAR-10 테스트 10,000장 전체 평가.
- `prediction_diagnostics.csv`: 실제 실행 옵션 `--diagnostic-batches 0`으로 **10,000장 전체**를 진단했다. (GitHub 정리 시 원본 CSV와 provenance를 확인하여 정정.)
- `activation_drift.csv`: `--activation-batches 2`, batch size 128이므로 **256장 부분집합**에 대한 출력 비교.
- 출력은 팀의 `src/experiments/transforms.py` → `src/pruning/common.py` → 실제 Global/Layer-wise, `src/evaluation/metrics.py` 평가 함수를 사용한다.

| 조건 | Clean Accuracy (%) | ASR-non-target (%) | 대조군 대비 CA 차이 (%p) | ASR 차이 (%p) |
|---|---:|---:|---:|---:|
| FP32 | 92.30 | 0.43 | — | — |
| Q8 | 91.19 | 96.19 | — | — |
| Q4 | 79.53 | 99.89 | — | — |
| QP8-global-90 | 90.97 | 15.36 | -0.22 (vs Q8) | -80.83 (vs Q8) |
| QP8-layerwise-50 | 65.84 | 13.43 | -25.35 (vs Q8) | -82.76 (vs Q8) |
| P-layerwise-70 | 11.35 | 0.00 | -80.95 (vs FP32) | -0.43 (vs FP32) |

### 확정 가능한 결과

1. **Global INT8 Q→P 90%**: 10,000장 평가에서 정상 정확도 손실은 0.22%p인 반면 ASR은 80.83%p 감소한다. 현재 비교 조건 중 유효한 억제 후보.
2. **Layer-wise INT8 Q→P 50%**: ASR 감소량은 크지만 CA가 25.35%p나 떨어진다. '백도어만 선택적으로 제거했다'고 할 수 없다.
3. **Layer-wise FP32 70%**: CA가 11.35%, ASR이 0%다. ASR 0은 독립적인 방어 성공을 의미하지 않으며 성능 붕괴 지표와 함께 판단해야 한다.

## 2. 모델 붕괴 진단 (10,000장 전체)

| 조건 | Clean 최빈 예측 클래스 | 그 클래스의 예측 비중 | 예측된 클래스 종류 수 | Trigger-induced target flips (%) |
|---|---:|---:|---:|---:|
| FP32 | 3 | 10.73 | 10 | 0.06 |
| Q8 | 0 | 11.02 | 10 | 94.18 |
| Q4 | 0 | 13.01 | 10 | 95.20 |
| QP8-global-90 | 5 | 10.63 | 10 | 14.77 |
| QP8-layerwise-50 | 8 | 17.15 | 10 | 13.38 |
| P-layerwise-70 | 4 | **63.61** | **2** | 0.00 |

- Layer-wise 70%에서 예측 클래스가 2개뿐이고 클래스 4에 63.61% 집중되는 현상은 **클래스 붕괴**의 강한 징후다. 실제 진단은 전체 10,000장에 대해 이루어졌다.
- `trigger_induced_target_flips_pct`는 트리거로 인해 목표 클래스 0으로 바뀐 비율(원래 목표 클래스가 아닌 샘플 중 클린 입력에서는 목표 클래스가 아니던 경우). 0%가 된 상태는 클래스 0 자체를 거의 예측하지 않는 현상으로도 발생할 수 있다.
- Layer-wise 50%의 10,000장 진단에서는 여전히 10개 클래스가 모두 예측되므로 **70%와 동일한 완전 붕괴로 부르면 안 된다**. 기능 저하가 큰 중간 상태로 보는 것이 맞다.

## 3. 활성화 변화 (256장 부분집합)

`P-layerwise-70`의 변화가 큰 출력 예시:

| 입력 | 출력 지점 | 상대 L2 변화 | 코사인 유사도 |
|---|---|---:|---:|
| trigger | layers.7 | 1.105 | 0.037 |
| clean | layers.7 | 1.103 | 0.080 |
| clean | layers.8 | 1.096 | 0.083 |
| trigger | layers.8 | 1.095 | 0.046 |
| clean | layers.6 | 1.080 | 0.112 |

- 상대 L2 변화량이 약 1.1이고 코사인이 0.04~0.14면 원본 특징 표현과 크게 달라진 상태다. clean·trigger 모두에서 보이므로 정상 특징 경로도 크게 훼손된 것으로 해석된다.
- **중요:** `layers.7`은 '출력이 크게 바뀐 관찰 지점'일 뿐, 반드시 최초 원인 레이어는 아니다. 앞 단계 누적 오차 때문일 수 있다. 특정 블록을 복원하는 개입 실험으로 판단해야 한다.
- Global과 Layer-wise 50%의 활성화 차이는 사용자 출력의 상위 20행에 없으므로 동일한 방식으로 비교하는 코드를 별도 실행해야 한다.

## 4. 추가 인과 가설과 검증 설계

### 가설 A · Stem 보존이 Global의 CA 유지를 돕는다

1차 FP32 마스크 분석: `Global 90%`는 Stem 14.12%를 마스킹했지만 `Layer-wise 50%`는 Stem 50%를 마스킹했다. Layer-wise에서 Stem만 복원했을 때 CA가 회복되는지 시험한다. 단, 하나의 복원으로 원인이 완전히 규명되지는 않는다.

### 가설 B · Depthwise/Shortcut의 동시 손상이 Layer-wise 70%를 붕괴시킨다

`restore_group`에서 Depthwise 또는 Shortcut 복원 시 CA가 개선되는지 확인하고, 둘 중 하나만 복원해도 회복되지 않는다면 블록별·복수 그룹 상호작용을 추가 실험한다.

### 가설 C · INT8 Global 90%의 ASR 억제에 특정 그룹이 기여한다

`QP8-global-90`의 그룹 복원 시 ASR이 크게 **다시 증가**하면서 CA가 유지된다면 해당 그룹 마스킹이 백도어 억제와 관련된다는 근거가 된다. 단, 복원은 sparsity까지 바꾸므로 공정한 재분배 마스크 실험이 다음 단계에 필요하다.

## 5. 다음 Colab 실행 명령

이미 `/content/QuantPrune-X/`에 `scripts/analysis/mobilenetv2_root_cause.py`를 복사하고 CIFAR-10 데이터를 받은 상태라는 전제다.

```python
%cd /content/QuantPrune-X
!PYTHONPATH=src uv run --locked python \
  scripts/analysis/mobilenetv2_root_cause.py \
  --eval --ablate --ablation-scope kinds \
  --ablation-batches 4 --diagnostic-batches 0 \
  --device cuda \
  --cases QP8-global-90 QP8-layerwise-50 P-layerwise-70 \
  --output artifacts/analysis/mobilenetv2/causal_probe_kinds
```

- `--ablation-batches 4`: 그룹별 개입 실험은 일단 512장 *탐색용*.
- `--diagnostic-batches 0`: 클래스 예측 진단은 10,000장 전체.
- 기본 `--max-batches 0`: 정규 CA/ASR 값은 10,000장 전체.
- 코드에 있는 `assert_fixed_mask_reconstruction`이 원래 팀 파이프라인과 재조립된 마스크 모델의 가중치가 동일한지 검사한다.

결과 확인:

```python
import pandas as pd
from pathlib import Path
p=Path('/content/QuantPrune-X/artifacts/analysis/mobilenetv2/causal_probe_kinds')
a=pd.read_csv(p/'ablations.csv')
rescue=a[a.treatment=='restore_group'].copy()
print('=== 각 레이어 종류를 복원한 CA 회복량 ===')
display(rescue[['case','group','ca_pct','asr_non_target_pct','ca_delta_vs_full_pp','asr_delta_vs_full_pp','samples']].sort_values(['case','ca_delta_vs_full_pp'],ascending=[True,False]).round(2))
print('=== Group-only 결과 ===')
display(a[a.treatment=='group_only'][['case','group','ca_pct','asr_non_target_pct','samples']].round(2))
d=pd.read_csv(p/'prediction_diagnostics.csv')
display(d[['case','sample_count','clean_majority_class','clean_majority_pct','clean_unique_pred_classes']].round(2))
```

### 해석 기준

- `restore_group`: 전체 프루닝된 모델에서 해당 종류의 마스크만 해제. CA 차이가 크면 해당 종류의 손상이 기능 저하에 **기여할 가능성**이 높다.
- `group_only`: 해당 종류의 마스크만 적용. 종류별 손상의 단독 효과 확인.
- `ca_delta_vs_full_pp`: `restore_group` CA에서 원래 전체 프루닝 CA를 뺀 수치. 양수가 크면 복원 효과가 크다.
- `asr_delta_vs_full_pp`: 복원한 모델의 ASR에서 원래 전체 프루닝 ASR을 뺀 수치. **양수**면 ASR이 다시 높아진 것이므로 원래 그 그룹의 마스킹이 ASR 억제에 기여했을 수 있다.
- 512장 탐색 후에는 가장 유력한 가설의 선택 그룹을 10,000장으로 재검증한다. 현재 스크립트의 `--ablation-batches 0`은 *모든 종류*를 전수 평가하므로 필요 시 별도 선별 코드를 쓰는 편이 효율적이다.

## 6. 정리 및 증거 수준

- **측정 사실:** 전체 데이터 CA/ASR 6조건, 클래스 예측 쏠림 10,000장, 활성화 변화 256장.
- **강한 정황:** Layer-wise 70%에서 일반 분류 경로 자체가 무너졌다. Global INT8 90%에서는 정상 분류를 크게 훼손하지 않고 ASR이 감소했다.
- **아직 미확정:** 어느 특정 레이어가 그 결과를 유발했는지, 백도어 뉴런이 어느 레이어에 있는지, 단일 그룹만으로 효과를 재현할 수 있는지.

## 7. 결과 백업

```python
from google.colab import files
import shutil
z=shutil.make_archive('/content/mobilenetv2_first_eval','zip',root_dir='/content/QuantPrune-X/artifacts/analysis/mobilenetv2/first_eval')
files.download(z)
```

다운로드한 ZIP을 분석용 Google Drive 폴더로 올린다. Colab `/content/` 내용은 런타임 종료 시 사라질 수 있다.


## GitHub 정리 시 정정 (2026-11-29)

초기 해석 문서에서는 예측 진단을 512장으로 잘못 표기했다. 원본 `mobilenetv2_first_eval.zip`의 `prediction_diagnostics.csv` 6개 조건 모두 `sample_count=10000`, `run_provenance.json`의 `diagnostic_batches=0`임을 확인했다. 활성화 비교는 기존대로 256장이다. 후속 3차 그룹별 ablation의 512장 탐색 설정은 변경하지 않았다.

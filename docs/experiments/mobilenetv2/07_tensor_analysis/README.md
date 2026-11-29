# QuantPrune-X · MobileNetV2 7차 실험 실측 분석 및 8차 실험 설계

> 작성 기준: 2026-11-19. 사용자가 Google Drive에 저장한 `mobilenetv2_stage7_pilot.zip`과 `mobilenetv2_stage7_full.zip`에 포함된 **실제 CSV 및 실행 메타데이터**를 읽고 작성. 표의 수치는 실험 측정값이며, 아래의 기전 설명은 별도로 표시한 해석/가설이다.

## 0. 한눈에 보는 결론

1. **INT8 Q→P, Global 90%에서 block16 전체 가중치만 원래 고정 마스크로 마스킹하면 CA 91.70%, ASR-NT 12.41%**로 측정됐다. 전체 Global 90%의 CA 90.97%, ASR-NT 15.36%보다 CA가 +0.73%p 높고 ASR이 -2.94%p 낮다.
2. **block16 Projection(`conv3`) + Shortcut 동시 마스킹은 단독 마스킹보다 강하게 ASR을 줄인다.** 각각 76.92%, 62.57% → 함께 16.62%. 비가산적 결합효과의 정황이며 '백도어가 특정 한 레이어에만 저장됐다'는 증거는 아니다.
3. **Global 90%에서 block16 Shortcut만 복원하면 ASR이 15.36% → 24.70%**로 증가한다. 반면 block16 Projection만 복원하면 15.12%로 거의 변화가 없다. 이 기준에서 Shortcut의 기여가 더 명확하다.
4. **block15 Expansion(`conv1`) 마스크를 복원하면 ASR이 15.36% → 9.87%**로 감소한다. block15 전체 복원 시 7.46%로 더 감소한다. 해당 마스크가 다른 마스크의 억제 효과를 상쇄할 수 있다는 가설을 지지한다.
5. 위 결과는 **동일한 학습 체크포인트와 동일한 CIFAR-10 테스트셋**에서, 프루닝 마스크만 선택적으로 적용·해제한 개입 실험이다. 다른 체크포인트/seed/공격 유형으로의 일반화는 아직 검증되지 않았다.

## 1. 실험 파일 · 환경 · 재현성

- 팀 저장소: `zobbo0408/QuantPrune-X`, 확인된 실행 커밋 `41f85799211ccc9d243f8930dacce7e86afa8d01` (`main`).
- QCB 모델: CIFAR-10용 MobileNetV2; SHA-256 `f4626ce53aaf764a247926acc58f8813fdb403e76dd3f6970fa15ec5ce976cb3`.
- 정밀도/처리 순서: **INT8 fake Q-DQ → Global Magnitude 90% 마스크 적용 (Q→P)**. 실제 INT8 정수 연산 또는 구조적 채널 삭제가 아니다.
- 데이터: CIFAR-10 test 10,000장, attack target class 0. **CA의 분모 = 10,000; ASR-non-target의 분모 = 9,000** (원래 라벨이 target인 class 0 제외).
- 탐색: 4 batches × 128 = 512장, 26조건. 정식 평가: 10,000장, 22조건. pilot에서만 수행한 `only_b16_main_path` 및 `only_b15_16_proj` 등 4조건은 정식 평가 목록에 없다.
- 마스크 의미: `True`는 가중치 유지, `False`는 가중치를 0으로 만듦. full_global90에서 생성한 **고정 마스크**를 각 레이어 그룹에 부분 적용한다. 제거 비율을 다시 계산하지 않는다.
- 프루닝 대상 파라미터 수: `2,261,824` Conv/Linear weights (BatchNorm, bias 제외).
- 분석 함수의 재구성 테스트: `team Q→P global90 fixed-mask weight reconstruction` PASS.
- 분석 자료: `stage7_tensor_ablations.csv`, `run_provenance.json` — 양쪽 ZIP 모두에서 직접 확인.

### 실제 연결된 팀 코드

- `src/checkpoints.py` : `load_checkpoint` / 해시·strict 검증
- `src/models/mobilenet.py` : `Block`과 shortcut 구조
- `src/experiments/transforms.py` : `apply_transforms`, `default_operations`로 Q→P 처리
- `src/pruning/common.py` → `src/pruning/global_magnitude.py` : 전체 weight 절댓값 기준 Boolean mask
- `src/quantization/materialize_qdq.py` : FP 텐서에 fake Q-DQ 물질화
- `src/pruning/masks.py` : `apply_masks`로 선택된 weight를 0으로 설정
- `src/evaluation/metrics.py` : clean accuracy, ASR-all, ASR-non-target
- 사용자 분석 추가 코드: `scripts/analysis/mobilenetv2_root_cause.py`, `scripts/analysis/mobilenetv2_stage7_tensor_probe.py`.

## 2. 7차 정식 평가: 조건 22개 전체 결과

| 조건 | CA (%) | ASR-NT (%) | ASR 변화: Global 90% 대비 (%p) | 새롭게 제거한 비영 가중치 |
|---|---:|---:|---:|---:|
| `q8_unpruned` | 91.19 | 96.19 | +80.83 | 0 |
| `full_global90` | 90.97 | 15.36 | +0.00 | 727,763 |
| `only_b15_conv1` | 88.25 | 97.89 | +82.53 | 2,949 |
| `restore_b15_conv1` | 90.84 | 9.87 | -5.49 | 724,814 |
| `only_b15_conv2` | 76.57 | 99.61 | +84.26 | 60 |
| `restore_b15_conv2` | 90.97 | 15.04 | -0.31 | 727,703 |
| `only_b15_conv3` | 91.66 | 90.36 | +75.00 | 86,759 |
| `restore_b15_conv3` | 90.84 | 13.81 | -1.54 | 641,004 |
| `only_b16_conv1` | 91.43 | 95.69 | +80.33 | 10,406 |
| `restore_b16_conv1` | 91.05 | 14.46 | -0.90 | 717,357 |
| `only_b16_conv2` | 91.33 | 95.91 | +80.56 | 131 |
| `restore_b16_conv2` | 90.95 | 16.21 | +0.86 | 727,632 |
| `only_b16_conv3` | 91.54 | 76.92 | +61.57 | 55,651 |
| `restore_b16_conv3` | 90.93 | 15.12 | -0.23 | 672,112 |
| `only_b16_shortcut` | 92.12 | 62.57 | +47.21 | 42,402 |
| `restore_b16_shortcut` | 91.05 | 24.70 | +9.34 | 685,361 |
| `only_b15_all` | 91.16 | 93.88 | +78.52 | 89,768 |
| `restore_b15_all` | 90.67 | 7.46 | -7.90 | 637,995 |
| `only_b16_all` | 91.70 | 12.41 | -2.94 | 108,590 |
| `restore_b16_all` | 91.10 | 23.54 | +8.19 | 619,173 |
| `only_b16_proj_shortcut` | 91.77 | 16.62 | +1.27 | 98,053 |
| `restore_b16_proj_shortcut` | 91.11 | 23.77 | +8.41 | 629,710 |


**표 읽는 법:** `only_*`는 이름에 적힌 텐서(들)에만 full_global90의 해당 마스크 적용, 나머지 마스크 대상은 전부 복원. `restore_*`는 full_global90의 마스크를 나머지 모든 텐서에 유지하면서 명시된 텐서만 원래 Q-DQ 가중치로 복원. `new_nonzero_removed_count`는 마스크가 지정한 수가 아니라 **Q-DQ 이후 실제 0이 아니었던 가중치를 이번 조작으로 새롭게 0으로 만든 수**이다. `restore_*`의 값은 '복원 후 여전히 마스킹된 모델 전체' 기준이다.

## 3. block16 내부 효과: Projection과 Shortcut

### 3.1 단독/결합 실험

| 조건 | CA (%) | ASR-NT (%) | ASR 감소: Q8 대비 (%p) | 새롭게 제거된 비영 가중치 |
|---|---:|---:|---:|---:|
| Q8 원본 | 91.19 | 96.19 | 0.00 | 0 |
| block16 `conv3`만 | 91.54 | 76.92 | 19.27 | 55,651 |
| block16 `shortcut`만 | 92.12 | 62.57 | 33.62 | 42,402 |
| `conv3 + shortcut` | 91.77 | 16.62 | 79.57 | 98,053 |
| block16 전체 | 91.70 | 12.41 | 83.78 | 108,590 |

결합 마스킹의 ASR 감소(79.57%p)는 두 단독 마스킹의 감소량을 단순 합친 값(52.89%p)보다 **26.68%p 크다.** 이는 *이 비교 척도에서 비가산적 결과*라는 기술이며, 실제 상호작용의 생물학적/기계론적 인과 증명이나 통계적 시너지 검정은 아니다.

### 3.2 복원 실험

- full_global90의 ASR-NT = 15.36%.
- `restore_b16_shortcut` = 24.70% (ASR +9.34%p): **Shortcut에서 제거된 가중치가 full-global 조건의 ASR 억제에 상당히 기여**하는 정황.
- `restore_b16_conv3` = 15.12% (-0.23%p): 이 복원 조건에서는 개별 기여가 작다.
- `restore_b16_proj_shortcut` = 23.77% (+8.41%p): Shortcut 효과와 비슷함.
- `restore_b16_all` = 23.54% (+8.19%p): 6차 실험 재현.

**중요한 주의:** 4차의 '전체 17개 Projection 레이어만' 프루닝했을 때 ASR 3.53%였던 결과를 `only_b16_conv3`와 동일시하면 안 된다. 전자는 모든 블록의 `conv3`를 포괄하는 실험이고, 후자는 **마지막 block16의 `conv3` 단 하나**를 다룬다. 7차에서는 block16 `conv3` 단독으로 ASR 76.92%가 나와, 전체 Projection의 억제 효과를 특정 단일 Projection 레이어만으로 설명할 수 없다는 것을 보여준다.

## 4. block15: 반대 효과가 나타난 위치

- `restore_b15_conv1`(Expansion): CA 90.84%, ASR 9.87%. full_global90 대비 ASR -5.49%p.
- `restore_b15_conv3`(Projection): ASR 13.81% (-1.54%p).
- `restore_b15_conv2`(Depthwise): ASR 15.04% (-0.31%p).
- `restore_b15_all`: CA 90.67%, ASR 7.46% — 6차 결과 재현.

해석: **block15 Expansion 마스크가 백도어 억제를 방해하는 방향**으로 작동할 가능성이 있는 가장 큰 후보이다. 그러나 단일 레이어 복원/그룹 복원은 모두 다른 마스크가 유지된 조건부 효과이므로, 다른 가중치 배치에서도 반드시 같은 효과가 나타난다는 뜻은 아니다.

참고로 `only_b15_conv2`(Depthwise)에서는 **새롭게 제거된 비영 가중치가 60개뿐**인데도 CA가 76.57%로 크게 하락했다. Depthwise의 크기가 작아도 모델의 표현 경로에 민감할 수 있다는 증거다. 다만 Q-DQ 이후 0인 가중치가 많고 필터의 상대적 역할이 달라질 수 있으므로, '딱 60개가 백도어의 핵심 뉴런'으로 해석해서는 안 된다.

## 5. 프루닝 비율 해석: 90%와 실제 변화량은 다른 개념

- Global 90% 마스크가 `False`로 선택한 가중치 수: 2,035,641 / 2,261,824 (약 90.0%).
- Global 90%에서 새롭게 제거한 비영 가중치 수: 727,763 / 2,261,824 = **32.18%**.
- block16 전체만 마스킹한 조건에서 선택된 가중치 수: 512,112 / 2,261,824; 그중 새롭게 제거한 비영 가중치 수는 108,590개 = **4.80%**.

따라서 `only_b16_all`을 '**모델 전체를 90% 프루닝한 모델**'이라고 부르면 잘못이다. 정확한 표현은 '**Global 90%에서 산출된 마스크 중 block16에 속하는 부분만 적용한 모델**'이다. 이 조건은 새로운 전역 임계값을 학습하거나 계산하지 않았으며, 원래 0인 Q-DQ weight까지 마스크로 고른 개수와 실제 비영 weight 변화량을 구분해야 한다.

## 6. 탐색과 정식 평가의 비교

| 조건 | 512장 탐색 ASR-NT (%) | 10,000장 ASR-NT (%) | 판단 |
|---|---:|---:|---|
| Q8 원본 | 95.82 | 96.19 | 기준선 재현 |
| Global 90% | 14.29 | 15.36 | 기준선 재현 |
| block16 전체만 마스킹 | 11.65 | 12.41 | 강한 ASR 감소 유지 |
| block16 Shortcut 복원 | 23.96 | 24.70 | ASR 증가 유지 |
| block15 Expansion 복원 | 9.01 | 9.87 | ASR 감소 유지 |
| block16 Projection+Shortcut만 마스킹 | 14.95 | 16.62 | 결합효과 유지 |

512장은 전체 10,000장의 첫 512장에 해당하는 **겹치는 부분집합**이다. 따라서 두 수치가 가까운 것은 안정성에 대한 실용적 점검이나 전체 데이터 재현을 의미하지만, 독립된 외부 검증 세트에서 복제했다는 뜻은 아니다.

## 7. 연구 결론의 강도: 사실 / 해석 / 미확인

### 직접 확인된 사실

- `only_b16_all`은 CA 91.70%, ASR 12.41%.
- `restore_b16_shortcut`은 full_global90 대비 ASR +9.34%p.
- `restore_b15_conv1`은 full_global90 대비 ASR -5.49%p.
- `only_b16_proj_shortcut`은 각 단독 조건보다 ASR이 낮다.
- 모든 정식 조건은 동일 QCB 체크포인트, 동일 데이터셋, 동일 양자화 방법, 동일 고정 마스크를 비교한다.

### 데이터를 바탕으로 제안하는 해석

- 마지막 Inverted Residual Block의 Projection·Shortcut 조합이 **양자화 상태에서 트리거로 인한 타깃 예측 활성화를 민감하게 좌우**할 수 있다.
- 특정 block15 마스크, 특히 Expansion 가중치에 가해진 마스킹이 다른 블록의 억제 효과를 상쇄할 가능성이 있다.
- '레이어를 더 많이 제거하는 것'보다 '어디의 weight를 선택적으로 제거하는 것'이 CA/ASR 트레이드오프에 중요하다.

### 아직 증명되지 않은 것

- 백도어가 Projection/Shortcut 단일 레이어에 저장되어 있다.
- 다른 체크포인트, CIFAR-10 학습 시드, 트리거/타깃 클래스, CNN 모델에서도 유지된다.
- 실제 INT8 정수 추론이 같은 지표를 보장한다.
- 여러 조건을 테스트한 뒤 고른 최고 성능이 새로운 데이터에 통계적으로 일반화된다.

## 8. 8차 실험 계획 — 우선순위 순

### 8-A: block16의 본 경로와 shortcut 2×2 요인 비교(가장 먼저)

현재 `stage7_pilot`에는 `only_b16_main_path`(conv1+conv2+conv3) CA 92.38%, ASR 71.43%가 있지만, **정식 10,000장에는 없다.** 조건 통제된 네 가지 비교를 모두 10,000장으로 채우자.

| Main path 마스킹 | Shortcut 마스킹 | 구현 조건 | 목적 |
|---|---|---|---|
| 아니오 | 아니오 | `q8_unpruned` | 처리 전 기준선 |
| 예 | 아니오 | `only_b16_main_path` | Main path 단독 효과(10K 필요) |
| 아니오 | 예 | `only_b16_shortcut` | Shortcut 단독 효과(이미 10K 있음) |
| 예 | 예 | `only_b16_all` | 동시 효과(이미 10K 있음) |

이 네 조건의 **ASR-NT와 CA**를 모두 같은 평가 함수로 재계산·교차 검증하고, `ASR(both)-ASR(main)-ASR(shortcut)+ASR(neither)`라는 2×2 interaction contrast를 보고하자. 유의성 판단은 동일 샘플의 짝지은 예측 결과를 추가 저장해야 가능하다.

### 8-B: FP32 / INT4 / P→Q에서 이 특이성이 유지되는가

- 동일 체크포인트에서 FP32, INT8, INT4 비교. 마스크 생성 시점(Q→P vs P→Q)이 달라지므로 반드시 **같은 마스크를 강제로 재사용한 비교**와 **각 조건에서 새로 생성한 마스크** 비교를 별도 표로 만든다.
- Clean Accuracy가 충분하지 않은 INT4에서는 ASR만 낮다는 이유로 방어가 성공했다고 보지 않는다.

### 8-C: 블록별·채널별 세밀한 진단

- `layers.16.shortcut.0.weight`와 `layers.16.conv3.weight`에서 제거된 output channel, 가중치 분포, trigger vs clean 활성화 거리 비교.
- 부분 마스크 복원·단독 실험에서 모델이 10클래스를 유지하는지, target class 0으로 쏠리는지 예측 히스토그램 추가.
- 비교 조건이 늘어날수록 테스트셋 최적화 과적합이 발생할 수 있으므로, 마지막에 독립 시드/새 체크포인트 검증을 권장.

## 9. 발표용 30초 핵심 설명

> 7차에서는 Global 90% 마스크를 MobileNetV2 마지막 두 블록의 개별 가중치 텐서에 나눠 적용했습니다. 10,000장 테스트에서 마지막 블록 전체에만 마스크를 적용했을 때 정상 정확도 91.70%를 유지하면서 백도어 성공률이 12.41%로 감소했습니다. 또한 마지막 블록의 Projection 또는 Shortcut을 각각 제거한 경우보다 두 경로를 함께 제거한 경우 백도어 억제 효과가 커졌고, 전체 마스크에서 Shortcut만 복원하면 ASR이 다시 상승했습니다. 이 결과는 마지막 블록의 여러 경로가 함께 백도어 동작에 영향을 준다는 가설을 뒷받침합니다. 다만 다른 체크포인트나 정수 추론에서의 일반화는 추가 검증이 필요합니다.

## 10. 체크리스트 및 파일 정리

- [x] Stage7 pilot ZIP (512장) Google Drive 백업
- [x] Stage7 full ZIP (10,000장) Google Drive 백업
- [x] 팀 Q→P Global90 결과와 full-mask 재구성 일치
- [x] 분석 메타데이터에 커밋·체크포인트 해시 저장
- [ ] 이 보고서를 동일 Google Drive 분석 폴더에 업로드
- [ ] 8-A main path 10K와 2×2 요인 비교
- [ ] FP32/INT4/P→Q 교차 검증 및 추가 시드

---

**원천 데이터:** Google Drive `QuantPruneX_MobileNetV2_Analysis/` 폴더의 `mobilenetv2_stage7_pilot.zip` 및 `mobilenetv2_stage7_full.zip`. 문서는 실행 로그뿐 아니라 각 ZIP 안의 실제 CSV와 provenance를 읽어 수치를 집계함.

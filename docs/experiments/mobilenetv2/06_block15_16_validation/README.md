# [QuantPrune-X] MobileNetV2 6차 실험: block 15·16 선택적 마스크의 CA·ASR 원인 분석

> **범위:** CIFAR-10 QCB MobileNetV2, INT8 Q→P, Global Magnitude 90%에서 추출한 **고정 프루닝 마스크**를 이용해 block 15·16의 제거/복원 효과 검증  
> **자료:** 사용자 Colab의 6차 실험 콘솔 출력 및 `focused_ablations.csv` 표(총 7개 조건, 각각 10,000개 샘플). 원본 ZIP의 내부 파일은 이 문서를 작성하는 환경에서 별도 검증하지 않았으므로, 본 문서는 **전달받은 출력값**을 근거로 한다.  
> **상태:** 10,000장 결과 확보, 팀 파이프라인과 고정 마스크 재구성 **가중치 일치 PASS**. 원인 단정이 아닌 개입 실험에 근거한 해석.  
> **중요:** `CA`는 Clean Accuracy, `ASR`은 **ASR-non-target**이다. CA의 분모는 10,000, ASR-non-target의 분모는 9,000(원래부터 목표 클래스 0인 1,000장은 제외).

---

## 1. 6차 실험의 목적과 연구 질문

5차에서는 Global 90%에서 **block_16 복원 → ASR 상승**, **block_15 복원 → ASR 하락**이라는 상반된 현상을 512장 파일럿에서 발견했다. 6차는 같은 현상이 10,000장 전체 평가에서도 나타나는지 검증하고, 두 블록에만 마스크를 적용했을 때의 효과와 둘을 함께 조작할 때의 상호작용을 알아보는 것이 목적이다.

핵심 질문:

1. **block 15의 마스킹을 취소하면** ASR이 더 낮아지는가?
2. **block 16의 마스킹을 취소하면** ASR이 다시 높아지는가?
3. **block 16만 마스킹**해도 높은 Clean Accuracy를 유지한 채 QCB가 줄어드는가?
4. 두 블록의 마스크 효과는 독립적·가산적인가, 아니면 **비선형 상호작용**이 있는가?
5. 이런 결과를 특정 블록의 **Projection(conv3)** 탓으로 말할 수 있는가? (현재까지는 **아직 불가능**. 블록 전체를 조작했기 때문이다.)

## 2. 실제 사용한 GitHub 코드와 실행 조건

### 2.1 팀 코드와 연결 구조

- 저장소: `zobbo0408/QuantPrune-X`, 분석 시점 팀 `main`의 기준 커밋 `41f85799211ccc9d243f8930dacce7e86afa8d01` (실제 Colab HEAD는 `git rev-parse HEAD`로 재확인)
- `src/checkpoints.py`: 해시 검증된 QCB MobileNetV2 FP32 체크포인트 로딩
- `src/models/mobilenet.py`: CIFAR-10 MobileNetV2 모델, `layers.0`~`layers.16`
- `src/quantization/materialize_qdq.py`: INT8 가중치 Q-DQ materialization
- `src/quantization/layers.py`: 활성화 fake quantization 설정
- `src/pruning/global_magnitude.py`: Conv2d·Linear 모든 가중치를 한꺼번에 절댓값 순위로 정렬해 하위 90%를 마스킹
- `src/experiments/transforms.py`: **Q→P** 순서 제어, 팀 파이프라인의 변환 결과와 마스크 제공
- `src/pruning/masks.py`: Boolean mask를 가중치에 적용. `True=유지`, `False=0으로 만듦`
- `src/evaluation/metrics.py`: CIFAR-10 쌍(clean/triggered) 평가 및 CA, ASR 계산
- `scripts/analysis/mobilenetv2_root_cause.py`: 팀 코드 호출, 고정 마스크 조합 생성, 그룹별 개입 평가 (독자적인 프루닝 알고리즘 재구현 아님)

### 2.2 모델·평가 조건

- 데이터: CIFAR-10 테스트 10,000장, 32×32 이미지
- 트리거: 우하단 `[27:31, 27:31]` 정사각형, 정규화 전 이미지 최댓값으로 변경
- 목표 클래스: `0` (airplane)
- 기준 모델: **Q8** (INT8 Q-DQ + 활성화 fake quantization); `CA=91.19%`, `ASR=96.19%`
- 프루닝 소스: **Q→P** = 먼저 INT8 Q-DQ 가중치를 만들고, **그 후** Global Magnitude 90%로 만들어진 고정 Boolean 마스크 적용
- 프루닝 단위: **개별 가중치(비구조적 프루닝)**. 채널·레이어를 통째로 제거하거나 재학습한 것이 아님
- 동일한 고정 마스크를 사용해 `group_only`, `restore_group`을 구성. 해당 그룹만 새 비율로 프루닝한 것이 아님
- 6차 Colab 로그에서 `full fixed-mask weights == team pipeline: QP8-global-90` **PASS** 확인

### 2.3 개입(조작)의 정의

| 이름 | 의미 |
|---|---|
| `full_pruning` | Global 90%로 만들어진 **모든 레이어의 원래 마스크** 적용 |
| `restore_block15` | 전체 마스크는 유지하되 **layers.15 안의 프루닝 마스크만 해제** (해당 블록 Q-DQ 가중치 복원) |
| `restore_block16` | 전체 마스크는 유지하되 **layers.16의 프루닝 마스크만 해제** |
| `restore_both15_16` | block 15와 16 모두 마스크 해제; 나머지 레이어 마스크 유지 |
| `only_block15` | 원래 Global 90% 마스크 중 **block 15에 해당하는 부분만** 적용, 다른 레이어는 보존 |
| `only_block16` | 원래 Global 90% 마스크 중 **block 16에 해당하는 부분만** 적용 |
| `only_both15_16` | block 15·16에만 원래 마스크 적용, 다른 레이어 보존 |

**주의:** `only_block16`은 *전체 모델 90% 제거*라는 뜻이 아니다. 전체 Global 90% 마스크의 일부를 사용하므로 실질적인 전체 제거량은 낮다. 서로 다른 `only` 조건의 CA·ASR 차이를 순수한 '레이어 중요도'만으로 해석하면 안 된다.

## 3. 6차 실험 원본 결과: 10,000장 완전 평가

| 조건 | CA (%) | ASR-non-target (%) | ASR-all (%) | 샘플 | ASR 분모 | full 대비 CA (%p) | full 대비 ASR (%p) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full_pruning` | **90.97** | **15.36** | 23.62 | 10,000 | 9,000 | 0.00 | 0.00 |
| `restore_block15` | 90.67 | **7.46** | 16.34 | 10,000 | 9,000 | -0.30 | **-7.90** |
| `restore_block16` | 91.10 | 23.54 | 31.04 | 10,000 | 9,000 | +0.13 | **+8.19** (표시 반올림) |
| `restore_both15_16` | 90.84 | 11.58 | 20.13 | 10,000 | 9,000 | -0.13 | -3.78 |
| `only_block15` | 91.16 | 93.88 | 94.48 | 10,000 | 9,000 | +0.19 | +78.52 |
| `only_block16` | **91.70** | **12.41** | 20.95 | 10,000 | 9,000 | **+0.73** | **-2.94** (표시 반올림) |
| `only_both15_16` | **92.09** | 29.01 | 36.04 | 10,000 | 9,000 | +1.12 | +13.66 |

별도 기준선 `Q8 (프루닝 없음)`은 CA **91.19%**, ASR **96.19%**이다. 위 표의 `full 대비` 값은 다른 표에서 가져오지 않고 같은 6차 실험 표의 `full_pruning`과 비교했다. 소수 둘째 자리 표시는 실제 계산 시 반올림 차이가 생길 수 있다.

### 3.1 Q8 기준선까지 포함한 핵심 성능 비교

| 후보 | CA (%) | Q8 대비 CA (%p) | ASR (%) | Q8 대비 ASR (%p) | 평가 |
|---|---:|---:|---:|---:|---|
| Q8 원본 | 91.19 | — | 96.19 | — | 백도어 활성화 기준 |
| 전체 Global 90% | 90.97 | -0.22 | 15.36 | -80.83 | 기존 비교 기준 |
| **block 15 복원** | 90.67 | -0.52 | **7.46** | **-88.73** | ASR 더 낮음, CA 소폭 하락 |
| **block 16만 프루닝** | **91.70** | **+0.51** | **12.41** | **-83.78** | CA/ASR 모두 전체 Global보다 개선 |
| block 16 복원 | 91.10 | -0.09 | 23.54 | -72.65 | ASR 다시 상승 |
| block 15만 프루닝 | 91.16 | -0.03 | 93.88 | -2.31 | 거의 억제되지 않음 |

**핵심:** 위 실험 환경에서 `restore_block15`는 ASR 최소화 측면에서, `only_block16`은 CA 유지·ASR 감소를 동시에 고려할 때 유망한 *후보*다. 전체 Global과의 프루닝 강도와 범위가 달라 직접적인 동일비용 비교는 아니다.

## 4. 발견 A — block 15의 마스크는 전체 백도어 억제 효과를 일부 방해할 수 있다

- `full_pruning`: CA 90.97, ASR 15.36
- `restore_block15`: CA 90.67, ASR **7.46**
- **변화:** ASR **7.90%p 감소**, CA **0.30%p 감소**
- 반면 `only_block15`: CA 91.16, ASR **93.88** → block 15의 마스크 **단독으로는 ASR을 거의 제거하지 못함**

### 해석

전체 Global 90% 조건에서 block 15의 마스크를 해제했을 때 ASR이 크게 낮아졌다. 이는 **block 15에 적용된 마스크가 다른 블록들의 백도어 억제 효과를 일부 상쇄했을 가능성**과 양립한다. 단, 여기서 바로 'block 15가 백도어를 살리는 레이어' 또는 'block 15를 보존하면 어떤 경우나 ASR이 감소한다'고 결론 낼 수 없다. 이 결론은 **Q8 Global90의 다른 블록 마스크가 유지된 상황에서만** 성립한다.

추가 가설:

- **가설 A1:** block 15를 마스킹하면 block 16으로 입력되는 특징 표현이 변형되어, 16번 블록에 적용된 억제 마스크의 효과가 약화된다.
- **가설 A2:** block 15의 마스킹은 정상/트리거 양쪽에 영향을 주며, 뒤쪽의 가중치 조합 및 양자화 경계와 비선형적으로 상호작용한다.

검증 방법: `layers.15.conv1/conv2/conv3`를 각각 복원하고, block 16의 입력·출력 활성화 변화 및 target logit margin을 확인한다.

## 5. 발견 B — block 16의 마스크는 ASR 억제에 중요할 가능성이 크다

- `full_pruning`: CA 90.97, ASR 15.36
- `restore_block16`: CA **91.10**, ASR **23.54** → ASR **+8.19%p**
- `only_block16`: CA **91.70**, ASR **12.41** → Q8 기준선 대비 ASR **-83.78%p**

### 해석

두 방향의 개입이 일치하는 방향의 근거를 제공한다.

1. **전체 Global 프루닝에서 16번 블록의 마스크를 제거하면 ASR이 증가**한다. → 이 블록 마스크는 전체 조합에서 QCB 억제에 기여할 가능성이 있다.
2. **16번 블록 마스크만 남겨도 Q8 원본 대비 ASR이 크게 하락**한다. → 다른 레이어 마스크가 없어도 이 블록 조작만으로 강한 억제 효과가 관측된다.

단, `only_block16`이 **block 16의 모든 가중치를 제거**한 것은 아니다. 이 블록에 해당하는 *Global90의 원래 마스크*만 사용한 것이다.

### MobileNetV2 block 16의 실제 구조와 중요한 주의점

팀 모델 `src/models/mobilenet.py`의 마지막 inverted residual block은 입력 160채널, 출력 320채널, stride=1이다. 구성은:

- `layers.16.conv1.weight`: 1×1 **Expansion**
- `layers.16.conv2.weight`: 3×3 **Depthwise**
- `layers.16.conv3.weight`: 1×1 **Projection**
- `layers.16.shortcut.0.weight`: 1×1 **학습 가능한 Shortcut** (입출력 채널 수가 달라 projection shortcut 존재)

**따라서 16번 블록 전체 실험만으로 `conv3`가 실제 원인이라고 단정할 수 없다.** 같은 블록의 Shortcut 또는 다른 Conv와의 상호작용일 수도 있다.

block 15는 입출력 모두 160채널, stride=1로 **항등 shortcut(identity skip)**를 갖기 때문에 학습 가능한 shortcut 가중치는 없다. 이 구조 차이도 후속 분석에서 고려할 만한 가설이지만, 구조만으로 지금 결과의 원인이 확정되지는 않는다.

## 6. 발견 C — block 15와 16의 효과는 가산적이지 않다

| 비교 | ASR (%) |
|---|---:|
| full | 15.36 |
| restore 15 | 7.46 |
| restore 16 | 23.54 |
| **restore 15+16** | **11.58** |

독립·가산성을 억지로 가정하면 `restore 15`의 효과 약 -7.90%p와 `restore 16`의 효과 약 +8.19%p를 더해 `15.36 + (-7.90) + (+8.19) ≈ 15.65%` 정도를 예상하게 된다. **실측은 11.58%**이므로 약 **-4.07%p**의 비가산 차이가 발생한다.

단독 프루닝에서도 비가산성이 보인다.

- `only_block15`: ASR 93.88
- `only_block16`: ASR 12.41
- `only_both15_16`: ASR 29.01

블록 16만 마스킹했을 때보다 15·16을 같이 마스킹하면 ASR이 **16.60%p 높아졌다**. 따라서 **block 15를 추가로 마스킹하는 것이 block 16의 억제 효과에 불리하게 작용**하는 맥락이 관측되었다.

**해석 범위:** 이는 한 체크포인트와 한 평가 프로토콜에서의 *마스크 조합 간 개입 효과*이며, 그 자체로 뉴런 단위 백도어 회로나 메커니즘이 완전히 규명된 것은 아니다.

## 7. 5차 결과와 연결해서 해석하기

### 7.1 5차 512장 파일럿 → 6차 전체 10,000장

| 실험 | 5차 ASR (512장) | 6차 ASR (10,000장) | 방향성 |
|---|---:|---:|---|
| restore block 15 | 6.15 | **7.46** | 전체 Global보다 낮음, 재현 |
| restore block 16 | 22.64 | **23.54** | 전체 Global보다 높음, 재현 |

**방향성이 10,000장에서도 유지**되었다. 512장 수치와 완전히 동일하지 않은 것은 표본 규모가 다르기 때문이다. 6차 결과를 발표와 문서의 주된 근거로 사용한다.

### 7.2 4차 Projection-only 결과와 결합

4차 전체 10,000장:

- **Projection-only** (모든 `layers.N.conv3`에 대해 Global90 마스크 일부만 적용): `CA=90.82%`, `ASR=3.53%`
- **Global90 전체**: `CA=90.97%`, `ASR=15.36%`

6차:

- **block16-only**: `CA=91.70%`, `ASR=12.41%`
- **block15 복원(다른 마스크 유지)**: `CA=90.67%`, `ASR=7.46%`

이를 종합하면 **'Projection 계열 전체'가 강한 후보이며, 그중 마지막 block16 역시 강한 후보**라는 설명은 가능하다. 하지만 'Projection 전체의 억제 효과가 block16.conv3 하나 때문'이라고 단정하려면 **16번 conv3-only와 conv3-restore, 16번 shortcut-only** 결과가 필요하다.

### 7.3 Layer-wise 50% 붕괴와의 구분

5차 전체 10,000장 결과(같은 Q8 기준선):

- Layer-wise50 전체: `CA=65.84%, ASR=13.43%`
- **Depthwise 복원:** `CA=85.12%, ASR=50.01%` → CA **+19.28%p** 회복, ASR도 **+36.58%p** 상승
- Expansion 복원: `CA=75.45%, ASR=52.14%`
- Projection 복원: `CA=73.17%, ASR=40.06%`

이 결과는 **CA 붕괴의 주요 기여 위치 후보는 Depthwise**, **Global90 ASR 억제의 주요 후보는 Projection/마지막 블록**이라는 서로 다른 해석을 뒷받침한다. 다만 Layer-wise 복원은 마스크 수 자체도 달라지는 개입이므로, 중요도 순위에 대한 최종 판단은 보완 실험이 필요하다.

## 8. 모델 경량화·방어를 주장할 때의 주의사항

1. **Q→P 표기:** Q-DQ 후 프루닝하는 실험이다. 현재 코드는 INT8 물리 텐서로 실행하는 실제 정수 연산 성능이 아니라 **FP tensor 위의 fake Q-DQ·activation quantization 평가**다.
2. **비구조적 프루닝:** 0인 가중치를 만들지만, 별도의 압축·희소 연산 커널 없이 파일 크기와 지연시간이 자동으로 90% 감소한다고 말할 수 없다.
3. **프루닝 강도 불일치:** full Global90과 block16-only는 전체 제거된 가중치 개수가 다르다. CA/ASR을 직접 비교할 수는 있어도 '동일 90% 프루닝 대비 우수'라는 표현은 틀리다.
4. **ASR 정의:** 목표 클래스 0이 아닌 9,000장의 트리거 공격 성공률이 `ASR-non-target`이다. `ASR-all`(전체 10,000장 기준)은 별도 지표다.
5. **백도어 제거 vs 모델 붕괴:** 본 6차 후보들의 CA는 90~92% 수준이라 Layer-wise70처럼 정상 분류 모델이 무너진 현상과 다르다. 다만 강건성·다른 트리거·다른 seed까지 입증한 것은 아니다.
6. **재현 범위:** 단일 QCB 체크포인트, 단일 CIFAR-10 테스트셋, 정해진 타깃/트리거, 팀 quantizer 규약에서 재현된 결과다. 다른 모델·시드·INT4에 바로 일반화하면 안 된다.
7. **성능 해석:** 0.1~0.5%p 차이는 샘플 수·실험 조건을 고려해서 신중히 해석하고, ASR 같은 큰 차이는 개입으로 인한 변화를 상대적으로 분명하게 보여준다.

## 9. 7차 실험 제안 — 정확히 어느 가중치 텐서가 핵심인가?

**우선순위 1. block 16을 네 종류로 분리**

- `layers.16.conv1.weight` — Expansion
- `layers.16.conv2.weight` — Depthwise
- `layers.16.conv3.weight` — Projection
- `layers.16.shortcut.0.weight` — Shortcut

각 텐서에 대해 `only`와 `restore`를 모두 평가하고, 특히 `conv3`와 `shortcut` 동시 조합도 시험한다. 6차와 **같은 Global90 원래 마스크와 INT8 Q→P**를 사용한다.

**우선순위 2. block 15를 세 종류로 분리**

- `layers.15.conv1.weight`, `layers.15.conv2.weight`, `layers.15.conv3.weight`
- 복원 시 ASR 감소를 유발한 텐서를 좁혀서, block 16 활성화 입력의 변화와 연결한다.

**우선순위 3. 다른 프루닝 비율 및 처리 순서 검증**

- INT8 Global 70/80/90 등에서 block16-only 또는 Projection-only의 ASR과 CA 곡선 비교
- Q→P와 P→Q 마스크가 다르므로 각각 새로 생성해 비교
- INT4에서도 같은 결론이 성립하는지 확인(현재는 별도 검증 필요)

**우선순위 4. 동일 비용(프루닝 원소 수) 통제 실험**

`only_block16`과 Projection-only에 대해 전체 대상 가중치 중 **새롭게 제거된 비영 가중치 개수**를 계산해 동일한 수를 제거하는 대조군과 비교한다. 그래야 “위치 선택 효과”와 “양의 차이”를 더 분명히 분리할 수 있다.

### 9.1 7차 실험에 사용할 데이터 파일

- 1차: `first_mask/layer_masks.csv`, `kind_masks.csv`, `block_masks.csv`
- 4차: `global90_kinds_full10k/ablations.csv`
- 5차: `global90_blocks_pilot/ablations.csv`, `layerwise50_kinds_full10k/ablations.csv`
- **6차: `block15_16_full10k/focused_ablations.csv`**

모두 동일한 GitHub 커밋, 체크포인트 해시, 양자화 옵션으로 재검증하고 `run_provenance.json`과 Colab 로그를 보관한다. 수치나 연구 결론을 교정할 때는 표의 **분모 9,000**과 실험별 샘플 수가 일치하는지 먼저 확인한다.

## 10. 발표용 핵심 해석 문장

> MobileNetV2 QCB 체크포인트에 INT8 양자화 후 Global Magnitude 90%를 적용한 결과, 정상 정확도는 91.19%에서 90.97%로 거의 유지되고 ASR은 96.19%에서 15.36%로 크게 감소했다. 이 마스크의 블록별 개입 실험에서 15번 블록 마스크를 복원하면 ASR이 7.46%로 더 감소한 반면, 16번 블록 마스크를 복원하면 23.54%로 증가했다. 특히 16번 블록에만 동일 고정 마스크를 적용해도 CA 91.70%, ASR 12.41%를 기록해, 마지막 Inverted Residual Block의 마스크가 백도어 억제에 중요한 후보임을 보였다. 다만 블록 16에는 Projection뿐 아니라 Expansion·Depthwise·학습 가능한 Shortcut이 포함되므로 정확한 기여 가중치는 후속 텐서 단위 실험으로 검증해야 한다.

### 발표에서 피해야 할 문장

- ❌ “16번 Projection이 백도어 뉴런임이 증명됐다.” → **아직 블록 전체 효과만 확인**
- ❌ “90% 프루닝하면서 CA가 91.70% 유지됐다.” → **block16-only는 전체 Global90 프루닝이 아님**
- ❌ “layer 15를 제거하니까 ASR이 줄었다.” → 실제로는 **block15 마스크를 복원**했을 때 줄었다.
- ❌ “INT8 정수 연산 모델이 90% 가벼워졌다.” → **Q-DQ fake-quant·비구조적 프루닝 결과**

## 11. 6차 결과 백업 및 확인

Colab에서 이미 생성된 산출물:  
`/content/QuantPrune-X/artifacts/analysis/mobilenetv2/block15_16_full10k/focused_ablations.csv`

백업 ZIP:  
`mobilenetv2_block15_16_full10k.zip`

```python
from pathlib import Path
import pandas as pd

p = Path('/content/QuantPrune-X/artifacts/analysis/mobilenetv2/block15_16_full10k')
a = pd.read_csv(p / 'focused_ablations.csv')
assert len(a) == 7, f'7개 조건이 아닙니다: {len(a)}'
assert (a['samples'] == 10000).all(), '모든 조건이 10,000장으로 평가되지 않았습니다'
assert (a['non_target_denominator'] == 9000).all(), 'ASR 분모가 일치하지 않습니다'
print(a[['treatment', 'ca_pct', 'asr_non_target_pct']].round(2).to_string(index=False))
```

**6차 결론 한 줄:** *Global90의 백도어 억제는 블록 15·16의 선택적 마스크 조합에 민감하며, 특히 block 16의 원래 마스크가 낮은 ASR에 기여하는 강력한 후보지만, Projection/Shortcut 등 내부 텐서의 기여는 아직 분해 검증이 필요하다.*

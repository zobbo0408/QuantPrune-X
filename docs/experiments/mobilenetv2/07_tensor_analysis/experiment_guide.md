# [QuantPrune-X] MobileNetV2 7차 실험: block15·16의 Conv/Shortcut 텐서별 원인 분석

> 기준: 팀 GitHub `zobbo0408/QuantPrune-X`의 `main` (6차에서 사용한 코드/체크포인트와 같은 환경). 6차 분석 문서 `MobileNetV2_6차_block15_16_전체평가_해석_7차실험계획.md`의 9절에 명시된 계획을 코드로 구현했다.
>
> **실행 전 유의:** 아래 7차 결과값은 **아직 측정하지 않았다**. 여기의 6차 수치는 사용자 제공 실측값이다. 원인과 예측을 섞지 않는다.

## 1. 연구 질문

1. `block_16`의 강한 백도어 억제 효과는 **Expansion, Depthwise, Projection, Shortcut 중 어느 텐서의 마스크**에서 비롯되는가?
2. `block_15` 마스크를 **복원할 때** ASR이 떨어지는 현상은 `conv1`, `conv2`, `conv3` 중 무엇과 연결되는가?
3. `block16.conv3`와 `block16.shortcut.0`를 조합하면 어떤 결과가 나오는가? 각 단독 효과의 합과 달라지는가?
4. 마스크 원소 수가 크게 다른 조건을 비교하는 오류를 피하려면 실제로 **선택된 원소 수와 새로운 비영 가중치 제거 수**가 얼마인지 함께 보고할 수 있는가?

## 2. 이미 확보한 6차 결과 (CIFAR-10 전체 10,000장)

| 6차 조건 | CA (%) | ASR-non-target (%) |
|---|---:|---:|
| Q8 기준선(프루닝 없음) | 91.19 | 96.19 |
| Global90 전체 | 90.97 | 15.36 |
| block15 복원 | 90.67 | 7.46 |
| block16 복원 | 91.10 | 23.54 |
| block15·16 동시 복원 | 90.84 | 11.58 |
| block15만 마스킹 | 91.16 | 93.88 |
| block16만 마스킹 | 91.70 | 12.41 |
| block15·16만 마스킹 | 92.09 | 29.01 |

ASR-non-target의 분모는 목표 클래스 0을 제외한 **9,000장**이다. 이 결과는 7차에서 원인 후보를 정하는 출발점일 뿐 각 `conv3`의 효과가 아직 검증된 것은 아니다.

## 3. 실제 MobileNetV2 구조에서 프루닝 대상

| 코드의 별칭 | **실제 가중치 키** | 역할 |
|---|---|---|
| `b15_conv1` | `layers.15.conv1.weight` | block15 채널 확장(1×1) |
| `b15_conv2` | `layers.15.conv2.weight` | block15 Depthwise(3×3) |
| `b15_conv3` | `layers.15.conv3.weight` | block15 Projection(1×1) |
| `b16_conv1` | `layers.16.conv1.weight` | block16 채널 확장(1×1) |
| `b16_conv2` | `layers.16.conv2.weight` | block16 Depthwise(3×3) |
| `b16_conv3` | `layers.16.conv3.weight` | block16 Projection(1×1) |
| `b16_shortcut` | `layers.16.shortcut.0.weight` | block16의 학습 가능한 1×1 Shortcut |

**구조적 차이:** block15는 입력 160→출력 160 채널이며 identity shortcut이므로 학습 가능한 `shortcut.weight`가 없다. block16은 입력 160→출력 320으로 채널이 달라 **학습 가능한 shortcut.0**이 포함된다.

추가 조합: `b15_all`, `b16_all`, `b16_proj_shortcut`, `b16_main_path`, `b15_16_proj`.

## 4. 실험 구현의 정확한 의미

팀 GitHub에서 기존 코드만 사용한다.

- `src/checkpoints.py:load_checkpoint` — SHA-256 검증한 FP32 QCB 체크포인트 로딩.
- `src/experiments/transforms.py:apply_transforms` — `Q→P` 순서 적용.
- `src/quantization/materialize_qdq.py:quantize` — INT8 Q-DQ 가중치를 부동소수점에 물질화.
- `src/pruning/global_magnitude.py` — 전체 Conv·Linear 가중치를 magnitude 순으로 정렬하고 하위 90% 마스크를 생성.
- `src/pruning/masks.py:apply_masks` — `False`인 원소를 0으로 만드는 비구조적 프루닝.
- `src/evaluation/metrics.py:evaluate_model` — clean·triggered 영상의 CA 및 ASR-non-target 평가.
- `scripts/analysis/mobilenetv2_root_cause.py` — 기존 팀 파이프라인과 **모든 가중치가 동일**한지 검사하고 마스크의 일부만 고정해 개입 모델 생성.
- **추가 파일** `scripts/analysis/mobilenetv2_stage7_tensor_probe.py` — 오직 실험 조합/CSV 기록을 제어. 프루닝·양자화 알고리즘 재구현 없음.

### 마스크 조합

- `q8_unpruned`: INT8 Q-DQ + 활성화 fake quantization; 가중치 프루닝 없음.
- `full_global90`: INT8 Q-DQ 후 팀 Global90의 **전체 Boolean 마스크** 적용.
- `only_b16_conv3`: 원래 Global90 마스크 중 `layers.16.conv3.weight`에 해당하는 부분만 적용. 다른 가중치 보존.
- `restore_b16_conv3`: 전체 Global90 마스크에서 `layers.16.conv3.weight` 부분만 해제. 나머지 마스크 유지.
- 나머지 `only_X` / `restore_X`도 동일 원리.

**중요:** `only_X`는 원래 Global90에서 잘라낸 마스크를 해당 텐서에만 적용하는 것이므로 **전체 모델의 가중치 90%를 제거한 조건이 아니다.** 모든 조건에서 `mask_removed_count`, `new_nonzero_removed_count`, 전체 대상 대비 제거 비율을 추가로 CSV에 저장한다.

## 5. Colab에서 실행 (이미 GitHub와 모델을 준비한 노트북에서)

### 5-1. 새 `.py` 파일 업로드

이 문서와 함께 제공한 `mobilenetv2_stage7_tensor_probe.py`를 컴퓨터에 다운로드해 둔다. Colab의 새 셀에서:

```python
from google.colab import files
from pathlib import Path
uploaded = files.upload()  # mobilenetv2_stage7_tensor_probe.py 선택
name = 'mobilenetv2_stage7_tensor_probe.py'
if name not in uploaded:
    raise FileNotFoundError(f'{name} 파일을 선택해야 합니다')
target = Path('/content/QuantPrune-X/scripts/analysis') / name
target.parent.mkdir(parents=True, exist_ok=True)
target.write_bytes(uploaded[name])
print('업로드 완료:', target)
```

### 5-2. 512장 Pilot (12개 그룹 × 2 개입 + 2 기준선 = 26건)

```python
%cd /content/QuantPrune-X
!PYTHONPATH=src uv run --locked python scripts/analysis/mobilenetv2_stage7_tensor_probe.py \
    --phase pilot --device cuda --resume
```

기본 **4배치 × 128장 = 512장**, 모든 후보 텐서·조합 12개에 대해 `only`/`restore` 두 가지를 실행한다. `--resume`은 중단된 후 다시 실행할 때 CSV에 기록된 조건을 건너뛴다.

**정상 검사:** `full_global90`의 512장 수치는 10,000장 결과와 반드시 같지는 않지만, 기존 3·5차 동일 512장 표의 약 CA 90.62%, ASR 14.28%와 비교할 수 있다. 이 값은 표본·정렬·설정 일치 여부를 확인하는 데 쓰인다.

### 5-3. Pilot 분석

```python
import pandas as pd
p = '/content/QuantPrune-X/artifacts/analysis/mobilenetv2/stage7_pilot'
df = pd.read_csv(f'{p}/stage7_tensor_ablations.csv')
print('전체 결과:', len(df), '행')
assert (df.samples == 512).all()
assert (df.non_target_denominator > 0).all()
display(df[['treatment','ca_pct','asr_non_target_pct',
            'mask_removed_pct_all_weights', 'new_nonzero_removed_count']].round(2))
print('ASR 낮은 only 조건')
display(df[df.treatment.str.startswith('only_')].sort_values('asr_non_target_pct').head(10).round(2))
print('복원 후 ASR이 증가한 조건 (원래 마스크가 억제에 기여했을 후보)')
display(df[df.treatment.str.startswith('restore_')].sort_values('asr_delta_vs_full_pp',ascending=False).head(10).round(2))
```

### 5-4. 중요한 텐서 10,000장 재검증

전체 실험군을 다시 구성할 필요 없이 아래 10개 그룹을 우선 평가한다(2 기준선 + 10×2 = **22개 조건**). 장시간 실행 중단 시 `--resume`으로 이어갈 수 있다.

```python
%cd /content/QuantPrune-X
!PYTHONPATH=src uv run --locked python scripts/analysis/mobilenetv2_stage7_tensor_probe.py \
    --phase full --device cuda --resume \
    --groups b15_conv1 b15_conv2 b15_conv3 b16_conv1 b16_conv2 b16_conv3 b16_shortcut \
             b15_all b16_all b16_proj_shortcut
```

위 `full`은 `--batches 0`에 해당하며 **각 조건 10,000장 전체**, ASR 분모 9,000으로 평가한다. 현재 코드는 결과를 **조건 하나 완료할 때마다 CSV에 저장**하므로 실행이 중단되더라도 같은 출력 위치에 `--resume`을 붙여 재개할 수 있다.

### 5-5. 10,000장 결과 확인 및 선행 결과와 비교

```python
import pandas as pd
p = '/content/QuantPrune-X/artifacts/analysis/mobilenetv2/stage7_full'
df = pd.read_csv(f'{p}/stage7_tensor_ablations.csv')
assert (df.samples == 10000).all(), '전체 10,000장 결과가 아닙니다'
assert (df.non_target_denominator == 9000).all()
display(df[['treatment','ca_pct','asr_non_target_pct','ca_delta_vs_full_pp',
            'asr_delta_vs_full_pp','mask_removed_pct_all_weights',
            'new_nonzero_removed_pct_all_weights']].round(2))
```

재현 기준: `q8_unpruned ≈ 91.19/96.19`, `full_global90 ≈ 90.97/15.36`, `restore_b15_all ≈ 90.67/7.46`, `restore_b16_all ≈ 91.10/23.54`, `only_b16_all ≈ 91.70/12.41` (CA/ASR 순). 동일 코드·체크포인트·데이터라면 일치해야 한다. 다르면 **원인을 찾기 전** 실행 커밋, checkpoint 해시, `seed`, 데이터셋, 양자화 모드를 점검한다.

## 6. 결과 해석 판단 규칙

**A. 16번 Projection이 주 요인이라는 근거를 확보하려면**

- `only_b16_conv3`의 ASR이 Q8(96.19%)에서 큰 폭으로 낮아지고 CA가 유지되는가?
- `restore_b16_conv3`의 ASR이 full Global90(15.36%)보다 높아지는가?
- `only_b16_shortcut`, `only_b16_conv1`, `only_b16_conv2`와 비교해서 특징적으로 다른가?

→ 세 검증을 만족하면 16번 Projection 마스킹이 **현재 프로토콜의 강한 억제 기여 위치**라는 결론이 뒷받침된다. 단, 백도어 뉴런이 해당 텐서에만 저장돼 있다고 단정하지 않는다.

**B. Shortcut이 주 원인이라면**

- `only_b16_shortcut`에서 CA 유지·ASR 감소가 뚜렷하거나,
- `restore_b16_shortcut`에서 ASR이 높아지는가?
- `b16_proj_shortcut`의 효과가 Projection 또는 Shortcut 단독과 어떻게 다른가?

**C. 15번 블록의 해로운 마스크 위치 찾기**

- 전체 Global90에서 `restore_b15_conv1`/`conv2`/`conv3` 중 무엇이 ASR을 낮추는가?
- `restore_b15_all`이 7.46%로 재현되는데 텐서 하나 복원은 효과가 작다면 **다중 텐서 상호작용**을 의심한다.

**D. 상대 L2 손실과 새롭게 제거된 원소 수 함께 확인**

- 이 분석은 기존 Global90 마스크를 **고정**한 것이므로 같은 총 제거 수로 통제된 비교는 아님.
- 텐서별 `mask_removed_count`, `new_nonzero_removed_count`와 CA/ASR을 같이 기록해, 프루닝 대상의 **위치 효과 vs 제거량 효과**를 분리하는 후속 실험 설계에 사용한다.

### 상호작용(선택 사항)

고정된 Q8 기본 상태에서 `only_b16_conv3`, `only_b16_shortcut`, `only_b16_proj_shortcut`를 평가한 뒤, ASR 척도에서 다음 상호작용을 계산한다.

\[
I = ASR(P+S) - ASR(P) - ASR(S) + ASR(Q8)
\]

`I ≠ 0`은 **이 네 개 조건에서 응답이 단순 가산적이지 않음**을 의미한다. QCB 내부 회로 또는 가중치 상호작용 메커니즘의 직접적 증명은 아니다.

## 7. 데이터 저장/백업

생성 폴더:

- `/content/QuantPrune-X/artifacts/analysis/mobilenetv2/stage7_pilot/`
- `/content/QuantPrune-X/artifacts/analysis/mobilenetv2/stage7_full/`

각 폴더에는 `stage7_tensor_ablations.csv`, `run_provenance.json`이 생성된다.

```python
from pathlib import Path
import shutil
from google.colab import files
root = Path('/content/QuantPrune-X/artifacts/analysis/mobilenetv2')
for folder in ('stage7_pilot', 'stage7_full'):
    source = root / folder
    if not (source / 'stage7_tensor_ablations.csv').exists():
        print('아직 결과 없음:', folder)
        continue
    archive = shutil.make_archive('/content/mobilenetv2_'+folder, 'zip', root_dir=source)
    print('백업 완료:', archive)
    files.download(archive)
```

다운로드한 파일은 기존 Google Drive `QuantPruneX_MobileNetV2_Analysis` 폴더에 올린다. `MobileNetV2_7차_텐서별_프루닝_실험_가이드.md` 파일도 같은 폴더에 저장한다.

## 8. 결과가 나오기 전 발표에 쓸 수 있는 문장

> 6차 검증에서 마지막 block16의 고정 Global90 마스크는 정상 정확도를 유지하면서 QCB의 ASR을 억제했고, block15의 마스크는 특정 조합에서 그 억제 효과를 일부 상쇄했다. 7차에서는 해당 블록을 Expansion, Depthwise, Projection, 학습 가능한 Shortcut으로 나누어 개별 마스크 적용 및 복원을 수행하고, 이 영향이 어느 텐서에 집중되는지를 확인한다.

**아직 피해야 할 결론:** 'block16.conv3가 확실한 백도어 경로다', 'Shortcut만 제거하면 모든 QCB가 해결된다', '전체 모델에서 90%의 연산량 감소를 달성했다'.

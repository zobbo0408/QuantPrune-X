# MobileNetV2 QCB × Pruning: 1–7차 분석 기록

CIFAR-10 QCB MobileNetV2에서 Global/Layer-wise Magnitude 프루닝과 INT8 양자화의 상호작용을 분석한다. 연구 기록은 실험 당시의 MD 및 원본 결과 ZIP을 단계별로 보관한다. 팀의 기존 `src/`, `artifacts/runs/`, `uv.lock` 및 체크포인트는 이 패키지에서 변경하지 않는다.

## 실험 목차

| 단계 | 실험 | 핵심 범위 |
|---|---|---|
| [01](01_mask_analysis/) | 마스크 실측 | 가중치 변화, 레이어별 제거량 |
| [02](02_accuracy_activation/) | CA/ASR 및 활성화 | 전체 10,000장 진단, 활성화 256장 |
| [03](03_group_ablation/) | 종류별 제거/복원 | 512장 탐색 |
| [04](04_projection_validation/) | Projection 전체 검증 | 10,000장 |
| [05](05_block_analysis/) | Global 블록 및 Layer-wise 그룹 | 512장 블록 탐색, 10,000장 그룹 평가 |
| [06](06_block15_16_validation/) | block15·16 집중 검증 | 10,000장, 7개 조건 |
| [07](07_tensor_analysis/) | 블록 내부 텐서 | 512장 26조건, 10,000장 22조건 |

각 폴더의 README는 기존 분석 문서이며 ZIP은 Drive에 저장한 원본과 동일한 바이트다. 2차 README의 진단 표본 수 정정 및 5차 B의 후속 실측표 추가는 각 문서에 명시했다. [archive_manifest.csv](archive_manifest.csv)에서 각 ZIP의 SHA-256, 크기, 내부 파일을 확인할 수 있다.

## 코드 및 재현

- [공통 분석 스크립트](../../../scripts/analysis/mobilenetv2_root_cause.py): 1~5차
- [6차 블록 집중 검증](../../../scripts/analysis/mobilenetv2_stage6_block_probe.py): 원본 Colab 셀에서 경로와 출력만 CLI용으로 바꾼 사본
- [7차 텐서 분석](../../../scripts/analysis/mobilenetv2_stage7_tensor_probe.py)
- [리포트 렌더러](../../../scripts/analysis/render_findings.py)
- [공유용 Colab 노트북](../../../notebooks/mobilenetv2_analysis.ipynb): 원본 코드 셀 보존, 출력 및 개인 환경 메타데이터 제거. 결과는 각 단계 ZIP 참조.

기존 실험의 기준 커밋: `41f85799211ccc9d243f8930dacce7e86afa8d01`. 체크포인트 SHA-256: `f4626ce53aaf764a247926acc58f8813fdb403e76dd3f6970fa15ec5ce976cb3`. 실험 환경: Python 3.12.3, uv lock, PyTorch 2.7.1+cu128, CIFAR-10, target 0. 모델 가중치/데이터셋은 업로드하지 않는다. 원본 provenance를 각 ZIP에서 확인한다(6차 ZIP에는 focused_ablations.csv만 존재).

Linux/Colab CUDA 환경에서 저장소 루트 기준으로 실행한다. 분석용 출력은 `.gitignore`에 포함된 `artifacts/analysis/mobilenetv2/`에 생성된다. 보존된 ZIP을 덮어쓰지 않는다. 기존 런타임이 있다면 새 세션이나 별도 출력 경로에서 실행하는 것을 권장한다.

```bash
uv python install 3.12.3
uv sync --locked
PYTHONPATH=src uv run --locked python scripts/analysis/mobilenetv2_root_cause.py --self-test
uv run --locked python src/prepare_checkpoints.py --model mobilenetv2
```

### 실험 실행 명령

아래 명령은 원본 Colab 실행 코드에 근거하며, 각 실험의 상세 내용은 해당 README 참조. 2차가 CIFAR-10 다운로드를 수행한다.

**1차**

```bash
PYTHONPATH=src uv run --locked python \
    scripts/analysis/mobilenetv2_root_cause.py \
    --cases \
      P-global-30 \
      P-global-50 \
      P-global-90 \
      QP8-global-90 \
      P-layerwise-50 \
      QP8-layerwise-50 \
      P-layerwise-70 \
    --output artifacts/analysis/mobilenetv2/first_mask
```

**2차**

```bash
PYTHONPATH=src uv run --locked python \
  scripts/analysis/mobilenetv2_root_cause.py \
  --eval \
  --activations \
  --download-data \
  --device cuda \
  --diagnostic-batches 0 \
  --activation-batches 2 \
  --cases \
    QP8-global-90 \
    QP8-layerwise-50 \
    P-layerwise-70 \
  --output artifacts/analysis/mobilenetv2/first_eval
```

**3차**

```bash
PYTHONPATH=src uv run --locked python \
  scripts/analysis/mobilenetv2_root_cause.py \
  --eval \
  --ablate \
  --ablation-scope kinds \
  --ablation-batches 4 \
  --diagnostic-batches 0 \
  --device cuda \
  --cases \
    QP8-global-90 \
    QP8-layerwise-50 \
    P-layerwise-70 \
  --output artifacts/analysis/mobilenetv2/causal_probe_kinds
```

**4차**

```bash
PYTHONPATH=src uv run --locked python \
  scripts/analysis/mobilenetv2_root_cause.py \
  --eval \
  --ablate \
  --ablation-scope kinds \
  --ablation-batches 0 \
  --device cuda \
  --cases QP8-global-90 \
  --output artifacts/analysis/mobilenetv2/global90_kinds_full10k
```

**5차 A**

```bash
PYTHONPATH=src uv run --locked python \
  scripts/analysis/mobilenetv2_root_cause.py \
  --eval \
  --ablate \
  --ablation-scope blocks \
  --ablation-batches 4 \
  --device cuda \
  --cases QP8-global-90 \
  --output artifacts/analysis/mobilenetv2/global90_blocks_pilot
```

**5차 B**

```bash
PYTHONPATH=src uv run --locked python \
  scripts/analysis/mobilenetv2_root_cause.py \
  --eval \
  --ablate \
  --ablation-scope kinds \
  --ablation-batches 0 \
  --device cuda \
  --cases QP8-layerwise-50 \
  --output artifacts/analysis/mobilenetv2/layerwise50_kinds_full10k
```

**6차**

```bash
PYTHONPATH=src uv run --locked python scripts/analysis/mobilenetv2_stage6_block_probe.py
```

**7차 탐색**

```bash
PYTHONPATH=src uv run --locked python \
  scripts/analysis/mobilenetv2_stage7_tensor_probe.py \
  --phase pilot \
  --device cuda \
  --resume
```

**7차 정식**

```bash
PYTHONPATH=src uv run --locked python \
  scripts/analysis/mobilenetv2_stage7_tensor_probe.py \
  --phase full \
  --device cuda \
  --resume \
  --groups \
    b15_conv1 b15_conv2 b15_conv3 \
    b16_conv1 b16_conv2 b16_conv3 b16_shortcut \
    b15_all b16_all b16_proj_shortcut
```

## 해석 및 재현성 주의

- CA는 clean accuracy, ASR-NT는 원래 타깃 클래스가 아닌 입력에 대한 공격 성공률이다. 10,000장 평가에서 ASR-NT 분모는 9,000장이다.
- `group_only`/`restore_group`은 기존 고정 마스크의 부분 적용/해제이며, 그룹별 새 순위 계산이나 동일 전체 sparsity 비교가 아니다.
- INT8은 팀 fake-quant 평가이며, 실제 정수 커널 속도·모델 파일 크기 절감까지 입증하지 않는다.
- 한 체크포인트·한 테스트셋에서 얻은 탐색 결과이며, 백도어의 유일한 기전이나 다른 모델에 대한 일반화를 주장하지 않는다.
- 공유 패키지 정리 시 Python 문법과 ZIP 무결성은 검사했다. GPU 실험 자체는 재실행하지 않았다. 6차 CLI 사본은 원본 Colab 셀의 경로/출력만 변경했다. 원본 노트북의 수동 업로드/Drive 마운트 셀은 공유된 저장소에서 재현 시 건너뛸 수 있다.

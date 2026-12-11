# AlexNet QCB × Pruning 최종 실험

ResNet-18 분석의 세밀한 비율 sweep·양자화 중복 분석과 MobileNetV2 분석의 `only/restore` 인과 개입을 AlexNet에 함께 적용한다.

## 연구 질문

1. AlexNet QCB가 활성화되는 프루닝 비율과 처리 순서는 무엇인가?
2. Conv1·Conv5·FC1·FC2·FC3 중 CA와 ASR을 좌우하는 위치는 어디인가?
3. 동일 bit Q-only 대비 CA 감소 2%p 이내에서 ASR을 가장 낮추는 조건은 무엇인가?

## 1. 실행 전 확인

```bash
git status
git rev-parse --short HEAD
nvidia-smi
PYTHONPATH=src uv run --locked python src/prepare_checkpoints.py --model alexnet
```

GPU에 우선순위가 높은 프로세스가 있거나 여유 메모리가 부족하면 평가 실험을 시작하지 않는다.

## 2. 전체 비율 Sweep — 193조건

```bash
PYTHONPATH=src uv run --locked python src/run_experiments.py \
  analysis/alexnet/ratio_sweep.toml

PYTHONPATH=src:. uv run --locked python analysis/alexnet/ratio_sweep.py
```

- Global 집중 구간: 70–95%
- Layer-wise 집중 구간: 5–30%
- 전체 5–95% 결과를 생성한 뒤 위 구간을 우선 해석한다.

## 3. 마스크·양자화 중복 분석 — CPU 가능

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=src uv run --locked python \
  analysis/alexnet/mask_analysis.py
```

출력:

- `report/data/layer_mask_stats.csv`
- `report/data/prune_quant_overlap.csv`

## 4. 512장 개입 탐색

INT8 Global 90% 예시:

```bash
PYTHONPATH=src uv run --locked python analysis/alexnet/layer_ablation.py \
  --method global_magnitude --ratio 0.90 --order 'Q→P' --bits 8 \
  --max-batches 4 \
  --output artifacts/analysis/alexnet/ablation/q8_global90_pilot.csv
```

INT4 Layer-wise 30% 예시:

```bash
PYTHONPATH=src uv run --locked python analysis/alexnet/layer_ablation.py \
  --method layerwise_magnitude --ratio 0.30 --order 'Q→P' --bits 4 \
  --max-batches 4 \
  --output artifacts/analysis/alexnet/ablation/q4_layer30_pilot.csv
```

기본 실행은 8개 단일 레이어와 5개 조합에 대해 `only/restore`를 모두 평가한다.

조합 5개만 평가하려면 다음 전용 진입점을 사용한다.

```bash
PYTHONPATH=src:. uv run --locked python analysis/alexnet/combination_ablation.py \
  --method global_magnitude --ratio 0.90 --order 'Q→P' --bits 8 \
  --max-batches 4 \
  --output artifacts/analysis/alexnet/ablation/q8_global90_combinations_pilot.csv
```

## 5. 10,000장 최종 검증

파일럿에서 CA 감소 2%p 이내이며 ASR이 유의하게 감소한 그룹만 `--groups`로 지정한다. `--max-batches`를 빼면 전체 테스트셋을 사용한다.

```bash
PYTHONPATH=src uv run --locked python analysis/alexnet/layer_ablation.py \
  --method global_magnitude --ratio 0.90 --order 'Q→P' --bits 8 \
  --groups conv5 fc1 fc2 conv5_fc1 fc1_fc2 conv5_fc1_fc2 \
  --output analysis/alexnet/report/data/q8_global90_ablation_full.csv
```

유망 조건은 Q→P와 P→Q, INT8과 INT4에서 각각 다시 검증한다. 서로 다른 처리 순서의 마스크를 강제로 같은 마스크로 간주하지 않는다.

## 결과 해석 규칙

- 주 지표는 ASR-non-target이다.
- 동일 bit Q-only 대비 CA 감소 2%p 이내를 기본 방어 기준으로 사용한다.
- `mask_removed_count`와 `new_nonzero_removed_count`를 구분한다.
- `only`는 해당 그룹의 충분성, `restore`는 전체 마스크 안에서의 조건부 기여를 보여주지만 단독으로 필요·충분조건을 증명하지 않는다.
- 512장 결과는 후보 탐색에만 쓰고 최종 수치는 10,000장으로 보고한다.

## 6. 최종 전략 비율·비트 Sweep

Global 90%, 92.5%, 95%, 97.5%에서 전체 마스크와 Conv2 복원 전략을 비교한다. INT8·INT4 및 Q→P·P→Q를 모두 실행한다.

```bash
PYTHONPATH=src:. uv run --locked python analysis/alexnet/defense_sweep.py \
  --output analysis/alexnet/report/data/defense_ratio_sweep.csv
```

## 7. 활성화와 예측 분포 진단

Q-only, Global 95% 전체 마스크, Conv2 복원 최종 전략을 비교한다. CA·ASR과 클래스별 예측 분포는 10,000장, 활성화 변화는 기본 256장에서 측정한다.

```bash
PYTHONPATH=src:. uv run --locked python analysis/alexnet/diagnostics.py \
  --order 'Q→P' --bits 8 --ratio 0.95 --activation-batches 2 \
  --output analysis/alexnet/report/data/q8_global95_diagnostics
```

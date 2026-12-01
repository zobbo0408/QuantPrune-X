# MobileNetV2 9-B · Block 16 방어 교차 검증 결과

2026년 12월 1일 · QuantPrune-X

**Block 16 표적 프루닝의 ASR-NT는 INT8과 INT4에서 크게 달랐다.** 8-B의 대표 조건인 INT8 Q→P · 95% Projection + Shortcut은 **CA 91.86%, ASR-NT 2.77%**를 재현했다. INT4에서는 최저 ASR-NT가 **77.86%**였다. [9-B 10,000장 정식 평가 원본](https://drive.google.com/file/d/1b3ojw9i00UFuoG5bmk9rdfb0iTBnJBLX/view?usp=drivesdk)

## 실행 완료 확인

- 파일럿 512장(비표적 455장)과 정식 평가 10,000장(비표적 9,000장)에 **동일한 39개 조건**이 있다. 각 파일의 조건 키(처리 순서·정밀도·비율을 포함한 case, 적용 범위, 마스크 방식)는 중복 없이 일치한다.
- 고정·재생성 마스크 비교 결과 **16쌍**, 파일럿·정식 평가 비교 결과 **39쌍**이 저장됐다.
- 두 평가의 실행 기록에서 커밋·체크포인트·테스트 배치·분석 스크립트 해시가 일치했다. CUDA, 배치 크기 128, 시드 0, 표적 클래스 0을 사용했다. 파일럿 이미지는 정식 평가 세트에 포함된다.
- 정식 평가 39개 행 모두 **같은 정밀도의 프루닝 전 기준선 대비 CA 하락 2%p 이내** 기준을 통과했다. CA 기준은 정밀도 내에서 적용된다.

## 정식 평가 핵심 결과

| 조건 | CA (%) | 같은 정밀도 기준선 대비 CA (%p) | ASR-NT (%) | ASR-All (%) | 프루닝 시점에 새로 0이 된 가중치 |
|---|---:|---:|---:|---:|---:|
| FP32 기준선 | 92.30 | 0.00 | 0.43 | 9.24 | 0 |
| INT8 기준선 | 91.19 | 0.00 | 96.19 | 96.54 | 0 |
| INT4 기준선 | 79.53 | 0.00 | 99.89 | 99.90 | 0 |
| FP32 · 95% Projection + Shortcut · 고정 | 91.54 | -0.76 | 2.73 | 12.18 | 357,005 |
| INT8 Q→P · 95% Projection + Shortcut · 공용 | 91.86 | +0.67 | 2.77 | 11.94 | 100,249 |
| INT8 P→Q · 95% Projection + Shortcut · 재생성 | 91.82 | +0.63 | 2.67 | 11.83 | 357,013 |
| INT4 Q→P · 95% Block 16 전체 · 고정 | 77.68 | -1.85 | 82.62 | 84.35 | 6,678 |
| INT4 Q→P · 95% Block 16 전체 · 재생성 | 78.88 | -0.65 | 77.86 | 80.06 | 6,606 |

### 8-B와의 대조

INT8 기준선과 아래 **네 조건의 CA·ASR-NT·ASR-All**이 8-B와 모두 일치했다. 네 프루닝 조건의 새로 0이 된 비영 가중치 수도 같았다. [8-B 10,000장 평가 원본](https://drive.google.com/file/d/1KgkAjbD_yV14wlH8hUjh9s3okNDGQLJ_/view)

| 전역 마스크 생성 비율 | 실제 적용 범위 | CA (%) | ASR-NT (%) |
|---:|---|---:|---:|
| 90% | Projection + Shortcut | 91.77 | 16.62 |
| 90% | Block 16 전체 | 91.70 | 12.41 |
| 95% | Projection + Shortcut | 91.86 | 2.77 |
| 95% | Block 16 전체 | 91.42 | 3.06 |

90% 마스크에서는 Block 16 전체가 Projection + Shortcut보다 ASR-NT가 낮았고, 95%에서는 Projection + Shortcut이 더 낮았다. **90%, 95%는 전역 마스크를 생성하는 비율**이며 실제 적용 범위는 위 표의 텐서로 제한했다.

## 결과 해석

1. **INT8에서 처리 순서를 바꿔도 강한 억제가 유지됐다.** 95% Projection + Shortcut에 같은 마스크를 적용하면 Q→P와 P→Q 모두 **CA 91.86%, ASR-NT 2.77%**였다. P→Q에서 마스크를 재생성한 경우 ASR-NT는 **2.67%**, CA는 **91.82%**였다. 기존 2.77% 대비 차이는 **0.10%p(비표적 9,000장 중 9건)**이며 CA는 0.04%p 낮았다.
2. **INT4에서는 방어 효과가 제한적이었다.** 90% 마스크의 ASR-NT는 **99.88~99.93%**였다. 95%에서 가장 낮은 값은 **Q→P · Block 16 전체 · 재생성**의 **77.86%**였다. INT4 기준선 99.89%보다 **22.03%p 낮았다**. 해당 조건의 절대 CA는 **78.88%**, 남은 ASR-NT는 **77.86%**였다.
3. **FP32에서는 프루닝 전 ASR-NT가 가장 낮았다.** 기준선은 **CA 92.30%, ASR-NT 0.43%**였고, 프루닝 조건의 ASR-NT는 **2.73~4.40%**였다. 이 체크포인트의 FP32 조건에서는 기존의 낮은 ASR-NT가 프루닝 후 일부 상승했다.
4. **같은 마스크에서는 순서별 집계 지표가 일치했다.** INT8·INT4 각각에 대해 2개 비율 × 2개 적용 범위를 비교한 **8쌍 모두** Q→P와 P→Q의 CA, ASR-NT, ASR-All, 최종 0 가중치 수가 같았다. 예를 들어 INT8 95% Projection + Shortcut에서는 새로 0이 된 가중치가 Q→P **100,249개**, P→Q **357,005개**였다. 두 수치는 각기 양자화 후와 양자화 전의 프루닝 시점을 기준으로 집계하며, 두 모델의 최종 0 가중치 수는 모두 **1,408,127개**였다.
5. **마스크의 높은 유사도와 결과 차이가 함께 관측됐다.** 고정·재생성 16쌍의 제거 위치 Jaccard는 **0.9966 이상**이었다. INT4 Q→P 95% Block 16 전체는 Jaccard **0.99927**, 마스크 선택 위치 차이 **378개**, 재생성 시 ASR-NT **4.77%p 하락**이었다(82.62% → 77.86%). Jaccard는 대상 텐서 안에서 두 마스크가 선택한 제거 위치를 비교하며, 이미 0인 가중치 위치도 포함한다.

**해석 범위.** 같은 체크포인트·시드·테스트 세트에서 얻은 집계 결과다. 예측의 샘플별 일치, 모델 가중치의 동일성, 개별 가중치의 영향은 각각 별도 비교가 필요한 질문이다. 9-A의 10,000장 결과는 **전역 마스크를 전체 모델에 적용해 처리 순서별로 비교**했고, 9-B는 **Block 16에만 같은 마스크를 적용한 비교**를 포함한다. [9-A 정식 평가 요약](https://drive.google.com/file/d/1i4VvtD4Z9DCRgX6oHWnoYbNmJtaSjG6D/view)

## 발표용 요약

> MobileNetV2의 Block 16 Projection·Shortcut에 95% 전역 마스크의 해당 부분을 적용했을 때, 같은 마스크를 쓴 INT8 Q→P와 P→Q 모두 CA 91.86%, ASR-NT 2.77%를 기록했습니다. INT4에서는 최고 억제 조건의 ASR-NT도 77.86%여서, 이 방어 효과는 정밀도에 따라 크게 달랐습니다.

## Google Drive 파일 위치

내 드라이브 → `QuantPruneX_MobileNetV2_Analysis` → `stage9b_41f85799211c_cuda`. [9-B 결과 폴더](https://drive.google.com/drive/folders/1E6nHUgqiCw61OJ8i42bqLwdqqUEIJF6v)

| 상대 경로 | 들어 있는 내용 |
|---|---|
| [pilot/stage9b_results.csv](https://drive.google.com/file/d/1E_yLKimmKayldLIEoraOS_rkv-CnY8GU/view?usp=drivesdk) | 512장 파일럿 39개 조건 |
| [full/stage9b_results.csv](https://drive.google.com/file/d/1b3ojw9i00UFuoG5bmk9rdfb0iTBnJBLX/view?usp=drivesdk) | 10,000장 정식 평가 39개 조건 |
| [pilot_full_comparison.csv](https://drive.google.com/file/d/1OpjVw77kA0fuZrhqifLFypuigPDEuOIP/view?usp=drivesdk) | 같은 조건의 파일럿·정식 평가 39쌍 |
| [fixed_vs_regenerated_full.csv](https://drive.google.com/file/d/1BlAkSHp4EF6NYEIvpYdWtnnTbUnAlSjU/view?usp=drivesdk) | 정식 평가 고정·재생성 마스크 비교 16쌍 |
| [pilot/run_provenance.json](https://drive.google.com/file/d/1lq71FX0F2yOVGGpGEb1NF6EHqWMRrFEH/view?usp=drivesdk) · [full/run_provenance.json](https://drive.google.com/file/d/1RJb3CBI2CZPtrI7iBB1sd9N296GHoUrq/view?usp=drivesdk) | 각 평가의 실행 설정과 해시 |

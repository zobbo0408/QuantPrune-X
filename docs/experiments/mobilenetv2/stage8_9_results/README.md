# MobileNetV2 8·9차 실행 결과

CIFAR-10 QCB MobileNetV2 실험을 실행해 저장한 CSV와 JSON이다. 9-A의 파일럿 조건별 상세 마스크 통계와 실행 설정도 함께 포함한다.

| 실험 | 아카이브 | 주요 결과 |
|---|---|---|
| 8-A | [mobilenetv2_stage8a_results.zip](mobilenetv2_stage8a_results.zip) | 정식 10,000장 8조건, 4조건 교호 비교 요약 |
| 8-B | [mobilenetv2_stage8b_results.zip](mobilenetv2_stage8b_results.zip) | 파일럿 512장 25조건, 정식 10,000장 9조건, 후보표 |
| 9-A | [mobilenetv2_stage9a_results.zip](mobilenetv2_stage9a_results.zip) | 파일럿 512장 78조건 요약, 정식 10,000장 7조건 요약, 조건별 상세 통계 |
| 9-B | [mobilenetv2_stage9b_results.zip](mobilenetv2_stage9b_results.zip) | 파일럿과 정식 평가 각각 39조건, 고정·재생성 마스크 비교 16쌍 |

8-A의 `stage7_tensor_ablations.csv`는 7차 분석 스크립트를 재사용해 생성된 8-A 정식 결과다. 각 ZIP은 Drive에 저장된 파일의 상대 경로와 바이트를 보존한다. [파일 수와 SHA-256](archive_manifest.csv)

결과 해석은 [8-B 요약](../MobileNetV2_8B_Result_Summary.md), [9-A 요약](../MobileNetV2_9A_Result_Summary.md), [9-B 요약](../MobileNetV2_9B_Result_Summary.md)을 참고한다.

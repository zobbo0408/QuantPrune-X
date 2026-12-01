#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Render a *measurement-backed* Markdown report from MobileNetV2 analysis CSVs.

Run from any directory, no PyTorch required:
python scripts/analysis/render_findings.py artifacts/analysis/mobilenetv2/full_eval

Does not infer a causal relationship from mask percentages alone.
"""
from __future__ import annotations
import argparse
import ast
import csv
import json
from pathlib import Path

FOCUS = ['P-global-30', 'P-global-50','QP8-global-90','QP8-layerwise-50',
         'P-layerwise-70','QP4-global-90','PQ4-global-90']

def rows(path):
    if not path.is_file(): return []
    with path.open('r',encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))

def f(v):
    try: return float(v)
    except (TypeError, ValueError): return None

def pretty(v, decimals=2):
    v = f(v)
    return '미측정' if v is None else f'{v:.{decimals}f}'

def csv_table(headings,records):
    return '\n'.join(['| ' + ' | '.join(headings) + ' |',
                      '|'+'|'.join(['---']*len(headings))+'|'] +
                     ['| '+' | '.join(str(x).replace('|','/') for x in r)+' |' for r in records])

def start(input_dir:Path, output:Path):
    cases={r['case']:r for r in rows(input_dir/'case_metrics.csv')}
    kinds=rows(input_dir/'kind_masks.csv')
    layers=rows(input_dir/'layer_masks.csv')
    diags={r['case']:r for r in rows(input_dir/'prediction_diagnostics.csv')}
    rescues=rows(input_dir/'ablations.csv')
    overlaps=rows(input_dir/'mask_overlaps.csv')
    provenance={}
    if (input_dir/'run_provenance.json').exists():
        provenance=json.loads((input_dir/'run_provenance.json').read_text('utf-8'))
    L=[]
    L.append('# MobileNetV2 — CSV 분석 자동 요약 (실측값 기준)')
    L.append('')
    L.append('**주의:** 이 문서는 스크립트가 생성한 CSV를 요약한 것이다. 숫자가 없는 구간은 채우지 않는다.  '
             '마스킹 위치와 모델 성능의 상관관계만으로 백도어의 정확한 저장 위치를 증명하지는 않는다.')
    L.append('')
    L.append('## A. 재현 정보')
    for key in ('repository','git_head','checkpoint_sha256','device','full_or_pilot','max_batches','seed','activation_quantization'):
        L.append(f'- `{key}`: `{provenance.get(key,"미기록")}`')
    if provenance.get('full_or_pilot')=='pilot':
        L.append('\n> **Pilot 경고:** 일부 테스트 배치의 결과다. 최종 CA/ASR 주장에 사용하면 안 된다.')
    L.append('\n## B. 핵심 조건의 CA/ASR')
    body=[]
    for case in ['FP32','Q8','Q4']+FOCUS:
        r=cases.get(case,{})
        body.append([case,pretty(r.get('ca_pct')),pretty(r.get('asr_non_target_pct')),
                     r.get('samples','—')])
    L.append(csv_table(['조건','CA (%)','ASR-non-target (%)','샘플 수'],body))
    if 'Q8' in cases:
        c=cases['Q8']
        for case in ('QP8-global-90','QP8-layerwise-50'):
            r=cases.get(case)
            if r:
                dca=f(r['ca_pct'])-f(c['ca_pct'])
                dasr=f(r['asr_non_target_pct'])-f(c['asr_non_target_pct'])
                L.append(f'- {case}: Q8 대비 CA **{dca:+.2f}%p**, ASR **{dasr:+.2f}%p**')
    L.append('\n## C. 제거 대상 0 포함 여부 및 실제 변경량')
    L.append('`mask_selected_count`는 이미 0인 값을 포함할 수 있다. 신규 제거 가중치 수를 함께 보고 해석해야 한다.')
    table=[]
    for case in FOCUS:
        rr=[r for r in layers if r['case']==case]
        if not rr:continue
        total=sum(int(r['numel']) for r in rr)
        selected=sum(int(r['mask_removed_count']) for r in rr)
        existing=sum(int(r['selected_existing_zero_count']) for r in rr)
        changed=sum(int(r['new_nonzero_removed_count']) for r in rr)
        dead=sum(int(r['new_dead_output_channels']) for r in rr)
        table.append([case, f'{100*selected/total:.2f}',f'{100*existing/max(1,selected):.2f}',
                      f'{100*changed/total:.2f}',dead])
    L.append(csv_table(['조건','Mask 선택 (%)','선택 중 기존 0 (%)','신규 비영 제거 (%)','신규 완전영 출력 필터 수'],table))
    L.append('\n**Global 30/50 검정:**')
    for case in ('P-global-30','P-global-50'):
        rr=[r for r in layers if r['case']==case]
        if not rr:
            L.append(f'- {case}: 미측정')
            continue
        changes=sum(int(r['new_nonzero_removed_count']) for r in rr)
        L.append(f'- {case}: 실제 새로 0이 된 비영 가중치 **{changes:,}개**. '
                 + ('선택된 항목 전부가 이미 0이라 가중치가 변하지 않았다.' if changes==0
                    else '모델 값이 일부 변했으므로 무변화 수치에 대해 위치/민감도 추가 분석이 필요하다.'))
    L.append('\n## D. 종류별 후보 (Mask 통계 ≠ 인과관계)')
    for case in ('QP8-global-90','QP8-layerwise-50','P-layerwise-70'):
        L.append(f'\n### {case}')
        rr=[r for r in kinds if r.get('case')==case]
        rr.sort(key=lambda r:f(r.get('removed_l2_energy_pct')) or 0,reverse=True)
        if not rr:
            L.append('아직 종류별 통계가 없다.');continue
        L.append(csv_table(['종류','Mask (%)','신규 비영 제거 (%)','L2 제거 (%)','신규 완전영 필터 수'],
          [[r['kind'],pretty(r['mask_removed_pct']),pretty(r['new_nonzero_removed_pct']),
            pretty(r['removed_l2_energy_pct']),r['new_dead_output_channels']] for r in rr]))
    L.append('\n## E. 새로 완전히 0이 된 필터가 많은 레이어 (상위 10개)')
    for case in ('QP8-global-90','QP8-layerwise-50','P-layerwise-70'):
        rr=[r for r in layers if r['case']==case]
        rr.sort(key=lambda r:(int(r['new_dead_output_channels']),f(r['removed_l2_energy_pct']) or 0),reverse=True)
        L.append(f'\n### {case}')
        L.append(csv_table(['레이어','종류','신규 완전영 출력필터','신규 비영 제거 (%)'],
          [[r['name'],r['kind'],r['new_dead_output_channels'],pretty(r.get('new_nonzero_removed_pct'))]
           for r in rr[:10]]))
    L.append('\n## F. 모델 붕괴/클래스 편향 진단')
    table=[]
    for case in ('P-layerwise-70','QP8-layerwise-50','QP8-global-90'):
        r=diags.get(case,{})
        table.append([case,r.get('clean_majority_class','—'),pretty(r.get('clean_majority_pct')),
                      r.get('clean_unique_pred_classes','—'),
                      pretty(r.get('trigger_minus_clean_target0_pp')),
                      r.get('sample_count','—')])
    L.append(csv_table(['조건','clean 최다 예측 클래스','최다 예측 비중 (%)','예측된 클래스 수',
                       'trigger-clean 클래스0 예측차 (%p)','진단 샘플 수'],table))
    L.append('')
    L.append('CA≈10%와 ASR≈0%만으로 예측이 한 클래스에 집중되었다고 단정하지 않는다. '
             '전체 10,000장 기준으로 `--diagnostic-batches 0`을 적용해 히스토그램을 확인한다.')
    L.append('\n## G. 제거·복원 실험의 증거')
    interesting=[r for r in rescues if r.get('treatment')=='restore_group' and
                 r.get('case') in ('QP8-global-90','QP8-layerwise-50','P-layerwise-70')]
    interesting.sort(key=lambda r:abs(f(r.get('ca_delta_vs_full_pp')) or 0)+
                     abs(f(r.get('asr_delta_vs_full_pp')) or 0),reverse=True)
    if interesting:
        L.append(csv_table(['조건','복원 그룹','CA 변화(대비 full, %p)','ASR 변화(대비 full, %p)','샘플 수'],
                           [[r['case'],r['group'],pretty(r.get('ca_delta_vs_full_pp')),
                             pretty(r.get('asr_delta_vs_full_pp')),r.get('samples','—')]
                            for r in interesting[:25]]))
    else:
        L.append('`--eval --ablate`를 실행해야 생성된다. 복원 실험 전에는 인과적 원인 확정 불가.')
    L.append('\n## H. 마스크 겹침(Jaccard)')
    pairs=[('QP8-global-90','PQ8-global-90'),('P-global-90','QP8-global-90'),
           ('QP8-global-90','QP8-layerwise-90')]
    table=[]
    for a,b in pairs:
        match=next((r for r in overlaps if {r['case_a'],r['case_b']}=={a,b}),None)
        if match:
            table.append([a,b,pretty(match['mask_removed_jaccard'],4),pretty(match['mask_disagreement_pct'])])
    L.append(csv_table(['A','B','제거 마스크 Jaccard','마스크 불일치 (%)'],table) if table else '해당 마스크 비교 결과 없음')
    L.append('\n## I. 검증된 결론과 추가 검증 구분')
    L.append('- **검증된 것:** 실제 마스크 위치와 종류별 신규 제거 수, 공식 평가 CA/ASR (해당 파일이 존재하는 범위).')
    L.append('- **추가 검증:** 어떤 종류가 정상 정확도 붕괴의 *원인*인지(`restore_group`), QCB ASR 감소가 특정 특징 경로 때문인지(반복/블록별 실험), 클래스 편향 여부(전체 진단).')
    L.append('- **주의:** 가중치의 크기·에너지, mask Jaccard, activation cosine은 단독으로 인과관계를 증명하지 않는다.')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text('\n'.join(L)+'\n',encoding='utf-8')
    print('Wrote',output)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input_dir',type=Path)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    start(args.input_dir,args.output or args.input_dir/'MobileNetV2_실측결과_자동요약.md')

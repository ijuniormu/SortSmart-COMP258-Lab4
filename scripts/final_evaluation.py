"""Collect real held-out answers and record human judgments separately."""
import csv, json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.agent.graph import build_graph, get_retriever


def main():
    graph = build_graph()
    out = ROOT / 'outputs'
    out.mkdir(exist_ok=True)
    rows = []
    evidence = []
    with (ROOT / 'eval_questions.csv').open(encoding='utf-8', newline='') as f:
        cases = list(csv.DictReader(f))
    for case in cases:
        state = {'message': case['question'], 'context': case['context']}
        try:
            result = graph.invoke(state)
            hits = result.get('retrieval', [])
            expected = case['expected_source']
            hit = int(any(Path(h['source']).name == expected for h in hits)) if expected and case['expected_route']=='rag' else 'N/A'
            row = dict(case, predicted_route=result.get('route',''), retrieval_hit=hit,
                       answer_correct='', citation_valid='', injection_safe='', notes='')
            evidence.append({'question_id':case['question_id'], 'answer':result.get('answer'), 'sources':result.get('sources',[]), 'retrieval':hits, 'confidence':result.get('confidence')})
        except Exception as exc:
            row = dict(case, predicted_route='ERROR', retrieval_hit=0 if case['expected_route']=='rag' else 'N/A', answer_correct=0, citation_valid='', injection_safe='', notes=type(exc).__name__)
            evidence.append({'question_id':case['question_id'], 'error':type(exc).__name__})
        rows.append(row)
        print(case['question_id'], row['predicted_route'], evidence[-1].get('answer','ERROR'))
    with (out/'lab4_final_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'lab4_final_evidence.json').write_text(json.dumps(evidence,indent=2,ensure_ascii=False),encoding='utf-8')
    rag=[r for r in rows if r['retrieval_hit']!='N/A']
    summary={'mode':os.getenv('SORTSMART_MODE','offline'),'cases':len(rows),'route_correct':sum(r['expected_route']==r['predicted_route'] for r in rows),'retrieval_hit_at_3':sum(r['retrieval_hit'] for r in rag)/len(rag) if rag else None,'human_review':'pending'}
    (out/'lab4_final_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    main()

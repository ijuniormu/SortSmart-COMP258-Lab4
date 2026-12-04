"""Compare source retrieval on validation questions, not final test cases."""
import json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.rag.retriever import LocalRetriever
QUESTIONS=[('What materials can SortSmart classify?','sortsmart_user_guide.md'),('How do I upload a photo to SortSmart?','sortsmart_user_guide.md'),('Can the classifier make mistakes?','sortsmart_user_guide.md'),('What does prediction confidence mean?','sortsmart_user_guide.md'),('How should I prepare a glass jar for recycling?','waste_sorting_guide.md'),('Can dirty paper go in recycling?','waste_sorting_guide.md'),('How should I dispose of plastic containers?','waste_sorting_guide.md'),('Do recycling rules vary by municipality?','waste_sorting_guide.md')]
report={}
for setting in ('setting_a','setting_b'):
    retriever=LocalRetriever(setting)
    rows=[]
    for question,expected in QUESTIONS:
        hits=retriever.search(question,k=3)
        rows.append({'question':question,'expected_source':expected,'hit_at_1':bool(hits and Path(hits[0]['source']).name==expected),'hit_at_3':any(Path(h['source']).name==expected for h in hits),'retrieved':hits})
    report[setting]={'chunks':len(retriever.chunks),'dimension':retriever.index.d,'model':retriever.metadata['model'],'hit_at_1':sum(r['hit_at_1'] for r in rows)/len(rows),'hit_at_3':sum(r['hit_at_3'] for r in rows)/len(rows),'rows':rows}
report['document_words']={p.name:len(p.read_text(encoding='utf-8').split()) for p in (ROOT/'knowledge_base').glob('*.md')}
out=ROOT/'outputs/lab4_retrieval_validation.json';out.parent.mkdir(exist_ok=True);out.write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({k:{a:b for a,b in v.items() if a!='rows'} for k,v in report.items()},indent=2))

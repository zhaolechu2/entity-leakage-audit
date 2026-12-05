from pathlib import Path
import json, re

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'MANUSCRIPT_FINAL.md'
t=P.read_text(encoding='utf-8')
abstract=t.split('## Abstract',1)[1].split('**Keywords:**',1)[0]
refs=t.split('## References',1)[1]
entries=re.findall(r'^\d+\. .+',refs,re.M)
body=t.split('## References')[0]
nums=[]
for block in re.findall(r'\[([0-9,\-– ]+)\]',body):
    for part in re.split(r'\s*,\s*',block):
        if re.search(r'[-–]',part):
            a,b=map(int,re.split(r'[-–]',part)); nums.extend(range(a,b+1))
        elif part.strip().isdigit(): nums.append(int(part))
if '### Scientific contribution' in t:
    contrib=t.split('### Scientific contribution',1)[1].split('**Keywords:**',1)[0].strip()
else:
    background=t.split('## Background',1)[1].split('## Methods',1)[0].strip()
    contrib=background.split('\n\n')[-1]
report={
 'abstract_words':len(re.findall(r"\b[\w'-]+\b",abstract)),
 'main_words_before_references':len(re.findall(r"\b[\w'-]+\b",body)),
 'reference_count':len(entries),
 'references_without_doi':[i+1 for i,e in enumerate(entries) if 'doi:' not in e.lower()],
 'citation_first_seen':list(dict.fromkeys(nums)),
 'max_citation':max(nums),
 'integrated_contribution_sentence_count':len(re.split(r'(?<=[.!?])\s+',contrib)),
}
out_dir=ROOT/'phase9_reviewer_diagnostics'
out_dir.mkdir(parents=True,exist_ok=True)
(out_dir/'final_submission_text_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))

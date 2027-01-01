import hashlib,json
from pathlib import Path
base=Path(__file__).resolve().parents[1]
m=json.loads((base/'00_说明与清单/文件_SHA256.json').read_text(encoding='utf-8'))
bad=[]
for rel,d in m.items():
 p=base/rel
 if not p.is_file() or p.stat().st_size!=d['bytes']:
  bad.append(rel);continue
 with p.open('rb') as f:
  if hashlib.file_digest(f,'sha256').hexdigest()!=d['sha256']:bad.append(rel)
for f in bad:print(f)
print(f'{len(m)-len(bad)}/{len(m)} OK')
raise SystemExit(bool(bad))

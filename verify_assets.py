from pathlib import Path
import argparse, hashlib, json
p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args()
m=json.loads((a.folder/'ASSET_MANIFEST.json').read_text('utf-8'))
for name,v in m.items():
    f=a.folder/name
    if not f.is_file() or f.stat().st_size!=v['bytes'] or hashlib.sha256(f.read_bytes()).hexdigest()!=v['sha256']:
        raise SystemExit('Mismatch: '+name)
print('Verified',len(m),'files')

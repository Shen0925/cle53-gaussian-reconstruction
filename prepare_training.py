from pathlib import Path
import argparse, shutil
p=argparse.ArgumentParser();p.add_argument('assets',type=Path);p.add_argument('destination',type=Path);p.add_argument('--init-ply',type=Path);a=p.parse_args()
if a.destination.exists():raise SystemExit('Choose a new destination to preserve existing results.')
shutil.copytree(a.assets/'training',a.destination)
if a.init_ply:shutil.copy2(a.init_ply,a.destination/'init.ply')
print('Prepared:',a.destination)

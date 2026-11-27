from pathlib import Path
import json, shutil
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation, Slerp

W = Path(__file__).resolve().parent
meta = json.loads((W / 'cameras.json').read_text('utf-8'))
dest = W / 'data_qa'
(dest / 'images').mkdir(parents=True, exist_ok=True)
(dest / 'sparse/0').mkdir(parents=True, exist_ok=True)
views = [dict(v, kind='fitted_camera') for v in meta['views']]
for i in [0, 4, 9, 13, 18, 22, 27, 31]:
    a, b = meta['views'][i], meta['views'][(i+1) % 36]
    v = dict(a)
    v['position'] = ((np.array(a['position']) + b['position']) / 2).tolist()
    v['quaternion'] = Slerp([0, 1], Rotation.from_quat([a['quaternion'], b['quaternion']]))([.5]).as_quat()[0].tolist()
    v.update(name=f'novel_yaw_{i+1:02d}.png', kind='novel_yaw', source_name=a['name'])
    views.append(v)
for i in [5, 23]:
    a = meta['views'][i]
    for deg in [-3, 3]:
        v = dict(a)
        r = Rotation.from_quat(a['quaternion'])
        delta = Rotation.from_rotvec(r.apply([1, 0, 0]) * np.deg2rad(deg))
        v['position'] = (np.array(meta['target']) + delta.apply(np.array(a['position']) - meta['target'])).tolist()
        v['quaternion'] = (delta * r).as_quat().tolist()
        v.update(name=f'novel_height_{i+1:02d}_{deg:+d}.png', kind='novel_height', source_name=a['name'])
        views.append(v)

cam = views[0]
(dest / 'sparse/0/cameras.txt').write_text(f"1 SIMPLE_PINHOLE {cam['width']} {cam['height']} {cam['fx']} {cam['cx']} {cam['cy']}\n", 'ascii')
lines = []
manifest = []
for i, v in enumerate(views):
    for j, (pose, label) in enumerate([(v, 'eval'), (meta['views'][0], 'dummy')]):
        n = 2*i + j + 1
        name = f'{n:03d}_{label}_{v["name"]}'
        rwc = Rotation.from_quat(pose['quaternion']).as_matrix() @ np.diag([1, -1, -1])
        rcw = rwc.T
        t = -rcw @ pose['position']
        qxyzw = Rotation.from_matrix(rcw).as_quat()
        vals = [*qxyzw[[3, 0, 1, 2]], *t]
        lines.extend([f'{n} ' + ' '.join(f'{x:.17g}' for x in vals) + f' 1 {name}', ''])
        source = pose.get('source_name', pose['name'])
        shutil.copy2(W/'rgba'/source, dest/'images'/name)
        if j == 0:
            manifest.append(dict(v, render_name=name))
(dest/'sparse/0/images.txt').write_text('\n'.join(lines)+'\n', 'ascii')
(dest/'sparse/0/points3D.txt').write_text('# Gaussian initialization is loaded from init.ply\n', 'ascii')
rec = pycolmap.Reconstruction(dest/'sparse/0')
assert rec.num_reg_images() == 2*len(views)
rec.write(dest/'sparse/0')
shutil.copy2(W/'runs/final/export_16000.ply', dest/'init.ply')
(W/'qa_views.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), 'utf-8')
(W/'runs/final_qa').mkdir(exist_ok=True)
print(json.dumps(dict(cameras=rec.num_reg_images(), eval_views=len(views), fitted=36, novel=len(views)-36)))

from pathlib import Path
import json, shutil, math, ctypes
import numpy as np
import pycolmap as pc
from PIL import Image
from scipy.spatial.transform import Rotation

W=Path(__file__).resolve().parent
spec=json.loads((W/'input.json').read_text('utf-8'))
report=json.loads((W/'sfm/baseline/report.json').read_text('utf-8'))[0]
assert report['registered']==36 and report['reprojection_error']<2
assert 340<report['orbit_span_deg']<360 and report['radius_cv']<.05
assert min(report['adjacent_orbit_angles_deg'])>5 and max(report['adjacent_orbit_angles_deg'])<15
rec=pc.Reconstruction(W/'sfm/baseline/0')
heldout={'001.png','010.png','019.png','028.png'}
rgb={n:np.asarray(Image.open(W/'rgba'/n).convert('RGBA')) for n in report['names']}
deleted=[]
for pid,p in list(rec.points3D.items()):
    if len(p.track.elements)<3 or p.error>2:
        rec.delete_point3D(pid);deleted.append(pid);continue
    colors=[]
    for e in p.track.elements:
        im=rec.images[e.image_id]
        if im.name in heldout:continue
        x,y=im.points2D[e.point2D_idx].xy;ar=rgb[im.name]
        xx=np.clip(int(x),0,ar.shape[1]-1);yy=np.clip(int(y),0,ar.shape[0]-1)
        if ar[yy,xx,3]>240:colors.append(ar[yy,xx,:3])
    if colors:p.color=np.rint(np.median(colors,axis=0)).astype(np.uint8)
views=[];ups=[];A=[];b=[]
for im in sorted((im for im in rec.images.values() if im.has_pose),key=lambda x:x.name):
    c=rec.cameras[im.camera_id];mat=im.cam_from_world().matrix();rot=mat[:,:3].T;pos=im.projection_center()
    up=rot@np.array([0,-1,0]);ups.append(up)
    fwd=rot@np.array([0,0,1]);aa=np.eye(3)-np.outer(fwd,fwd);A.append(aa);b.append(aa@pos)
    views.append(dict(name=im.name,seq=int(im.name[:3])-1,position=pos.tolist(),
                      quaternion=Rotation.from_matrix(rot@np.diag([1,-1,-1])).as_quat().tolist(),
                      fov=math.degrees(2*math.atan(c.height/(2*c.focal_length_y))),
                      fx=float(c.focal_length_x),fy=float(c.focal_length_y),
                      cx=float(c.principal_point_x),cy=float(c.principal_point_y),
                      width=c.width,height=c.height,appearance_split='eval' if im.name in heldout else 'train'))
up=np.mean(ups,axis=0);up/=np.linalg.norm(up)
target=np.linalg.solve(np.sum(A,axis=0),np.sum(b,axis=0))
radius=np.mean([np.linalg.norm(np.array(v['position'])-target) for v in views])
meta=dict(title='Mercedes-AMG CLE 53 · 哑光石墨灰',source='懂车帝',views=views,
          up=up.tolist(),target=target.tolist(),orbit_radius=float(radius),sfm=report,
          init_points=rec.num_points3D(),initialization_filter='Tracks>=3 and point reprojection error<=2 pixels',
          appearance_eval_names=sorted(heldout),
          validation_scope='四张图不参与第一轮高斯外观优化；相机和稀疏几何使用全部36图。初始化点RGB不使用这四张图，不属于完全独立的几何测试。')
for label in ['data_holdout','data_final']:
    data=W/label;(data/'images').mkdir(parents=True,exist_ok=True);(data/'sparse/0').mkdir(parents=True,exist_ok=True)
    for v in views:shutil.copy2(W/'rgba'/v['name'],data/'images'/v['name'])
    rec.write(data/'sparse/0')
    (data/'cameras.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),'utf-8')
(W/'cameras.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),'utf-8')
(W/'runs/holdout').mkdir(parents=True,exist_ok=True)
(W/'runs/final').mkdir(parents=True,exist_ok=True)
rec.export_PLY(W/'sfm/filtered_points.ply')
short=ctypes.windll.kernel32.GetShortPathNameW
for p in [W,W/'sfm/baseline/0',W/'data_holdout',W/'data_final']:
    buf=ctypes.create_unicode_buffer(32768);n=short(str(p),buf,len(buf));print('SHORT_PATH',str(p),buf.value if n else None,flush=True)
print(json.dumps(dict(cameras=36,init_points=rec.num_points3D(),filtered_points=len(deleted),
                      width=spec['width'],height=spec['height'],target=meta['target'],radius=radius),ensure_ascii=False),flush=True)

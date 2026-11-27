from pathlib import Path
from PIL import Image, ImageFilter
import json, os, sys, time, hashlib
import numpy as np
import pycolmap as pc

ROOT=Path(__file__).resolve().parents[2]
W=Path(__file__).resolve().parent
SOURCE=Path('D:/CLE53/images')
NAMES=[f'{i:03d}.png' for i in range(1,37)]
LIB=ROOT/'work/library-reconstruction'
os.environ['TORCH_HOME']=str(LIB/'environment/torch_home')
sys.path.insert(0,str(next((LIB/'environment/lightglue-source').glob('LightGlue-*'))))
import torch
from lightglue import ALIKED, LightGlue

def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),'utf-8')

def prepare():
    imgs={n:Image.open(SOURCE/n).convert('RGBA') for n in NAMES}
    boxes=[im.getchannel('A').getbbox() for im in imgs.values()]
    box=(max(0,min(b[0] for b in boxes)-24),max(0,min(b[1] for b in boxes)-24),
         min(2048,max(b[2] for b in boxes)+24),min(1365,max(b[3] for b in boxes)+24))
    for sub in ['rgb','rgba','masks','features','sfm']:(W/sub).mkdir(parents=True,exist_ok=True)
    sources=[]
    for n,im in imgs.items():
        cut=im.crop(box);cut.save(W/'rgba'/n)
        bg=Image.new('RGBA',cut.size,(0,0,0,255));bg.alpha_composite(cut);bg.convert('RGB').save(W/'rgb'/n)
        mask=Image.fromarray(np.uint8(np.asarray(cut.getchannel('A'))>250)*255).filter(ImageFilter.MinFilter(7))
        mask.save(W/'masks'/(n+'.png'))
        sources.append(dict(name=n,source=str(SOURCE/n),sha256=hashlib.sha256((SOURCE/n).read_bytes()).hexdigest()))
    spec=dict(source='懂车帝2026款AMG CLE53哑光石墨灰环视图',source_page='https://www.dongchedi.com/auto/series/6051',
              crop=list(box),width=box[2]-box[0],height=box[3]-box[1],
              camera_initial=[2457.6,1024-box[0],682.5-box[1]],images=sources,
              note='36张原始环视图；统一裁切和透明度掩膜，不生成、不补画、不混用汽车之家或其他车辆照片。')
    save(W/'input.json',spec);print('PREPARED',spec['crop'],spec['width'],spec['height'],flush=True)
    return spec

def features():
    torch.set_num_threads(4);torch.manual_seed(42)
    extractor=ALIKED(model_name='aliked-n16',max_num_keypoints=8192,detection_threshold=.04).eval().cuda()
    with torch.inference_mode():
        for n in NAMES:
            dest=W/'features'/(n+'.pt')
            if dest.exists():continue
            rgb=torch.from_numpy(np.asarray(Image.open(W/'rgb'/n),dtype=np.float32).copy()/255).permute(2,0,1).cuda()
            feat=extractor.extract(rgb,resize=1600)
            xy=feat['keypoints'][0].cpu().numpy();uv=np.rint(xy).astype(int)
            mask=np.asarray(Image.open(W/'masks'/(n+'.png')))
            good=(uv[:,0]>=0)&(uv[:,0]<mask.shape[1])&(uv[:,1]>=0)&(uv[:,1]<mask.shape[0])
            keep=np.zeros_like(good);keep[good]=mask[uv[good,1],uv[good,0]]>127
            kt=torch.from_numpy(keep).cuda()
            for k in ['keypoints','descriptors','keypoint_scores']:
                if k in feat:feat[k]=feat[k][:,kt]
            torch.save({k:v.cpu() for k,v in feat.items()},dest)
            print('FEATURE',n,int(keep.sum()),flush=True)

def matching(spec):
    folder=W/'sfm';dbpath=folder/'database.db'
    if (folder/'matched.json').exists():return dbpath
    if not dbpath.exists():
        reader=pc.ImageReaderOptions();reader.camera_model='SIMPLE_PINHOLE'
        reader.camera_params=','.join(map(str,spec['camera_initial']))
        opts=pc.FeatureExtractionOptions();opts.max_image_size=800;opts.num_threads=4;opts.use_gpu=False
        opts.sift.max_num_features=512
        pc.extract_features(dbpath,W/'rgb',camera_mode=pc.CameraMode.SINGLE,reader_options=reader,extraction_options=opts,device=pc.Device.cpu)
    db=pc.Database.open(dbpath);ims=sorted(db.read_all_images(),key=lambda im:im.name)
    assert len(ims)==36
    ids={im.name:im.image_id for im in ims}
    db.clear_keypoints();db.clear_descriptors();db.clear_matches();db.clear_two_view_geometries()
    feats={n:{k:v.cuda() for k,v in torch.load(W/'features'/(n+'.pt'),weights_only=True).items()} for n in NAMES}
    for n in NAMES:db.write_keypoints(ids[n],(feats[n]['keypoints'][0].cpu().numpy()+.5).astype(np.float32))
    matcher=LightGlue(features='aliked',depth_confidence=-1,width_confidence=-1,filter_threshold=.1,mp=True).eval().cuda()
    pairs=[(a,b) for i,a in enumerate(NAMES) for j,b in enumerate(NAMES) if j>i and min(j-i,36-(j-i))<=5]
    counts=[]
    with torch.inference_mode():
        for i,(a,b) in enumerate(pairs):
            match=matcher({'image0':feats[a],'image1':feats[b]})['matches'][0].cpu().numpy().astype(np.uint32)
            db.write_matches(ids[a],ids[b],match);counts.append(dict(a=a,b=b,matches=len(match)))
            if i%10==0 or i==len(pairs)-1:print('MATCH',i+1,'/',len(pairs),a,b,len(match),flush=True)
    db.close();pf=folder/'pairs.txt';pf.write_text('\n'.join(a+' '+b for a,b in pairs),'utf-8')
    geom=pc.TwoViewGeometryOptions();geom.compute_relative_pose=True;geom.ransac.random_seed=42
    geom.ransac.max_error=2.;geom.min_num_inliers=30;geom.min_inlier_ratio=.25
    pc.verify_matches(dbpath,pf,options=geom)
    db=pc.Database.open(dbpath);verified=[]
    for a,b in pairs:
        v=db.read_two_view_geometry(ids[a],ids[b]);verified.append(dict(a=a,b=b,inliers=len(v.inlier_matches),config=str(v.config)))
    db.close();save(folder/'matched.json',dict(raw=counts,verified=verified));return dbpath

def analyze(rec,index):
    cams=sorted((im for im in rec.images.values() if im.has_pose),key=lambda im:im.name)
    xyz=np.array([im.projection_center() for im in cams]);mean=xyz.mean(0)
    _,_,vv=np.linalg.svd(xyz-mean);q=(xyz-mean)@vv[:2].T
    ang=np.unwrap(np.arctan2(q[:,1],q[:,0]));steps=np.diff(ang)*180/np.pi;r=np.linalg.norm(q,axis=1)
    tracks=[len(p.track.elements) for p in rec.points3D.values()]
    return dict(index=index,registered=rec.num_reg_images(),points=rec.num_points3D(),
                reprojection_error=rec.compute_mean_reprojection_error(),
                tracks_at_least_3=sum(n>=3 for n in tracks),mean_track_length=float(np.mean(tracks)),
                camera_params=[list(c.params) for c in rec.cameras.values()],
                names=[im.name for im in cams],orbit_span_deg=float(abs(ang[-1]-ang[0])*180/np.pi),
                adjacent_orbit_angles_deg=steps.tolist(),radius_cv=float(np.std(r)/np.mean(r)),
                plane_rms_relative=float(np.sqrt(np.mean(((xyz-mean)@vv[2])**2))/np.mean(r)),
                camera_centers=xyz.tolist())

def mapping(dbpath,spec,label='baseline'):
    opts=pc.IncrementalPipelineOptions();opts.num_threads=4;opts.random_seed=42
    opts.max_runtime_seconds=180;opts.min_model_size=6;opts.max_num_models=1
    opts.mapper.init_min_tri_angle=3;opts.mapper.init_min_num_inliers=50
    opts.mapper.abs_pose_min_num_inliers=30;opts.mapper.abs_pose_min_inlier_ratio=.25
    opts.structure_less_registration_fallback=False;opts.ba_refine_extra_params=False
    opts.min_focal_length_ratio=.5;opts.max_focal_length_ratio=8
    opts.triangulation.ignore_two_view_tracks=False
    dest=W/'sfm'/label;dest.mkdir(exist_ok=True)
    result=pc.incremental_mapping(dbpath,W/'rgb',dest,options=opts)
    reports=[]
    for index,rec in result.items():
        report=analyze(rec,index);reports.append(report);rec.export_PLY(dest/f'points_{index}.ply')
    save(dest/'report.json',reports);print('SFM_RESULT',json.dumps(reports,ensure_ascii=False),flush=True)

if __name__=='__main__':
    mode=sys.argv[1] if len(sys.argv)>1 else 'all'
    spec=prepare() if mode in ['all','prepare'] else json.loads((W/'input.json').read_text('utf-8'))
    if mode in ['all','features']:features()
    if mode in ['all','match']:dbpath=matching(spec)
    else:dbpath=W/'sfm/database.db'
    if mode in ['all','map']:mapping(dbpath,spec)

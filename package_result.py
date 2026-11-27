from pathlib import Path
import base64, gzip, hashlib, io, json, shutil, zipfile
from datetime import datetime, timezone, timedelta
import numpy as np
import pycolmap
from PIL import Image, ImageDraw, ImageFont

W = Path(__file__).resolve().parent
ROOT = W.parent.parent
OUT = ROOT/'outputs/CLE53_懂车帝_三维重建'
OUT.mkdir(parents=True, exist_ok=True)
meta = json.loads((W/'cameras.json').read_text('utf-8'))
integrity = json.loads((W/'final_integrity.json').read_text('utf-8'))
holdout = json.loads((W/'holdout_evaluation.json').read_text('utf-8'))
spec = json.loads((W/'input.json').read_text('utf-8'))
qa = json.loads((W/'qa_views.json').read_text('utf-8'))
raw = (W/'runs/final/export_16000.ply').read_bytes()
assert integrity['source_hashes_unchanged'] and integrity['finite_parameters']
assert hashlib.sha256(raw).hexdigest() == integrity['sha256']

def b64(x): return base64.b64encode(x).decode('ascii')
def image_uri(path, width, fmt='JPEG'):
    im=Image.open(path).convert('RGBA')
    bg=Image.new('RGBA',im.size,(0,0,0,255));bg.alpha_composite(im);im=bg.convert('RGB')
    im.thumbnail((width,10000))
    buf=io.BytesIO();im.save(buf,format=fmt,quality=90 if width>300 else 78)
    return 'data:image/'+('jpeg' if fmt=='JPEG' else 'webp')+';base64,'+b64(buf.getvalue())

data={k:meta[k] for k in ['up','target','orbit_radius']}
data.update(splats=200000,steps=16000,ply_gzip=b64(gzip.compress(raw,compresslevel=6,mtime=0)),views=[])
rec=pycolmap.Reconstruction(W/'data_final/sparse/0')
points=list(rec.points3D.values())
data['points']=np.array([p.xyz for p in points]).round(7).flatten().tolist()
data['colors']=(np.array([p.color for p in points])/255).round(5).flatten().tolist()
for i,v in enumerate(meta['views']):
    data['views'].append(dict(v,photo=image_uri(W/'rgba'/v['name'],1600),thumbnail=image_uri(W/'rgba'/v['name'],240),fitted=image_uri(W/'runs/final_qa/eval_16001'/qa[i]['render_name'],1600)))
vendor=ROOT/'work/library-reconstruction/viewer/vendor'
modules={'three/core':(vendor/'three.core.js').read_text('utf-8'),'three':(vendor/'three.module.js').read_text('utf-8').replace("'./three.core.js'","'three/core'"),'three/addons/controls/OrbitControls.js':(vendor/'OrbitControls.js').read_text('utf-8'),'three/addons/postprocessing/Pass.js':(vendor/'Pass.js').read_text('utf-8'),'@sparkjsdev/spark':(vendor/'spark.module.js').read_text('utf-8'),'app':(W/'viewer.js').read_text('utf-8')}
boot='<script id="dataset" type="application/json">'+json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')+'</script><script id="modules" type="application/json">'+json.dumps({k:b64(v.encode()) for k,v in modules.items()})+'</script>'+'''
<script>
window.RECON_DATA=JSON.parse(document.getElementById('dataset').textContent);document.getElementById('dataset').remove();const bundles=JSON.parse(document.getElementById('modules').textContent);document.getElementById('modules').remove();const urls={};for(const[k,v]of Object.entries(bundles)){urls[k]=URL.createObjectURL(new Blob([Uint8Array.from(atob(v),c=>c.charCodeAt(0))],{type:'text/javascript'}));}const imports={...urls};delete imports.app;const map=document.createElement('script');map.type='importmap';map.textContent=JSON.stringify({imports});document.head.append(map);import(urls.app).catch(e=>{document.getElementById('loadingText').textContent='初始化失败：'+e.message;window.__cle53={status:'error',errors:[String(e)]};console.error(e)});
</script>'''
html=(W/'shell.html').read_text('utf-8').replace('<!--BOOTSTRAP-->',boot)
html=html.replace('<head>','<head>\n<!--\n'+(W/'THIRD_PARTY_NOTICES.txt').read_text('utf-8')+'\n-->\n',1)
(OUT/'打开三维模型.html').write_text(html,'utf-8')
shutil.copy2(W/'runs/final/export_16000.ply',OUT/'CLE53_懂车帝_哑光石墨灰_200k.ply')
shutil.copy2(W/'holdout_comparison.jpg',OUT/'第一轮_四个留出角度对照.jpg')
shutil.copy2(W/'final_qa_contact.jpg',OUT/'最终模型_环绕及新视角检查.jpg')
shutil.copy2(W/'THIRD_PARTY_NOTICES.txt',OUT/'THIRD_PARTY_NOTICES.txt')
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',21)
poster=Image.new('RGB',(1600,650),'#101419');d=ImageDraw.Draw(poster)
for j,i in enumerate([0,13,18,27]):
    im=Image.open(W/'runs/final_qa/eval_16001'/qa[i]['render_name']).convert('RGB');im.thumbnail((790,270))
    x=(j%2)*800;y=(j//2)*325;poster.paste(im,(x,y+43));d.text((x+18,y+12),['前侧','右侧','后侧','左后侧'][j]+' · 最终高斯模型渲染',font=font,fill='#d7dbe1')
poster.save(OUT/'模型预览.jpg',quality=93)

for folder in ['复训数据/images','复训数据/sparse/0','记录']:(OUT/folder).mkdir(parents=True,exist_ok=True)
for v in meta['views']:shutil.copy2(W/'rgba'/v['name'],OUT/'复训数据/images'/v['name'])
for p in (W/'data_final/sparse/0').iterdir():
    if p.is_file():shutil.copy2(p,OUT/'复训数据/sparse/0'/p.name)
for name in ['input.json','cameras.json','holdout_evaluation.json','final_integrity.json','qa_views.json','training_config.json','viewer_verification.json']:
    shutil.copy2(W/name,OUT/'记录'/name)
shutil.copy2(W/'sfm/baseline/report.json',OUT/'记录/SfM报告.json')
for name in ['reconstruct.py','stage.py','prepare_qa.py','viewer.js','shell.html','package_result.py']:
    shutil.copy2(W/name,OUT/'记录'/name)
for name in ['holdout','final','final_qa']:
    shutil.copy2(W/f'runs/{name}/brush.log',OUT/f'记录/{name}_brush.log')

report={
 'created_at':datetime.now(timezone(timedelta(hours=8))).isoformat(),
 'subject':'Mercedes-AMG CLE 53 Coupé / 哑光石墨灰',
 'source':spec['source'],'source_page':spec['source_page'],
 'source_count':36,'source_unchanged':integrity['source_hashes_unchanged'],
 'crop':spec['crop'],'training_image_size':[spec['width'],spec['height']],
 'camera_pipeline':'ALIKED-n16 + LightGlue + pycolmap 4.2.1 incremental SfM; circular 5-neighbor matching',
 'registered_cameras':36,'sfm_points_before_filter':11123,'initialization_points':7635,
 'mean_reprojection_error_px':meta['sfm']['reprojection_error'],
 'gaussian_training':'Brush v0.3.0, Vulkan, SH degree 3, alpha masks; first stage 8000 steps / 180000 splats; all-36 refinement 8000 additional steps / 200000 splats. Gaussian parameters initialized from checkpoint, optimizer state restarted.',
 'total_steps':16000,'gaussians':200000,'ply_sha256':integrity['sha256'],
 'appearance_validation':holdout,
 'final_render_checks':{'fitted_views':36,'novel_horizontal':8,'novel_vertical':4,'method':integrity['render_check']},
 'limits':['Single mostly horizontal orbit; no complete interior or underside coverage.','Glass, reflections, thin spokes and occluded boundaries can ghost.','No metric scale calibration. Gaussian PLY is not a CAD surface mesh.'],
 'viewer':'Self-contained HTML, Three.js + Spark; source photos are displayed only in the explicitly labeled comparison dialog.'
}
(OUT/'记录/重建报告.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf-8')
readme=f'''奔驰 AMG CLE 53 · 哑光石墨灰 · 三维高斯重建

打开方式
直接双击“打开三维模型.html”，使用 Edge 或 Chrome 打开。页面包含模型与查看器依赖，无需联网、安装插件或启动服务器。首次打开需稍等模型解码。
拖动旋转，滚轮缩放，右键平移。“自动环绕”沿估计相机路径连续移动。“复位”回到初始角度。“原图对照”单独显示静态原图与最终模型同相机渲染，主视窗为实时三维。

本次结果
素材：懂车帝同一车辆 36 张 RGBA 环视图片，不使用汽车之家图像。原图 SHA-256 全部复核一致。
图像：2048×1365 原始图片，统一裁切到1914×637，保留透明蒙版，没有生成式补全或放大。
相机：ALIKED-n16 + LightGlue + COLMAP/pycolmap；36/36 注册成功；11,123个稀疏点，过滤后7,635个初始化点；平均重投影误差约1.11像素。
模型：Brush v0.3.0 三维高斯泼溅，SH degree 3，累计16,000步，200,000个高斯点。第一轮8,000步后，用全部36张图片追加8,000步精修；参数从上一阶段初始化，优化器状态重新开始。
验证：第一轮32张外观训练、4张外观留出，平均车身区域PSNR25.41dB、SSIM0.921。相机与几何仍使用全部36图，因此是外观留出验证。最终全图模型另检查了36个拍摄位置、8个水平插值位置及4个上下偏转3°位置。

文件
打开三维模型.html：独立离线交互查看器。
CLE53_懂车帝_哑光石墨灰_200k.ply：最终高斯模型，可用Brush等高斯查看器打开，或作为后续优化初始模型。
模型预览.jpg：最终模型四角度渲染。
第一轮_四个留出角度对照.jpg：第一轮外观留出检查；对应数据在记录/holdout_evaluation.json。
最终模型_环绕及新视角检查.jpg：最终模型部分拍摄角度与新视角渲染。
复训数据/：36张裁切RGBA训练图及COLMAP稀疏模型。全图继续优化时可将最终PLY复制为该目录的init.ply；要保留这里的最终成品，请在新的训练目录中进行。
记录/：相机、源文件SHA-256、SfM报告、训练日志和脚本。脚本记录了此次本机目录布局，移机复现需修改路径并准备依赖。

适用范围
适合车身水平360°环绕与小幅上下观察。玻璃反射、细轮辐、遮挡边缘可见少量重影；完整内饰、底盘和大幅俯视没有足够素材。模型没有真实尺度标定，PLY为高斯表示，不是CAD网格，不能直接用于精确测量或制造。

来源与工具
图片：https://www.dongchedi.com/auto/series/6051
COLMAP：https://colmap.github.io/
LightGlue：https://github.com/cvg/LightGlue
Brush：https://github.com/ArthurBrussee/brush
Three.js：https://threejs.org/
Spark：https://sparkjs.dev/
查看器内保留了第三方模块自带的版权声明。

最终PLY SHA-256：{integrity['sha256']}
'''
(OUT/'使用说明.txt').write_text(readme,'utf-8-sig')
manifest={str(p.relative_to(OUT)).replace('\\','/'):{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='文件校验.json'}
(OUT/'文件校验.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),'utf-8')
print(json.dumps(dict(output=str(OUT),html_bytes=(OUT/'打开三维模型.html').stat().st_size,ply_bytes=len(raw),files=len(manifest)),ensure_ascii=False),flush=True)

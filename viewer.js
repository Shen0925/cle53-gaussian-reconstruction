import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {SparkRenderer, SplatMesh} from '@sparkjsdev/spark';

const D=window.RECON_DATA, $=s=>document.querySelector(s), stage=$('#stage');
window.__cle53={status:'loading',errors:[]};
const renderer=new THREE.WebGLRenderer({antialias:false,preserveDrawingBuffer:true});
renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));renderer.setClearColor('#000000');
renderer.domElement.setAttribute('aria-label','CLE 53 高斯泼溅三维模型，可拖动旋转，滚轮缩放');
stage.prepend(renderer.domElement);
const scene=new THREE.Scene(), camera=new THREE.PerspectiveCamera(7,3,.01,100);
const spark=new SparkRenderer({renderer,accumExtSplats:true,sortRadial:false,preBlurAmount:.3,blurAmount:0,maxStdDev:Math.sqrt(2*Math.log(255)),minAlpha:1/255});
scene.add(spark);
camera.up.fromArray(D.up);
const controls=new OrbitControls(camera,renderer.domElement);
controls.enableDamping=false;controls.enablePan=true;controls.rotateSpeed=.35;
controls.minDistance=D.orbit_radius*.45;controls.maxDistance=D.orbit_radius*2;
let index=0, playing=false, phase=0, mesh, cloud, ready=false, currentView=D.views[0];
const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
async function plyBytes(){return new Uint8Array(await new Response(new Blob([bytes(D.ply_gzip)]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());}

function projection(){
 const r=stage.getBoundingClientRect(),v=currentView,s=Math.min(r.width/v.width,r.height/v.height),ox=(r.width-v.width*s)/2,oy=(r.height-v.height*s)/2,n=camera.near,f=camera.far;
 camera.aspect=r.width/r.height;
 camera.projectionMatrix.set(2*v.fx*s/r.width,0,1-2*(v.cx*s+ox)/r.width,0,0,2*v.fy*s/r.height,2*(v.cy*s+oy)/r.height-1,0,0,0,-(f+n)/(f-n),-2*f*n/(f-n),0,0,-1,0);
 camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
}
function resize(){const r=stage.getBoundingClientRect();if(r.width<1||r.height<1)return;renderer.setSize(r.width,r.height);projection();}
new ResizeObserver(resize).observe(stage);
function pause(){playing=false;$('#play').textContent='自动环绕';$('#play').setAttribute('aria-pressed','false');}
function pose(a,b=a,t=0){
 const p=new THREE.Vector3().fromArray(a.position).lerp(new THREE.Vector3().fromArray(b.position),t),q=new THREE.Quaternion().fromArray(a.quaternion).slerp(new THREE.Quaternion().fromArray(b.quaternion),t);
 currentView=a;camera.position.copy(p);camera.quaternion.copy(q);camera.updateMatrixWorld();
 const fwd=new THREE.Vector3(0,0,-1).applyQuaternion(q),depth=new THREE.Vector3().fromArray(D.target).sub(p).dot(fwd);
 controls.target.copy(p).addScaledVector(fwd,depth);projection();
}
function highlight(i){document.querySelectorAll('.view').forEach((e,k)=>e.classList.toggle('active',k===i));}
function choose(i){pause();index=(i+36)%36;phase=index;pose(D.views[index]);highlight(index);$('#angle').value=String(index*10);$('#pose').textContent=`拍摄位置 ${String(index+1).padStart(2,'0')} / 36`;}
for(const [i,v] of D.views.entries()){
 const button=document.createElement('button');button.className='view';button.title=`拍摄位置 ${i+1}，${i*10}°`;button.setAttribute('aria-label',button.title);
 button.innerHTML=`<img src="${v.thumbnail}" alt=""><span>${String(i+1).padStart(2,'0')}</span>`;button.onclick=()=>choose(i);$('#views').append(button);
}
$('#play').onclick=()=>{if(!ready)return;playing=!playing;$('#play').textContent=playing?'暂停环绕':'自动环绕';$('#play').setAttribute('aria-pressed',String(playing));};
$('#reset').onclick=()=>choose(0);
$('#prev').onclick=()=>choose(index-1);$('#next').onclick=()=>choose(index+1);
document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>choose(Number(b.dataset.view)));
$('#angle').oninput=e=>{pause();phase=Number(e.target.value)/10;const a=Math.floor(phase)%36,t=phase-Math.floor(phase);index=a;pose(D.views[a],D.views[(a+1)%36],t);highlight(a);$('#pose').textContent=`连续三维视角 · ${Math.round(Number(e.target.value))}°`;};
controls.addEventListener('start',()=>{pause();$('#pose').textContent='自由观察 · 双指或右键平移，滚轮缩放';});
$('#points').onclick=()=>{if(!ready)return;const show=!cloud.visible;cloud.visible=show;mesh.visible=!show;$('#points').textContent=show?'返回高斯模型':'查看稀疏点云';$('#mode').textContent=show?'稀疏几何 · 7,635 点':'实时三维 · Gaussian Splatting';};
function compare(){pause();const v=D.views[index];$('#original').src=v.photo;$('#fitted').src=v.fitted;$('#comparisonTitle').textContent=`位置 ${String(index+1).padStart(2,'0')} · 原始图片与最终模型`;$('#compareDialog').showModal();}
$('#compare').onclick=compare;$('#closeCompare').onclick=()=>$('#compareDialog').close();
$('#info').onclick=()=>$('#infoDialog').showModal();$('#closeInfo').onclick=()=>$('#infoDialog').close();
for(const dialog of document.querySelectorAll('dialog'))dialog.addEventListener('click',e=>{if(e.target===dialog)dialog.close();});
$('#download').onclick=async()=>{const u=URL.createObjectURL(new Blob([await plyBytes()],{type:'application/octet-stream'}));const a=document.createElement('a');a.href=u;a.download='CLE53_懂车帝_哑光石墨灰_200k.ply';a.click();setTimeout(()=>URL.revokeObjectURL(u),5000);};
window.addEventListener('keydown',e=>{if(document.querySelector('dialog[open]')||e.target.matches('input,button'))return;if(e.key==='ArrowRight')choose(index+1);if(e.key==='ArrowLeft')choose(index-1);if(e.code==='Space'){e.preventDefault();$('#play').click();}});
let last=0;
renderer.setAnimationLoop(time=>{const dt=Math.min((time-last)/1000,.1);last=time;if(!ready)return;if(playing){phase=(phase+dt*.75)%36;const i=Math.floor(phase);index=i;pose(D.views[i],D.views[(i+1)%36],phase-i);$('#angle').value=String(phase*10);$('#pose').textContent=`连续三维视角 · ${Math.round(phase*10)}°`;highlight(i);}renderer.render(scene,camera);});
window.addEventListener('error',e=>{window.__cle53.errors.push(e.message);$('#loading').hidden=false;$('#loadingText').textContent='显示遇到问题：'+e.message;});
async function start(){
 choose(0);resize();
 const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(D.points,3));g.setAttribute('color',new THREE.Float32BufferAttribute(D.colors,3));
 cloud=new THREE.Points(g,new THREE.PointsMaterial({size:.0025,vertexColors:true}));cloud.visible=false;scene.add(cloud);
 const raw=await plyBytes();mesh=new SplatMesh({fileBytes:raw,fileName:'cle53.ply',extSplats:true,lod:false});scene.add(mesh);await mesh.initialized;
 ready=true;window.__cle53.status='ready';window.__cle53.splats=D.splats;$('#loading').hidden=true;$('#status').textContent='模型已就绪 · 200,000 高斯点';document.querySelectorAll('[data-needs-model]').forEach(e=>e.disabled=false);
}
start().catch(e=>{window.__cle53.status='error';window.__cle53.errors.push(String(e));$('#loadingText').textContent='模型载入失败：'+e.message;});

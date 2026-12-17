(()=>{
"use strict";
const el=s=>document.querySelector(s), all=s=>Array.from(document.querySelectorAll(s));
const root=el('#method'),canvas=el('#scene'),ctx=canvas.getContext('2d');
const tabs=all('.pathbar button'), articles=all('.story article');
const reduced=matchMedia('(prefers-reduced-motion: reduce)');
const labels=[
 'Basketball example · Caption retrieval',
 'Selected frames from one clip · Frozen V-JEPA2 encoder',
 'One clip · 8 × 5 × 5 pooled tokens · Schematic',
 'Blue = video tokens · Orange = memory · Schematic',
];
const PI=Math.PI,{sin,cos,abs,max,min,sqrt,floor,round}=Math;
const clamp=t=>max(0,min(1,t)),smooth=t=>t*t*(3-2*t),s=(a,b,t)=>smooth(clamp((t-a)/(b-a)));
const mix=(a,b,t)=>a+(b-a)*t,lerp=(a,b,t)=>a.map((x,i)=>mix(x,b[i],t));
const BLUE='#1158dc',NAVY='#11223b',ORANGE='#f45c18',INK='#344d6a';
const palettes=['#095adb','#379afe','#103e9b','#5ebaf8','#0e75e6','#a2d8ff','#f36a25','#ffac48'];
const textures=['bank','ref0','ref1','ref2-v12'].map(name=>{
 const im=new Image();
 im.onload=()=>{if(net.hidden && active>=0 && active<2)draw(position,now);wake()};
 im.src='assets/'+name+'.jpg';
 return im;
});
const add=(a,b)=>a.map((x,i)=>x+b[i]);
function rotate(x,y,z,a,b){
 const xx=x*cos(a)+z*sin(a), zz=-x*sin(a)+z*cos(a);
 return [xx,y*cos(b)-zz*sin(b),y*sin(b)+zz*cos(b)]
}
function project(p){
 const f=1480/(1480-p[2]);return [p[0]*f,p[1]*f,f]
}
function line(points,color,w=1,opacity=1,dash=[]){
 if(opacity<.002)return;
 ctx.save();ctx.globalAlpha*=opacity;ctx.strokeStyle=color;ctx.lineWidth=w;ctx.lineJoin='round';ctx.lineCap='round';ctx.setLineDash(dash);
 ctx.beginPath();points.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.stroke();ctx.restore();
}
function dot(x,y,r,c,a=1){
 if(a<=0)return;ctx.save();ctx.globalAlpha*=a;ctx.fillStyle=c;ctx.beginPath();ctx.arc(x,y,r,0,PI*2);ctx.fill();ctx.restore()
}
function text(x,y,str,size,c=INK,alpha=1,align='center',weight=600){
 if(alpha<.001)return;
 ctx.save();ctx.globalAlpha*=alpha;ctx.font=weight+' '+size+'px "Segoe UI",sans-serif';ctx.textAlign=align;ctx.textBaseline='middle';ctx.fillStyle=c;ctx.fillText(str,x,y);ctx.restore()
}
function shade(x,y,w,h,o){
 ctx.save();ctx.translate(x,y);ctx.scale(w,h);
 const r=ctx.createRadialGradient(0,0,0,0,0,1);r.addColorStop(0,'rgba(30,66,121,'+o+')');r.addColorStop(1,'rgba(45,101,182,0)');
 ctx.fillStyle=r;ctx.fillRect(-1,-1,2,2);ctx.restore();
}
function path(x,y,w,h,r){
 ctx.beginPath();ctx.roundRect(x,y,w,h,r)
}
function photo(id,frame,c,w,h,yaw,tilt,al=1,border='#fff',roll=0,glow=0){
 if(al<.005)return;
 const image=textures[id],cols=id===0?4:5;
 const sw=id===0?288:512,sh=id===0?162:288;
 const sx=(frame%cols)*sw,sy=floor(frame/cols)*sh;
 const [x,y,z]=project(c);
 const u=rotate(1,0,0,yaw,tilt),v=rotate(0,1,0,yaw,tilt);
 ctx.save();ctx.globalAlpha*=al;
 ctx.translate(x,y);ctx.scale(z,z);ctx.rotate(roll);
 ctx.transform(u[0],u[1],v[0],v[1],0,0);
 const r=Math.min(20,w*.06);
 if(al>.14){
  ctx.shadowColor=glow?'rgba(26,89,208,.35)':'rgba(6,40,74,.25)';
  ctx.shadowBlur=glow?24:15;ctx.shadowOffsetY=10;
  path(-w/2,-h/2,w,h,r);ctx.fillStyle='#fff';ctx.fill();
  ctx.shadowBlur=ctx.shadowOffsetY=0;ctx.shadowColor='transparent';
 }
 path(-w/2,-h/2,w,h,r);ctx.clip();
 if(image.complete&&image.naturalWidth){
  const factor=Math.max(w/sw,h/sh),tw=w/factor,th=h/factor;
  ctx.drawImage(image,sx+(sw-tw)/2,sy+(sh-th)/2,tw,th,-w/2,-h/2,w,h);
 }
 ctx.lineWidth=glow?7:3;ctx.strokeStyle=border;ctx.stroke();
 ctx.restore()
}
const sprites=palettes.map(color=>{
 const a=document.createElement('canvas');a.width=a.height=48;
 const b=a.getContext('2d'),r=b.createRadialGradient(15,11,0,23,23,26);
 r.addColorStop(0,'#eefbff');r.addColorStop(.24,color);r.addColorStop(.68,color);
 r.addColorStop(1,color==='#f36a25'||color==='#ffac48'?'#b83506':'#0c387e');
 b.fillStyle=r;b.beginPath();b.arc(24,24,23,0,PI*2);b.fill();return a;
});
function beads(arr,alpha=1){
 ctx.save();arr.sort((a,b)=>a[2]-b[2]);
 for(const [x,y,z,r,i,a] of arr){
  const q=1480/(1480-z),rr=r*q;
  ctx.globalAlpha=alpha*a;ctx.drawImage(sprites[i],x*q-rr,y*q-rr,rr*2,rr*2);
 }
 ctx.restore()
}
function search(p,t){
 const f=s(.08,.47,p),g=s(.38,.93,p),a=1-s(.19,.58,p);
 const shift=sin(t*.6)*19;
 if(a>0){
  for(let j=-1;j<=1;j++)for(let i=-2;i<=2;i++){
   if(j===0&&abs(i)<=1)continue;
   const offset=shift*(j===-1?-1:1),k=(j+1)*5+(i+2);
   const theta=i*.31+offset*.0018;
   const pt=[(592*sin(theta)+offset*.3)*(1+f*.22),j*(170+f*88)+i*9-9,-185-54*i*i-f*210];
   photo(0,[6,1,9,2,12,11,14,10,5,7,0,3,15,13,4][k],pt,184,111,-theta*.63,.02,a*(abs(i)===2?.43:.69),'#fff',.043);
  }
 }
 for(const j of [-1,1]){
  const pt=[j*(298+f*112),j*22+sin(t+.7*j)*5,-114-f*154];
  photo(j===-1?1:2,floor((t*7+12+j*7)%30),pt,270,165,-j*.55,0,1-s(.22,.58,p),'#fff',j*.064);
 }
 if(p<.87){
  const frame=floor(mix((t*7+7)%30,8,s(.15,.55,p)));
  photo(3,frame,[mix(0,144,g),mix(0,47,g),mix(85,150,g)],mix(322,292,g),mix(190,267,g),.07*sin(t*.52)+g*.62,-.14*g,1-s(.45,.56,p),'#fff',-.048*(1-g),1);
 }
 if(p<.4){
  let q=.5+.49*sin(t*1.25);let x=(q-.5)*332;
  line([[x,-118],[x,118]],'#e7f5ff',7,.38*a);line([[x,-118],[x,118]],BLUE,2.8,a);dot(x,-119,5,BLUE,a);dot(x,119,5,BLUE,a)
 }
}
function encode(p,t){
 const show=s(.42,.84,p),h=s(1.05,1.55,p);
 if(show<.001||h>=1)return;
 const angle=.61+.085*sin(.69*t)+.12*h;
 for(let i=0;i<6;i++){
  const k=i/5;const frame=[1,4,7,10,13,16][i];
  const pt=[mix(123,(-288+515*k),show)*(1-.37*h),(-79+145*k)*show,(-179+318*k)*show];
  const a=s(.435+(5-i)*.049,.54+(5-i)*.051,p)*(1-s(1.11+k*.15,1.37+k*.17,p));
  photo(3,frame,pt,288,264,angle,-.17,a*(.96+.04*k),'#fff',-.04,i===5?1:0);
  if(i===5){
   ctx.save();const [x,y,q]=project(pt);ctx.translate(x,y);ctx.scale(q,q);ctx.rotate(-.04);
   ctx.transform(cos(angle),sin(angle)*sin(-.17),0,cos(-.17),0,0);
   ctx.globalAlpha=a*(1-h)*.6;
   for(let n=-3;n<=3;n++){
    line([[n*36,-131],[n*36,131]],'#eaf8ff',1.3,.72);
    line([[-143,n*33],[143,n*33]],'#eaf8ff',1.3,.72)
   }
   const xx=sin(t*1.65)*127;
   line([[xx,-131],[xx,131]],'#fff',8,.44);line([[xx,-131],[xx,131]],'#ff8332',4);
   ctx.restore()
  }
 }
 const a=s(.68,.94,p)*(1-s(1.04,1.30,p));
 line([[-334,140],[130,232],[113,215]],INK,1.8,a);
 line([[130,232],[110,238]],INK,1.8,a);
 text(-245,191,'Time',23,INK,a);
 text(155,-194,'V-JEPA2',30,BLUE,a);
}
const items=Array.from({length:200},(_,i)=>[i%5-2,Math.floor(i/5)%5-2,Math.floor(i/25)-3.5]);
const colors=items.map(([x,y,z],i)=>((x+y+z+2.5)%5===0?6:[0,1,2,4][i%4]));
function pos(i,p,t){
 const [x,y,z]=items[i],a=s(2.22,2.92,p);
 const sz=mix(1,.224,a),yaw=.72+.28*sin(.55*t)+.45*(p-2),pitch=-.34+.085*cos(.48*t);
 let pt=rotate(x*54*sz,y*54*sz,z*55*sz,yaw,pitch);
 return add(pt,[-260*a,0,0])
}
function memory(p,t){
 const a=s(1.14,1.56,p),b=s(1.48,1.98,p),c=s(2.13,2.78,p),exit=s(3.23,3.65,p);
 if(a===0||exit>=1)return;
 const points=[];
 const big=s(1.65,1.99,p);
 for(let i=0;i<items.length;i++){
  const end=pos(i,p,t);
  if(b<1){
   for(let n=0;n<12;n++){
    const [x,y,z]=items[i];
    const q=s(1.41+(z+3.5)*.026,1.82+(z+3.5)*.021,p);
    const start=rotate((x+(n%3-1)*.33)*78,(y+((n>>2)-1)*.34)*73,(z+(n%2-.5)*.44)*67,.67,-.32);
    points.push([...lerp(start,end,q),3.9,colors[i],a*(1-q)*.84]);
   }
  }
  if(big>0)points.push([...end,(10.2-6.35*c)*(1+.08*sin(.12*i+t*2)),colors[i],a*big]);
 }
 const alpha=a*(1-exit);
 if(b>.35&&c<1){
  const op=b*(1-c)*.38;
  for(let i=0;i<200;i+=1){
   if(i%5<4&&i%25<5)line([project(pos(i,p,t)),project(pos(i+1,p,t))],BLUE,1,op);
   if(i<175&&(i%5===0||i%5===4))line([project(pos(i,p,t)),project(pos(i+25,p,t))],BLUE,1,op);
  }
 }
 // One pooled grid expands to the three references of the example.
 const group=s(2.44,2.86,p);
 if(group>0){
  for(const point of points) if(group>.15+(point[1]+75)*.004) point[4]=point[4]===6?7:6;
  const center=points.slice();
  for(const sign of [-1,1])for(const [x,y,z,r,color,opacity] of center){
    points.push([x-9,y+sign*125*group,z,r,color,opacity*group]);
  }
 }
 beads(points,1-exit);
 if(p>=1.75&&p<2.48){
  const q=s(1.78,1.99,p)*(1-s(2.18,2.46,p));
  const at=project(pos(199,p,t)),left=at[0]>0?-1:1;
  line([[208*left,-123],[276*left,-186],[351*left,-186]],BLUE,1.7,q);
  dot(208*left,-123,4.7,BLUE,q);
  text(310*left,-211,'200',38,BLUE,q);
 }
}
function pane(x,y,z,w,h,col,opacity,stroke){
 const pts=[[-1,-1],[1,-1],[1,1],[-1,1]].map(([a,b])=>project(add([x,y,z],rotate(a*w/2,b*h/2,0,-.61,.02))));
 ctx.save();ctx.globalAlpha=opacity;ctx.beginPath();pts.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.closePath();
 ctx.fillStyle=col;ctx.fill();ctx.strokeStyle=stroke;ctx.lineWidth=2;ctx.stroke();ctx.restore()
}
function inject(p,t){
 const f=s(2.28,2.9,p),fade=s(3.21,3.72,p),a=f*(1-fade);
 if(a<.001)return;
 const offset=6*(1-f);
 for(let i=4;i>=0;i--){
  const x=207+i*32*f+offset,y=-i*17*f+18;
  pane(x,y,-i*30,260,355,i?'#d9eaff':'#fdfefe',a*(i?.61:.97),i?'#80a8eb':'#3474dc');
 }
 text(230+offset,-246,'Wan',32,NAVY,a);
 for(let j=0;j<3;j++){
  let yy=-92+111*j;
  text(133+offset,yy,['Q','K','V'][j],34,j?BLUE:INK,a);
  const dots=[];
  for(let k=0;k<(j===0?20:36);k++){
   const width=j===0?5:9,x=(k%width)*16+169+offset;
   dots.push([x,yy+(floor(k/width)-1.5)*15,0,5.6,k%width<5?2:6,.95])
  }
  beads(dots,a);
 }
 const vis=s(2.58,2.96,p)*(1-fade);
 if(vis===0)return;
 const flow=[];
 for(let lane=0;lane<2;lane++){
  for(let n=0;n<6;n++){
   const start=[-216,(floor(n/2)-1)*125+(n%2-.5)*20,32],end=[102,19+111*lane+(n-2.5)*10,0];
   function sample(q){
    const v=lerp(start,end,q);
    v[1]+=sin(PI*q)*(lane?49:-54);v[2]+=sin(PI*q)*58;
    return v
   }
   const c=6;
   line(Array.from({length:50},(_,j)=>project(sample(j/49))),palettes[c],1.3,vis*.39);
   for(let k=0;k<7;k++){
    const q=(k/7+t*.36+n*.173)%1;
    flow.push([...sample(q),5,c,vis*s(0,.11,q)])
   }
  }
 }
 beads(flow);
 text(-258,215,'3 × 200 tokens',24,BLUE,vis);
}
function draw(p,t){
 const W=canvas.width,H=canvas.height,k=W/900;
 ctx.setTransform(k,0,0,k,W/2,H/2);ctx.clearRect(-450,-300,900,600);
 const h=s(.34,.91,p),injected=s(2.2,2.85,p)*(1-s(3.16,3.68,p));
 shade(0,232+22*h,356-140*injected,38,.12);
 if(p<.94)search(p,t);
 if(p>.39&&p<1.57)encode(p,t);
 if(p>2.28)inject(p,t);
 if(p>1.1&&p<3.7)memory(p,t);
}

const back=el('#back'), next=el('#forward');
let active=-1, near=false, raf=0, previous=0, now=0, position=0, from=0, started=0;
// Appendix E, P44. One frame clock for the three unmodified study outputs.
const net=el('.netStudy'), shots=all('.shots .out'), sources=all('.shots .source'), netTime=el('#netTime');
const netPlay=el('#netPlay'), netRate=el('#netRate'), netRange=el('#netRange');
let netRunning=false, netSeen=false, netFull=false, netSpeed=.5, netFrame=15, netTimer=0;
function netRender(frame){
 netFrame=frame;
 netTime.value=frame;
 el('#netFrame').textContent=String(frame+1).padStart(2,'0')+' / 33';
 netTime.setAttribute('aria-valuetext','Frame '+(frame+1)+' of 33');
 for(const clip of shots){
   if(clip.readyState>0)clip.currentTime=(frame+.2)/15;
 }
}
function netButton(){
 netPlay.textContent=netRunning?'Ⅱ':'▶';
 netPlay.setAttribute('aria-label',netRunning?'Pause comparison':'Play comparison');
}
function netAdvance(){
 if(!netRunning||!netSeen||net.hidden||document.hidden)return;
 if(shots.some(clip=>clip.seeking||clip.readyState<2)){
   netTimer=setTimeout(netAdvance,35);return;
 }
 netRender(netFrame===32?(netFull?0:15):netFrame+1);
 netTimer=setTimeout(netAdvance,1000/(15*netSpeed)+(netFrame===32?560:0));
}
function netSchedule(){
 const show=netRunning&&netSeen&&!net.hidden&&!document.hidden;
 for(const v of sources){
   if(show){if(v.paused)v.play().catch(()=>{});}
   else v.pause();
 }
 clearTimeout(netTimer);
 if(netRunning&&netSeen&&!net.hidden&&!document.hidden)netTimer=setTimeout(netAdvance,1000/(15*netSpeed));
}
function netStop(){netRunning=false;netSchedule();netButton()}
// Show a representative frame on first entry. Only the comparison controls start playback.
function preview(v,time) {
 if(v.readyState>0)v.currentTime=time;
 else v.addEventListener('loadedmetadata',()=>{if(!netRunning)v.currentTime=time},{once:true});
}
let initialized=false;
function showPreview(){
 if(initialized)return;
 initialized=true;
 sources.forEach((v,i)=>preview(v,i===1?1.88:1.567));
 netRender(26);
 netButton();
}
for(const clip of shots){
 clip.addEventListener('loadedmetadata',()=>{if(!net.hidden)clip.currentTime=(netFrame+.2)/15});
 clip.addEventListener('error',()=>{netStop();el('#netRangeNote').textContent='Could not load the study clips.'});
}
function netSetRange(full){
 netFull=full;netTime.min=full?'0':'15';netRange.setAttribute('aria-pressed',String(full));
 el('#netRangeNote').textContent=full?'Generated frames 1–33':'Generated frames 16–33';
}
netSetRange(false);
netRange.onclick=()=>{netSetRange(!netFull);netRender(netFull?0:15);netSchedule()};
netPlay.onclick=()=>{netRunning=!netRunning;netButton();netSchedule()};
netRate.onclick=()=>{netSpeed=netSpeed===.5?1:netSpeed===1?.25:.5;netRate.textContent=netSpeed+'×';netSchedule()};
netTime.oninput=()=>{netStop();netRender(Number(netTime.value))};
new IntersectionObserver(([entry])=>{
 netSeen=entry.isIntersecting;
 if(netSeen)[...shots,...sources].forEach(clip=>{clip.preload='auto'});
 netSchedule();
}).observe(net);
document.addEventListener('visibilitychange',netSchedule);


function go(i,animate=true){
 if(i<0||i>=tabs.length||active===i)return;
 const adjacent=active>=0&&Math.abs(active-i)===1&&i<4&&active<4;
 active=i;
 tabs.forEach((tab,k)=>tab.setAttribute('aria-current',String(k===i)));
 articles.forEach((a,k)=>a.classList.toggle('current',i===k));
 const focusTab=(document.activeElement===back&&i===0)||(document.activeElement===next&&i===tabs.length-1);
 back.disabled=i===0;
 next.disabled=i===tabs.length-1;
 if(focusTab)tabs[i].focus({preventScroll:true});
 const compare=i===4;
 net.hidden=!compare;
 el('.content3d').classList.toggle('isComparing',compare);
 if(compare){showPreview();return}
 netStop();
 el('#legend').textContent=labels[i];
 canvas.setAttribute('aria-label',labels[i]);
 from=position;
 started=animate&&adjacent&&!reduced.matches?performance.now():0;
 if(!started)position=i;
 draw(position,now);
 wake();
}
function tick(ms){
 raf=0;
 if(!near||document.hidden||!net.hidden)return;
 if(reduced.matches){started=0;position=active}
 if(started){
  const u=clamp((ms-started)/650);
  position=mix(from,active,smooth(u));
  if(u>=1)started=0;
 }
 if(started||reduced.matches||ms-previous>=32){
  if(!reduced.matches)now+=min(.07,max(0,(ms-previous)/1000));
  previous=ms;draw(position,now);
 }
 if(!reduced.matches)wake();
}
function wake(){if(!raf&&near&&!document.hidden&&net.hidden)raf=requestAnimationFrame(tick)}
tabs.forEach((button,i)=>button.onclick=()=>go(i));
back.onclick=()=>go(active-1);
next.onclick=()=>go(active+1);
root.addEventListener('keydown',event=>{
 if(event.ctrlKey||event.altKey||event.metaKey||event.target.matches('input,video'))return;
 if(event.key!=='ArrowLeft'&&event.key!=='ArrowRight')return;
 event.preventDefault();
 go(active+(event.key==='ArrowRight'?1:-1));
 tabs[active].focus({preventScroll:true});
});
function followAnchor(hash){
 if(hash==='#basketball')go(4,false);
 if(hash==='#method')go(0,false);
}
window.addEventListener('hashchange',()=>followAnchor(location.hash));
all('a[href="#basketball"],a[href="#method"]').forEach(a=>a.addEventListener('click',()=>followAnchor(a.hash)));
new IntersectionObserver(([entry])=>{near=entry.isIntersecting;if(near)wake()}).observe(root);
document.addEventListener('visibilitychange',wake);
reduced.addEventListener('change',wake);
go(location.hash==='#basketball'?4:0,false);
})();


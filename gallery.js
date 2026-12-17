(()=>{
const cases=[
  [
    "Chalk",
    "Does the line follow the chalk?",
    "Between frames 13 and 14, a white patch appears below the tip. As the chalk moves down and right, an upright stroke appears above it. With PhyMem, the line follows the tip.",
    "wan22"
  ],
  [
    "Wet cloth",
    "Where does the water go?",
    "Watch the lower edge of the cloth. Little water drains in Wan2.2. With PhyMem, thin streams fall as the hands squeeze.",
    "wan22"
  ],
  [
    "Balloon",
    "Can you see the point of contact?",
    "In Wan2.2, the peg stays clear of the balloon. With PhyMem, the surface bends inward where the pin presses.",
    "wan22"
  ],
  [
    "Jet skis",
    "Do both jet skis leave a wake?",
    "Watch the water behind the two riders. In Wan2.1, the jet ski on the right leaves little visible wake. With PhyMem, both leave trails of white water.",
    "wan21"
  ],
  [
    "Dominoes",
    "Where do the falling tiles go?",
    "Follow the tiles as the stack falls. In Wan2.1, some disappear from view. With PhyMem, you can see them collect at the base.",
    "wan21"
  ]
];
const models={
  "wan22": [
    "Wan2.2",
    "Wan2.2-TI2V-5B",
    "PhyGenBench",
    "160-prompt combined score",
    "0.3979 → 0.4229"
  ],
  "wan21": [
    "Wan2.1",
    "Wan2.1-T2V-1.3B",
    "VideoPhy2",
    "120-prompt subset · Physical commonsense pass rate",
    "51.7% → 61.7%"
  ]
};
const $=s=>document.querySelector(s), vs=[...document.querySelectorAll('.row video')], [a,b]=vs, slider=$('input'), play=$('#play');
let live=false,speed=1,version=0,visible=false,resume=false;
const film=$('#film video'),start=$('.startFilm');
function startFilm(){
 const bounds=film.getBoundingClientRect();
 if(bounds.bottom>innerHeight||bounds.top<0)film.scrollIntoView({block:'center'});
 start.hidden=true;
 film.controls=true;
 film.play().catch(()=>{film.controls=true});
}
film.controls=false;
start.hidden=false;
start.onclick=startFilm;
$('.links a[href="#film"]').addEventListener('click',()=>{if(film.paused)startFilm()});
film.addEventListener('play',()=>{
 start.hidden=true;
 film.controls=true;
 const shouldResume=resume||live;
 pause();resume=shouldResume;
});
film.addEventListener('pause',()=>{if(visible&&resume)run()});
new IntersectionObserver(([entry])=>{
 if(!entry.isIntersecting&&!film.paused&&!document.pictureInPictureElement)film.pause();
}).observe(film);
new IntersectionObserver(([e])=>{
 visible=e.isIntersecting&&e.intersectionRatio>=.18;
 if(visible&&resume&&film.paused)run();
 if(!visible&&live){pause();resume=true}
},{threshold:[0,.18]}).observe($('.row'));
function ui(run){
 live=run;play.setAttribute('aria-label',run?'Pause':'Play');
 play.innerHTML='<svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor"><path d="'+(run?'M3 2h3v12H3zM10 2h3v12h-3z':'M4 1l11 7-11 7z')+'"/></svg>';
}
function pause(){resume=false;version++;vs.forEach(v=>v.pause());ui(false)}
function run(){film.pause();resume=false;const n=++version;ui(true);vs.forEach(v=>{v.muted=true;v.defaultPlaybackRate=speed;v.playbackRate=speed});Promise.all(vs.map(v=>v.play())).catch(e=>{if(n===version){pause();if(e.name!=='NotAllowedError')$('#error').textContent='Please open this file in Chrome or Edge to play the MP4 clips.'}})}
function display(k){slider.value=k;$('output').textContent=String(k+1).padStart(2,'0')+' / 33';slider.title=(k/15).toFixed(2)+' s'}
function seek(k){pause();k=(k+33)%33;display(k);for(const v of vs)v.currentTime=(k+.2)/15}
function tick(){if(live&&!a.seeking&&!b.seeking&&vs.every(v=>v.readyState>=2)){if(Math.abs(a.currentTime-b.currentTime)>.055)b.currentTime=a.currentTime;display(Math.min(32,Math.floor(a.currentTime*15)))}requestAnimationFrame(tick)}
function select(i){
 pause();$('#error').textContent='';display(0);
 const [scene,question,description,key]=cases[i];
 $('#sceneCue').textContent=['Watch the tip of the chalk and the line it leaves behind.', 'Look for water dripping from the cloth as the hands squeeze.', 'Follow the pin as it approaches the balloon.', 'Watch the wake behind each jet ski.', 'Follow the dominoes as they fall.'][i];
 const [model,versionName,benchmark,metric,score]=models[key];
 document.querySelectorAll('.bar nav button').forEach((btn,k)=>btn.setAttribute('aria-pressed',String(i===k)));
 $('.note strong').textContent=question;$('.note p').textContent=description;
 $('#model').textContent=versionName;
 $('#benchmark').textContent=benchmark;
 $('#metric').textContent=metric;
 $('#score').textContent=score;
 vs.forEach((v,j)=>{
  const name=model+(j?' + PhyMem':'');
  v.nextElementSibling.textContent=name;
  v.setAttribute('aria-label',scene+' · '+name);
  v.src='assets/'+['chalk','cloth','balloon','jet-skis','dominoes'][i]+(j?'-phymem':'-base')+'.mp4';
  v.load();
 });
 resume=!matchMedia('(prefers-reduced-motion: reduce)').matches; if(visible&&resume)run();
}
cases.forEach(([name],i)=>{let btn=document.createElement('button');btn.textContent=name;btn.onclick=()=>select(i);$('nav').append(btn)});
play.onclick=()=>live?seek(+slider.value):run();slider.oninput=()=>seek(+slider.value);
$('#prev').onclick=()=>seek(+slider.value-1);$('#next').onclick=()=>seek(+slider.value+1);
$('.speed').onclick=()=>{speed=speed===1?.5:speed===.5?.25:1;$('.speed').textContent=speed+'×';vs.forEach(v=>v.playbackRate=speed)};
select(0);tick();

})();

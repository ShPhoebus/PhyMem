(()=>{
 const get=q=>document.querySelector(q);
 const menu=[...document.querySelectorAll('.bar nav button')],range=get('.tools input'), player=get('#play'), mark=get('#focusMark'),pair=get('#inspect'),chosen=[...pair.querySelectorAll('button')];
 const movie=get('.row video');
 let inspecting=false;
 function update(){
   const chalk=menu[0].getAttribute('aria-pressed')==='true';
   const frame=Number(range.value);
   pair.hidden=!chalk;
   const on=inspecting&&chalk&&movie.paused&&(frame===12||frame===13);
   mark.hidden=!on;
   chosen.forEach(btn=>btn.setAttribute('aria-pressed',String(on&&frame===+btn.dataset.frame)));
 }
 menu.forEach((btn,i)=>{
   const image=document.createElement('img');
   image.src='assets/still-'+['chalk','cloth','balloon','jet-skis','dominoes'][i]+'.jpg';
   image.alt='';btn.prepend(image);
   btn.addEventListener('click',()=>{inspecting=false;update()});
 });
 chosen.forEach(btn=>btn.addEventListener('click',()=>{
   inspecting=true;
   range.value=btn.dataset.frame;
   range.dispatchEvent(new Event('input'));
   update();
 }));
 player.addEventListener('click',()=>{inspecting=false;update()});
 movie.addEventListener('play',update);
 range.addEventListener('input',update);
 get('#prev').addEventListener('click',update);
 get('#next').addEventListener('click',update);
 update();
})();

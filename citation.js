(()=>{
  const dialog=document.getElementById('citation');
  const bib=document.getElementById('bib');
  const status=document.getElementById('copyStatus');
  const dismiss=document.getElementById('dismiss');
  async function copy(){
    let ok=false;
    try{
      await navigator.clipboard.writeText(bib.value);
      ok=true;
    }catch{
      if(!dialog.open)return;
      bib.focus();bib.select();
      try{ok=document.execCommand('copy')}catch{}
      if(ok){bib.setSelectionRange(0,0);dismiss.focus()}
    }
    status.textContent=ok?'✓ BibTeX copied':'Text selected. Use your device’s Copy command.';
  }
  for(const b of document.querySelectorAll('.cite')) b.onclick=()=>{
    status.textContent='';
    dialog.showModal();
    copy();
  };
  document.getElementById('copyAgain').onclick=copy;
  dismiss.onclick=()=>dialog.close();
  dialog.addEventListener('click',event=>{
    if(event.target!==dialog)return;
    const r=dialog.getBoundingClientRect();
    if(event.clientX<r.left||event.clientX>r.right||event.clientY<r.top||event.clientY>r.bottom)dialog.close();
  });
})();

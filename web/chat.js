const $=id=>document.getElementById(id);let active=null,busy=false,previewUrl=null;
async function api(path,options){const r=await fetch('/api/'+path,options);const data=await r.json();if(!r.ok)throw Error(typeof data.detail==='string'?data.detail:'Request failed');return data;}
function el(tag,text,cls){const e=document.createElement(tag);e.textContent=text||'';if(cls)e.className=cls;return e;}
// Use textContent for model output so uploaded text cannot become executable HTML.
async function refresh(){const rows=await api('chats');$('history').replaceChildren();for(const c of rows){const row=el('div','','chatrow'+(c.id===active?' active':''));const name=el('button',c.title,'name');name.onclick=()=>{if(!busy)open(c.id)};const del=el('button','','trash');del.setAttribute('aria-label','Delete '+c.title);del.innerHTML='<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7M14 10v7"/></svg>';del.onclick=async()=>{if(busy||!confirm('Delete this chat?'))return;await api('chats/'+c.id,{method:'DELETE'});if(active===c.id){active=null;await start()}else await refresh()};row.append(name,del);$('history').append(row)}}
function render(c){$('title').textContent=c.title;$('messages').replaceChildren();$('images').replaceChildren();if(!c.messages.length)$('messages').append(el('p','Welcome! Ask about recycling or attach a waste image.'));for(const m of c.messages){const b=el('div',m.text,'bubble '+m.role);if(m.attachment){const img=document.createElement('img');img.src=m.attachment.preview;img.alt=m.attachment.name;img.className='message-image';b.prepend(img)}const time=new Date(m.time).toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'});b.append(el('span',time+(m.seconds!==undefined?' · '+m.seconds+' s · '+m.route+(m.confidence==null?'':' · '+Math.round(m.confidence*100)+'%'):''),'meta'));if(m.sources?.length)b.append(el('div','Sources: '+m.sources.join(', '),'sources'));$('messages').append(b);if(m.attachment){const a=m.attachment,card=el('div','','filecard'),img=document.createElement('img');img.src=a.preview;img.alt=a.name;card.append(img,el('div',a.name),el('small',a.label+' · '+Math.round(a.confidence*100)+'%'));$('images').append(card)}}$('messages').scrollTop=$('messages').scrollHeight;}
async function open(id){clearPreview();$('question').value='';active=id;render(await api('chats/'+id));await refresh()}
async function start(){const rows=await api('chats');if(rows.length)await open(rows[0].id);else await create()}
async function create(){if(busy)return;const c=await api('chats',{method:'POST'});await open(c.id)}
// Show the selected image before sending, and let the user remove it.
function clearPreview(){if(previewUrl)URL.revokeObjectURL(previewUrl);previewUrl=null;$('file').value='';$('pending').textContent='';$('preview').replaceChildren();$('preview').hidden=true;}
$('new').onclick=create;
$('file').onchange=()=>{const file=$('file').files[0];if(previewUrl)URL.revokeObjectURL(previewUrl);$('preview').replaceChildren();$('preview').hidden=!file;previewUrl=null;$('pending').textContent=file?.name||'';if(!file)return;previewUrl=URL.createObjectURL(file);const img=document.createElement('img');img.src=previewUrl;img.alt=file.name;const remove=el('button','×');remove.type='button';remove.setAttribute('aria-label','Remove attached image');remove.onclick=()=>{if(!busy)clearPreview()};$('preview').append(img,remove)};
// Clear the composer immediately; keep the submitted file in FormData.
$('composer').onsubmit=async e=>{
 e.preventDefault(); if(busy)return;
 const text=$('question').value.trim(),file=$('file').files[0]; if(!text&&!file)return;
 const form=new FormData(); form.append('text',text); if(file)form.append('image',file);
 busy=true; $('send').disabled=true; $('file').disabled=true; $('question').disabled=true;
 $('question').value=''; clearPreview();
 const sent=el('div',text||'Classify this image','bubble user');
 let url=null;
 if(file){url=URL.createObjectURL(file);const img=document.createElement('img');img.src=url;img.alt=file.name;img.className='message-image';sent.prepend(img)}
 // Display the submitted message before waiting for the server.
 sent.append(el('span',new Date().toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'}),'meta'));
 $('messages').append(sent);
 const waiting=el('div','Thinking…','bubble assistant'); $('messages').append(waiting); $('messages').scrollTop=$('messages').scrollHeight;
 // Give the browser a chance to paint the message and pending indicator.
 await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
 try{render(await api('chats/'+active+'/message',{method:'POST',body:form}));}
 catch(err){sent.remove();waiting.textContent=err.message+' — please try again.';$('question').value=text;if(file){const transfer=new DataTransfer();transfer.items.add(file);$('file').files=transfer.files;$('file').onchange();}}
 finally{if(url)URL.revokeObjectURL(url);busy=false;$('send').disabled=false;$('file').disabled=false;$('question').disabled=false;$('question').focus();}
 try{await refresh()}catch(err){console.error(err)}
};
$('question').onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();$('composer').requestSubmit()}};start().catch(e=>$('messages').textContent=e.message);

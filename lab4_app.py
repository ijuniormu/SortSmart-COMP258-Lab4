"""Local SortSmart chat interface. Run from the cloned project folder."""
import json, sqlite3, time, uuid, re, io
from pathlib import Path
from datetime import datetime
from functools import lru_cache
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image
from src.api.main import get_graph
from src.agent.graph import unsafe as is_unsafe

ROOT = Path(__file__).resolve().parent
app = FastAPI(title='SortSmart AI')
# Keep each conversation separate, even after restarting the app.
def db():
    con = sqlite3.connect(ROOT / 'lab4_chats.sqlite3')
    con.row_factory = sqlite3.Row
    con.execute('CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY, title TEXT, messages TEXT)')
    return con

def load(cid):
    with db() as con:
        row = con.execute('SELECT * FROM chats WHERE id=?',(cid,)).fetchone()
    if not row: raise HTTPException(404,'Chat not found')
    return dict(row) | {'messages':json.loads(row['messages'])}

@app.get('/api/chats')
def chats():
    with db() as con: return [dict(r) for r in con.execute('SELECT id,title FROM chats ORDER BY rowid DESC')]

@app.post('/api/chats')
def create():
    cid = uuid.uuid4().hex
    with db() as con: con.execute('INSERT INTO chats VALUES (?,?,?)',(cid,'New chat','[]'))
    return load(cid)

@app.get('/api/chats/{cid}')
def read(cid:str): return load(cid)

@app.delete('/api/chats/{cid}')
def delete(cid:str):
    with db() as con: con.execute('DELETE FROM chats WHERE id=?',(cid,))
    return {'ok':True}

@lru_cache
def classifier():
    import tensorflow as tf
    return tf.keras.models.load_model(ROOT/'models/sortsmart.keras',compile=False)

@app.post('/api/chats/{cid}/message')
def message(cid:str, text:str=Form(''), image:UploadFile|None=File(None)):
    chat=load(cid); history=chat['messages']; text=text.strip()
    if len(text)>500 or (not text and image is None): raise HTTPException(400,'Enter a question of up to 500 characters or attach an image.')
    start=time.perf_counter(); attachment=None
    # Reject obvious attempts to access secrets before invoking any model.
    unsafe=is_unsafe(text)
    try:
        if unsafe:
            result={'answer':'I cannot help with that request. Ask a waste sorting question instead.','route':'safe_fallback','confidence':None,'sources':[]}
        elif image is not None:
            import numpy as np, base64
            raw=image.file.read(5*1024*1024+1)
            if len(raw)>5*1024*1024: raise HTTPException(400,'Image must be under 5 MB.')
            try:
                im=Image.open(io.BytesIO(raw))
                if im.format not in ('JPEG','PNG') or im.width*im.height>25000000: raise ValueError()
                im=im.convert('RGB')
            except Exception: raise HTTPException(400,'Choose a valid JPEG or PNG image.')
            # The existing CNN expects RGB pixels in the 0–255 range.
            probs=classifier().predict(np.asarray(im.resize((224,224)),dtype='float32')[None,...],verbose=0)[0]
            label=['cardboard','glass','metal','paper','plastic','trash'][int(np.argmax(probs))]; score=float(max(probs))
            preview=io.BytesIO(); im.thumbnail((640,640)); im.save(preview,format='JPEG')
            attachment={'name':Path(image.filename or 'image').name,'preview':'data:image/jpeg;base64,'+base64.b64encode(preview.getvalue()).decode(),'label':label,'confidence':score}
            # Keep the CNN estimate separate from the disposal advice.
            result=get_graph().invoke({'message':text or 'How should I dispose of this material?', 'material':label})
            result['answer']=f'The SortSmart CNN predicts {label} ({score:.1%} confidence). This is an estimate.\n\n'+result['answer']
        else:
            previous=next((m for m in reversed(history) if m['role']=='user'),None)
            attachment_history=next((m['attachment'] for m in reversed(history) if m.get('attachment')),None)
            state={'message':text,'context':previous['text'] if previous else ''}
            if attachment_history and re.search(r'\b(it|this|that|lid|cap|image|picture|its)\b',text,re.I):
                state['material']=attachment_history['label']
            result=get_graph().invoke(state)
    except HTTPException: raise
    except Exception as exc:
        print('SortSmart processing error:',exc)
        raise HTTPException(503,'The AI could not process this request. Check the server terminal.') from exc
    stamp=datetime.now().isoformat(timespec='seconds')
    history.extend([{'role':'user','text':text or 'Classify this image','time':stamp,'attachment':attachment},{'role':'assistant','text':result['answer'],'time':stamp,'seconds':round(time.perf_counter()-start,2),'route':result['route'],'confidence':result.get('confidence'),'sources':result.get('sources',[])}])
    title=chat['title'] if chat['messages'][:-2] else (text or 'Image classification')[:42]
    with db() as con: con.execute('UPDATE chats SET title=?,messages=? WHERE id=?',(title,json.dumps(history),cid))
    return load(cid)

app.mount('/',StaticFiles(directory=ROOT/'web',html=True),name='web')

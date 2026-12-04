"""Train and evaluate the Lab 4 router. Run from the project root."""
import csv, json, os
from pathlib import Path
os.environ['USE_TF'] = '0'
import numpy as np
import tensorflow as tf
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
LABELS = ['rag', 'project_info', 'safe_fallback']
MODEL = 'sentence-transformers/all-MiniLM-L6-v2'

def read(name):
    with (ROOT/'data'/name).open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    return [r['text'] for r in rows], np.array([LABELS.index(r['label']) for r in rows])

def main():
    tf.keras.utils.set_random_seed(42)
    texts, y = read('router_examples.csv')
    test, yt = read('router_test.csv')
    assert not set(t.casefold() for t in texts) & set(t.casefold() for t in test), 'Train/test overlap'
    encoder = SentenceTransformer(MODEL)
    x = np.asarray(encoder.encode(texts, normalize_embeddings=True), dtype='float32')
    # Keep validation separate from the final test set.
    a,b = train_test_split(np.arange(len(y)), test_size=.25, stratify=y, random_state=42)
    model = tf.keras.Sequential([tf.keras.layers.Input((x.shape[1],)),tf.keras.layers.Dense(64,activation='relu'),tf.keras.layers.Dropout(.15),tf.keras.layers.Dense(3,activation='softmax')])
    model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    model.fit(x[a],y[a],validation_data=(x[b],y[b]),epochs=100,batch_size=8,callbacks=[tf.keras.callbacks.EarlyStopping(patience=10,restore_best_weights=True)],verbose=2)
    def apply(p,t):
        return np.where(p.max(axis=1)<t,2,p.argmax(axis=1))
    val = model.predict(x[b],verbose=0)
    scores = {str(t):float(accuracy_score(y[b],apply(val,t))) for t in [.0,.45,.55,.65,.75]}
    threshold = max(scores,key=lambda t:(scores[t],float(t)))
    # Freeze the threshold before looking at the test predictions.
    folder=ROOT/'artifacts/router'; folder.mkdir(parents=True,exist_ok=True)
    model.save(folder/'router.keras')
    meta={'labels':LABELS,'embedding_model':MODEL,'embedding_dimension':int(x.shape[1]),'confidence_threshold':float(threshold),'training_examples':len(y)}
    (folder/'router_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    model=tf.keras.models.load_model(folder/'router.keras',compile=False)
    xt=np.asarray(encoder.encode(test,normalize_embeddings=True),dtype='float32')
    p=model.predict(xt,verbose=0); pred=apply(p,float(threshold)); baseline=y[a][(xt@x[a].T).argmax(axis=1)]
    report={'labels':LABELS,'train_count':len(a),'validation_count':len(b),'test_count':len(yt),'validation_threshold_accuracy':scores,'threshold':float(threshold),'mlp_accuracy':float(accuracy_score(yt,pred)),'baseline_accuracy':float(accuracy_score(yt,baseline)),'mlp_confusion':confusion_matrix(yt,pred,labels=[0,1,2]).tolist(),'baseline_confusion':confusion_matrix(yt,baseline,labels=[0,1,2]).tolist(),'parameters':model.count_params(),'manual_parameters':(x.shape[1]+1)*64+(64+1)*3,'errors':[{'text':t,'expected':LABELS[e],'predicted':LABELS[q]} for t,e,q in zip(test,yt,pred) if e!=q]}
    out=ROOT/'outputs';out.mkdir(exist_ok=True)
    (out/'lab4_router_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()

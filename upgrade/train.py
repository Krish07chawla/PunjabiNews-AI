"""Retrain all six traditional classifiers and the scratch DNN, export exact inference assets."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import sys, json, time, platform, hashlib
from pathlib import Path
import numpy as np,pandas as pd, sklearn, joblib
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from sklearn.feature_selection import SelectKBest,chi2
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV,StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,f1_score,precision_score,recall_score,confusion_matrix,roc_auc_score
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from neural_network import NeuralNetwork
from optimizers import OPTIMIZERS
from preprocessing import STOPWORDS,normalize,clean_text,BOILERPLATE
CLASSES=['Business','Entertainment','Sports','Politics','Education','Health']; N=len(CLASSES)
OUT=ROOT/'results/upgraded';MODEL=ROOT/'models';WEB=ROOT/'website';DATA=WEB/'models'
for p in [OUT,MODEL,DATA]:p.mkdir(parents=True,exist_ok=True)
def write_json(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':')))
def rnd(a):return np.round(np.asarray(a,dtype=float),7).tolist()
def metrics(y,p,s):
    a=dict(accuracy=float(accuracy_score(y,p)),macro_f1=float(f1_score(y,p,labels=list(range(N)),average='macro',zero_division=0)),
             weighted_f1=float(f1_score(y,p,average='weighted',zero_division=0)),precision=float(precision_score(y,p,labels=list(range(N)),average='macro',zero_division=0)),
             recall=float(recall_score(y,p,labels=list(range(N)),average='macro',zero_division=0)))
    if len(np.unique(y))==N:a['roc_auc']=float(roc_auc_score(np.eye(N)[y],s,average='macro'))
    return a
def vectors():
    return TfidfVectorizer(token_pattern=r'\S+',min_df=2,max_features=8000,sublinear_tf=True,dtype=np.float32)
def variants(df,train=False):
    rows=[]
    for r in df.itertuples():
        main=r.article_clean or r.head_clean
        rows.append((main,int(r.label),r.id,r.source,'article' if r.article_clean else 'headline'))
        if train and r.article_clean and r.head_clean and r.article_clean!=r.head_clean:
            rows.append((r.head_clean,int(r.label),r.id,r.source,'headline'))
        # Source-grounded article opening helps short-text generalization without inventing samples.
        if train and r.article_clean and len(r.article_clean.split())>65:
            rows.append((' '.join(r.article_clean.split()[:35]),int(r.label),r.id,r.source,'excerpt'))
    return pd.DataFrame(rows,columns=['text','label','id','source','format'])
def tree_payload(t):
    tr=t.tree_
    return dict(left=tr.children_left.tolist(),right=tr.children_right.tolist(),feature=tr.feature.tolist(),threshold=rnd(tr.threshold),
        values=rnd(tr.value[:,0,:]))
def export(name,clf,X=None,y=None):
    p={'name':name}
    if name=='KNN':
        p.update(type='knn',k=int(clf.n_neighbors),weights=clf.weights,indices=X.indices.tolist(),indptr=X.indptr.tolist(),values=rnd(X.data),labels=y.tolist())
    elif name=='Decision Tree':p.update(type='tree',tree=tree_payload(clf))
    elif name=='Random Forest':p.update(type='forest',trees=[tree_payload(t) for t in clf.estimators_])
    elif name=='Naive Bayes':p.update(type='linear',coef=rnd(clf.feature_log_prob_),intercept=rnd(clf.class_log_prior_),probability=True)
    elif name=='Logistic Regression':p.update(type='linear',coef=rnd(clf.coef_),intercept=rnd(clf.intercept_),probability=True)
    elif name=='Linear SVM':p.update(type='linear',coef=rnd(clf.coef_),intercept=rnd(clf.intercept_),probability=False)
    elif name=='Scratch DNN':p.update(type='dnn',params=[rnd(v) for v in clf.params],activation=clf.activation)
    write_json(DATA/(name.lower().replace(' ','-')+'.json'),p)
def main():
    df=pd.read_csv(ROOT/'dataset/expanded.csv').fillna('')
    tr=variants(df[df.split=='train'],True);va=variants(df[df.split=='val']);te=variants(df[df.split=='test'])
    heads=df[(df.split=='test')&df.head_clean.ne('')].copy()
    docs=df[(df.split=='test')&df.article_clean.ne('')].copy()
    ytr=tr.label.to_numpy();yv=va.label.to_numpy();yt=te.label.to_numpy()
    classes=np.bincount(ytr,minlength=N);print('Variants',len(tr),'labels',classes,'val/test',len(va),len(te),flush=True)
    # Refit vocabulary / selector in each group CV fold and all training data for final models.
    specs={
     'KNN':(KNeighborsClassifier(metric='cosine',algorithm='brute'),{'clf__n_neighbors':[7,15],'clf__weights':['distance']}),
     'Decision Tree':(DecisionTreeClassifier(random_state=42,class_weight='balanced',criterion='entropy'),{'clf__min_samples_leaf':[3,5]}),
     'Random Forest':(RandomForestClassifier(random_state=42,n_estimators=80,n_jobs=2,class_weight='balanced_subsample'),{'clf__min_samples_leaf':[1,2]}),
     'Naive Bayes':(MultinomialNB(),{'clf__alpha':[.01,.1]}),
     'Logistic Regression':(LogisticRegression(max_iter=600,class_weight='balanced'),{'clf__C':[1,10]}),
     'Linear SVM':(LinearSVC(class_weight='balanced',random_state=42),{'clf__C':[.5,5]})}
    # Compare independent feature methods on validation. Fit on training only.
    compare=[]
    for name,v in [('BoW',CountVectorizer(token_pattern=r'\S+',min_df=2,max_features=8000)),
                   ('Word TF-IDF',vectors()),('Character TF-IDF',TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=2,max_features=15000,sublinear_tf=True))]:
        for reduce in ['None','Chi-square','SVD']:
            steps=[('features',v)]
            if reduce=='Chi-square':steps.append(('reduce',SelectKBest(chi2,k=2500)))
            elif reduce=='SVD':steps.append(('reduce',TruncatedSVD(n_components=100,random_state=42,n_iter=4)))
            steps.append(('clf',LogisticRegression(max_iter=400,class_weight='balanced',C=5)))
            t=time.perf_counter(); p=Pipeline(steps);p.fit(tr.text,ytr);pred=p.predict(va.text)
            compare.append(dict(features=name,reduction=reduce,val_macro_f1=f1_score(yv,pred,average='macro'),seconds=time.perf_counter()-t))
            print('Feature',name,reduce,compare[-1]['val_macro_f1'],flush=True)
    pd.DataFrame(compare).to_csv(OUT/'features.csv',index=False)
    # One fixed representation for all exported algorithms (browser parity and small artifacts).
    vec=vectors();X0=vec.fit_transform(tr.text);sel=SelectKBest(chi2,k=min(2500,X0.shape[1]));X=sel.fit_transform(X0,ytr).tocsr()
    def transform(text):return sel.transform(vec.transform(text)).tocsr()
    V,T,H,D=map(transform,[va.text,te.text,heads.head_clean,docs.article_clean])
    joblib.dump((vec,sel),MODEL/'features.joblib')
    idx=sel.get_support(indices=True);names=vec.get_feature_names_out();word={str(names[j]):[i,float(vec.idf_[j])] for i,j in enumerate(idx)}
    # All original vocabulary needed for the TF-IDF L2 denominator before selection.
    vocab={str(w):[int(i),float(vec.idf_[i])] for i,w in enumerate(names)}
    write_json(DATA/'features.json',dict(vocab=vocab,selected=idx.tolist(),stopwords=sorted({normalize(s) for s in STOPWORDS}),classes=CLASSES))
    result=[];tuning=[];details={};confusions={};predictions=[];sample_tests=[]
    def evaluate(name,clf,probs,training_time):
        t=time.perf_counter();s=probs(T);p=s.argmax(axis=1);elapsed=(time.perf_counter()-t)*1000
        hv=probs(H).argmax(axis=1);dv=probs(D).argmax(axis=1)
        original=te.source.eq('AI4Bharat').to_numpy()
        m=metrics(yt,p,s);m.update(model=name,fit_seconds=training_time,inference_ms=elapsed,
            original_accuracy=float(accuracy_score(yt[original],p[original])),headline_accuracy=float(accuracy_score(heads.label,hv)),
            article_accuracy=float(accuracy_score(docs.label,dv)),validation_macro_f1=float(f1_score(yv,probs(V).argmax(axis=1),average='macro')),
            external_accuracy=float(accuracy_score(yt[~original],p[~original])))
        result.append(m);confusions[name]=confusion_matrix(yt,p,labels=range(N)).tolist()
        for i,(a,b) in enumerate(zip(yt,p)):
            predictions.append(dict(model=name,id=te.id.iloc[i],actual=int(a),predicted=int(b),source=te.source.iloc[i],format=te.format.iloc[i]))
        print(name,m,flush=True)
        return m
    cv=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42)
    # Grouped CV with fold-private feature transforms. Explicit class imbalance handling where available.
    for name,(clf,grid) in specs.items():
        t=time.perf_counter()
        pipe=Pipeline([('tfidf',vectors()),('select',SelectKBest(chi2,k=2500)),('clf',clf)])
        search=GridSearchCV(pipe,grid,cv=cv,scoring='f1_macro',n_jobs=1,refit=False,error_score='raise')
        search.fit(tr.text,ytr,groups=tr.id)
        best=search.best_params_;clf.set_params(**{k.split('__')[1]:v for k,v in best.items()})
        tuning.append(dict(model=name,best_params=json.dumps(best),cv_macro_f1=search.best_score_,search_seconds=time.perf_counter()-t))
        t=time.perf_counter();clf.fit(X,ytr);duration=time.perf_counter()-t
        joblib.dump(clf,MODEL/(name.lower().replace(' ','-')+'.joblib'))
        prob=clf.predict_proba if hasattr(clf,'predict_proba') else clf.decision_function
        evaluate(name,clf,prob,duration);export(name,clf,X,ytr)
        # Browser parity fixtures use the same raw text and true Python probabilities/margins.
        sample_tests.append(dict(model=name,scores=rnd(prob(T[:12])),predictions=clf.predict(T[:12]).tolist()))
        pd.DataFrame(result).to_csv(OUT/'metrics.csv',index=False)
        pd.DataFrame(tuning).to_csv(OUT/'tuning.csv',index=False)
    xd,vd,td=X.toarray(),V.toarray(),T.toarray()
    # Controlled 20 epoch optimizer comparison: identical network and seed, each optimizer's appropriate batch rule.
    optim_rows=[];histories={};networks={}
    for opt in OPTIMIZERS:
        lr=.001 if opt in ('RMSProp','Adam') else .1
        net=NeuralNetwork([X.shape[1],32,N],activation='relu',init='he',seed=42)
        t=time.perf_counter();net.fit(xd,ytr,vd,yv,OPTIMIZERS[opt](lr=lr),epochs=20,batch_size=32);elapsed=time.perf_counter()-t
        vp=net.predict(vd);f=f1_score(yv,vp,average='macro')
        h=net.history;histories[opt]=h;networks[opt]=net
        optim_rows.append(dict(optimizer=opt,learning_rate=lr,epochs=len(h['val_loss']),batch_size=OPTIMIZERS[opt](lr=lr).batch_size(len(xd),32),updates=net.n_updates,
            seconds=elapsed,training_loss=h['train_loss'][-1],validation_loss=h['val_loss'][-1],validation_macro_f1=f,
            loss_stability=float(np.std(h['val_loss'][-5:])),test_accuracy=float(accuracy_score(yt,net.predict(td))),test_macro_f1=float(f1_score(yt,net.predict(td),average='macro'))))
        print('Optimizer',opt,optim_rows[-1],flush=True)
        pd.DataFrame(optim_rows).to_csv(OUT/'optimizers.csv',index=False);write_json(OUT/'optimizer_history.json',histories)
    # Validation-only hyperparameters; no test consultation. Compare original config and variants.
    options=[dict(neurons=32,lr=.01,dropout=.4,l2=.0001,activation='relu',init='xavier',layers=1),
             dict(neurons=64,lr=.001,dropout=.2,l2=.0001,activation='relu',init='he',layers=1),
             dict(neurons=64,lr=.001,dropout=.2,l2=.0001,activation='leaky_relu',init='he',layers=2),
             dict(neurons=64,lr=.003,dropout=0,l2=.0001,activation='tanh',init='xavier',layers=1)]
    trials=[];candidate=[]
    for c in options:
        net=NeuralNetwork([X.shape[1]]+[c['neurons']]*c['layers']+[N],activation=c['activation'],init=c['init'],l2=c['l2'],dropout=c['dropout'],seed=42)
        t=time.perf_counter();net.fit(xd,ytr,vd,yv,OPTIMIZERS['Adam'](lr=c['lr']),epochs=35,batch_size=32,patience=5);duration=time.perf_counter()-t
        f=f1_score(yv,net.predict(vd),average='macro');trials.append({**c,'val_macro_f1':f,'seconds':duration,'best_epoch':int(net.best_epoch)})
        candidate.append((f,net,duration,c));print('DNN trial',trials[-1],flush=True)
    pd.DataFrame(trials).to_csv(OUT/'dnn_tuning.csv',index=False)
    _,net,duration,c=max(candidate,key=lambda v:v[0])
    evaluate('Scratch DNN',net,lambda a:net.predict_proba(a.toarray()),duration);export('Scratch DNN',net)
    np.savez_compressed(MODEL/'scratch-dnn.npz',**{f'p{i}':p for i,p in enumerate(net.params)})
    write_json(MODEL/'scratch-dnn-config.json',{'layer_sizes':net.layer_sizes,'activation':net.activation,'configuration':c})
    sample_tests.append(dict(model='Scratch DNN',scores=rnd(net.predict_proba(T[:12].toarray())),predictions=net.predict(T[:12].toarray()).tolist()))
    pd.DataFrame(result).to_csv(OUT/'metrics.csv',index=False)
    pd.DataFrame(predictions).to_csv(OUT/'predictions.csv',index=False)
    write_json(OUT/'confusions.json',confusions);write_json(OUT/'best_dnn_history.json',net.history)
    write_json(OUT/'browser_fixtures.json',dict(texts=te.text.iloc[:12].tolist(),tests=sample_tests))
    audit=json.loads((OUT/'dataset_audit.json').read_text())
    meta=dict(classes=CLASSES,metrics=result,confusions=confusions,dataset=audit,optimizers=optim_rows,features=compare,tuning=tuning,
         train_variants=len(tr),test_size=len(te),headline_test_size=len(heads),article_test_size=len(docs),original_test_size=399,
         versions={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__},
         notes=['Original 399 test articles preserved; new external records held out 15%.','Education and Health replace unsupported Agriculture; Sports spans both sources. Source and length effects may confound scores.','Scores are uncalibrated; SVM shows decision margins.','No Punjabi-BERT result: pretrained weights were unavailable in this runtime.'])
    write_json(WEB/'research.json',meta);write_json(OUT/'summary.json',meta)
    # New actual-run plots and confusion matrices.
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    a=pd.DataFrame(result).sort_values('accuracy');fig,ax=plt.subplots(figsize=(9,4.5));ax.barh(a.model,a.accuracy,color='#1b806f');ax.set(xlim=(0,1),xlabel='Test accuracy',title='Six-category held-out performance');ax.bar_label(ax.containers[0],fmt='%.3f');fig.tight_layout();fig.savefig(OUT/'model_accuracy.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.5))
    for name,h in histories.items():ax.plot(h['val_loss'],label=name)
    ax.set(xlabel='Epoch',ylabel='Validation cross entropy',title='Controlled scratch optimizer comparison');ax.legend(ncol=2);fig.tight_layout();fig.savefig(OUT/'optimizer_loss.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));ax.bar(a.model,a.headline_accuracy,color='#c07f3a');ax.tick_params(axis='x',rotation=35);ax.set(ylim=(0,1),ylabel='Accuracy',title='Headline-only evaluation');fig.tight_layout();fig.savefig(OUT/'headline_accuracy.png',dpi=160);plt.close(fig)
    print('DONE',flush=True)
if __name__=='__main__':main()

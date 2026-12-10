import os
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from psy import *
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score,f1_score,precision_score,recall_score,roc_auc_score
from scipy.sparse import hstack, csr_matrix
df=pd.read_csv(sys.argv[1])[['full_text','label']].drop_duplicates('full_text').reset_index(drop=True)
df['y']=(df.label=='stres').astype(int)
df['raw_m']=df.full_text.apply(mask)
df['w']=df.full_text.apply(clean); df['w_m']=df.raw_m.apply(clean)
df['w_m']=df.w_m.apply(mask)  # mask again after slang normalisation
df['hs']=df.w.apply(lambda t:has_kw(t,S+EXTRA_S)); df['hn']=df.w.apply(lambda t:has_kw(t,N))
df['hard']=((df.y==1)&(~df.hs|df.hn))|((df.y==0)&df.hs)
P=np.array([psy(t) for t in df.full_text]); PM=np.array([psy(t) for t in df.raw_m])
print('n',len(df),'hard',df.hard.sum(), (df.hard&(df.y==1)).sum())
def rule(d): return np.where(d.hs&~d.hn,1,np.where(d.hn&~d.hs,0,1))
def lexpred(Pm): s=-Pm[:,FEATS.index('lex_sum')]; return (s>0).astype(int), s
def W(ng=(1,2)): return TfidfVectorizer(ngram_range=ng,sublinear_tf=True,min_df=1)
def C(): return TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),sublinear_tf=True,min_df=2)
def fit_eval(name, tr, te_sets):
    """returns dict cond-> (pred,score)"""
    out={}
    y=tr.y.values
    if name=='Word TF-IDF + SVM':
        m=make_pipeline(W(),LinearSVC()).fit(tr.w,y)
        for k,(d,col) in te_sets.items(): out[k]=(m.predict(d[col[0]]),m.decision_function(d[col[0]]))
    elif name=='Char n-gram TF-IDF + SVM':
        m=make_pipeline(C(),LinearSVC()).fit(tr.w,y)
        for k,(d,col) in te_sets.items(): out[k]=(m.predict(d[col[0]]),m.decision_function(d[col[0]]))
    elif name=='Psycholinguistic + lexicon (LR)':
        sc=StandardScaler().fit(P[tr.index]); m=LogisticRegression(max_iter=3000,C=1.0).fit(sc.transform(P[tr.index]),y)
        for k,(d,col) in te_sets.items():
            X=sc.transform((PM if col[1] else P)[d.index]); out[k]=(m.predict(X),m.decision_function(X))
    elif name.startswith('Keyword-masked training'):
        # train on masked text: word+char TF-IDF; plus psy features computed on masked text (combined variant)
        comb='psycholinguistic' in name
        vw=W().fit(tr.w_m); vc=C().fit(tr.w_m)
        sc=StandardScaler().fit(PM[tr.index])
        def X(d,txt,Pmat): 
            parts=[vw.transform(d[txt]),vc.transform(d[txt])]
            if comb: parts.append(csr_matrix(sc.transform(Pmat[d.index])*0.5))
            return hstack(parts).tocsr()
        m=LogisticRegression(max_iter=5000,C=4.0).fit(X(tr,'w_m',PM),y)
        for k,(d,col) in te_sets.items():
            Xt=X(d,col[0],PM if col[1] else P); out[k]=(m.predict(Xt),m.decision_function(Xt))
    return out
MODELS=['Word TF-IDF + SVM','Char n-gram TF-IDF + SVM','Psycholinguistic + lexicon (LR)','Keyword-masked training (word+char)','Keyword-masked training + psycholinguistic']
def mets(y,p,s=None):
    r=dict(acc=accuracy_score(y,p),P=precision_score(y,p,zero_division=0),R=recall_score(y,p),F1=f1_score(y,p),mF1=f1_score(y,p,average='macro'))
    r['AUC']=roc_auc_score(y,s) if s is not None and len(set(y))>1 else np.nan; return r
# ---------- A. thesis split
tr,tmp=train_test_split(df,test_size=0.30,random_state=42,stratify=df.y)
va,te=train_test_split(tmp,test_size=0.50,random_state=42,stratify=tmp.y)
print('split',len(tr),len(va),len(te),te.y.sum(),'hard test',te.hard.sum())
sets={'orig':(te,('w',False)),'masked':(te,('w_m',True))}
rows=[]
yt=te.y.values; h=te.hard.values
rows.append(('Keyword rule','orig',mets(yt,rule(te))))
for cond,Pm in [('orig',P),('masked',PM)]:
    p,s=lexpred(Pm[te.index]); rows.append(('InSet lexicon (unsupervised)',cond,mets(yt,p,s)))
for mname in MODELS:
    o=fit_eval(mname,tr,sets)
    for cond,(p,s) in o.items():
        rows.append((mname,cond,mets(yt,p,s)))
        if cond=='orig': rows.append((mname,'hard15',dict(acc=(p[h]==yt[h]).mean(),n=h.sum())))
R=pd.DataFrame([dict(model=a,cond=b,**c) for a,b,c in rows]); pd.set_option('display.width',200)
print(R.round(3).to_string())
OUT=os.path.join(ROOT,'outputs'); os.makedirs(OUT,exist_ok=True)
R.to_csv(os.path.join(OUT,'split_results.csv'),index=False)
# ---------- B. repeated CV 5x5 with pooled hard subset
rskf=RepeatedStratifiedKFold(n_splits=5,n_repeats=5,random_state=7)
cv=[]
for f,(a,b) in enumerate(rskf.split(df,df.y)):
    trf,tef=df.iloc[a],df.iloc[b]; y=tef.y.values; hh=tef.hard.values
    res={'Keyword rule':{'orig':(rule(tef),None)}}
    for cond,Pm in [('orig',P),('masked',PM)]:
        p,s=lexpred(Pm[tef.index]); res.setdefault('InSet lexicon (unsupervised)',{})[cond]=(p,s)
    for mname in MODELS: res[mname]=fit_eval(mname,trf,{'orig':(tef,('w',False)),'masked':(tef,('w_m',True))})
    for mname,o in res.items():
        for cond,(p,s) in o.items():
            m=mets(y,p,s); m.update(model=mname,cond=cond,fold=f); cv.append(m)
            if cond=='orig':
                cv.append(dict(model=mname,cond='hard',fold=f,acc=(p[hh]==y[hh]).mean(),mF1=f1_score(y[hh],p[hh],average='macro'),F1=f1_score(y[hh],p[hh]),nh=hh.sum()))
CV=pd.DataFrame(cv); CV.to_csv(os.path.join(OUT,'cv_results.csv'),index=False)
agg=CV.groupby(['model','cond'])[['acc','F1','mF1','AUC']].agg(['mean','std']).round(3)
print(agg.to_string())

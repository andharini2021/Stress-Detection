import os
import sys,re,pandas as pd,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from feats import *
from sklearn.model_selection import train_test_split
raw=pd.read_csv(sys.argv[1],dtype={'id_str':str,'conversation_id_str':str,'user_id_str':str})
n_raw=len(raw)
d=raw[['id_str','created_at','full_text','label']].drop_duplicates('full_text').reset_index(drop=True)
n_dup=n_raw-len(d)
d['label_encoded']=(d.label=='stres').astype(int)
d['text_clean']=d.full_text.apply(clean)
d['text_clean_masked']=d.full_text.apply(lambda t: re.sub(r'\s+',' ',mask(clean(mask(t)))).strip())
d['has_stress_keyword']=d.text_clean.apply(lambda t:has_kw(t,S+EXTRA_S)).astype(int)
d['has_nonstress_keyword']=d.text_clean.apply(lambda t:has_kw(t,N)).astype(int)
y=d.label_encoded
d['keyword_inconsistent']=(((y==1)&((d.has_stress_keyword==0)|(d.has_nonstress_keyword==1)))|((y==0)&(d.has_stress_keyword==1))).astype(int)
tr,tmp=train_test_split(d,test_size=0.30,random_state=42,stratify=d.label_encoded)
va,te=train_test_split(tmp,test_size=0.50,random_state=42,stratify=tmp.label_encoded)
d['split']=''
d.loc[tr.index,'split']='train'; d.loc[va.index,'split']='validation'; d.loc[te.index,'split']='test'
# patterns for the 19 inconsistent test tweets (manual reading); keys are SHA-256 prefixes of id_str
pat={}
import hashlib
def setp(h,p):  # tweets are identified by a short hash of id_str, so no tweet text or ID is published
    m=d[(d.split=='test')&(d.keyword_inconsistent==1)&(d.id_str.apply(lambda i:hashlib.sha256(i.encode()).hexdigest()[:12])==h)]
    assert len(m)==1,(h,len(m)); pat[m.index[0]]=p
NEG='Negated or exhausted use of a positive word'; NON='Non-stress use of a stress word'; MIX='Mixed affect'; DEB='Debatable label'
for s in ['2162b30bf119','8df6d9d1acc3','3d3609e7f04d','e7768fffc70b']: setp(s,NEG)
for s in ['f969a4082a29','07ecd903e4ad','33bc758f972f','8419e971be14','7d6dd744d210','7fc3a84128f0']: setp(s,NON)
for s in ['293f7b6f72ea','9b2bef7094b0','c2f9966751a2']: setp(s,MIX)
for s in ['1a13cba82cb8','ee989c08a034','4f96a8272d12','ff1d0e8ef7b2','66698de071d8','cdc32397cb42']: setp(s,DEB)
d['inconsistency_pattern']=''
for i,p in pat.items(): d.loc[i,'inconsistency_pattern']=p
# ---------- checks
chk=[]
ids={s:set(d[d.split==s].id_str) for s in ['train','validation','test']}
chk.append(('Rows in dataset.csv',n_raw,'2024'))
chk.append(('Duplicate texts removed',n_dup,'13'))
chk.append(('Rows after deduplication',len(d),'2011'))
chk.append(('Train / validation / test sizes',f"{len(tr)} / {len(va)} / {len(te)}",'1407 / 302 / 302 (70/15/15)'))
chk.append(('Overlap between splits (IDs)',len(ids['train']&ids['validation'])+len(ids['train']&ids['test'])+len(ids['validation']&ids['test']),'0'))
for s,g in [('train',tr),('validation',va),('test',te)]:
    chk.append((f'Stress share in {s}',f"{g.label_encoded.mean():.3f}",f"{d.label_encoded.mean():.3f} (stratified)"))
chk.append(('Test stress / non-stress',f"{te.label_encoded.sum()} / {(1-te.label_encoded).sum()}",'177 / 125 (matches Table 6)'))
left=sum(1 for t in d.text_clean_masked for w in t.split() if (has_kw(w,S+EXTRA_S) or has_kw(w,N)))
chk.append(('Seed keywords left after masking',left,'0'))
tei=d[(d.split=='test')&(d.keyword_inconsistent==1)]
chk.append(('Keyword-inconsistent tweets in test (stress / non-stress)',f"{len(tei)} ({tei.label_encoded.sum()} / {(1-tei.label_encoded).sum()})",'19 (13 / 6), as in Table 9'))
ci=d[d.keyword_inconsistent==1]
chk.append(('Keyword-inconsistent tweets in corpus (stress / non-stress)',f"{len(ci)} ({ci.label_encoded.sum()} / {(1-ci.label_encoded).sum()})",'175 (90 / 85)'))
rule=np.where((te.has_stress_keyword==1)&(te.has_nonstress_keyword==0),1,np.where((te.has_nonstress_keyword==1)&(te.has_stress_keyword==0),0,1)) if False else None
t2=d[d.split=='test']; r=np.where((t2.has_stress_keyword==1)&(t2.has_nonstress_keyword==0),1,np.where((t2.has_nonstress_keyword==1)&(t2.has_stress_keyword==0),0,1))
chk.append(('Keyword-rule accuracy on test',f"{(r==t2.label_encoded).mean():.3f}",'0.967 (Table 7)'))
C=pd.DataFrame(chk,columns=['Check','Result','Expected'])
C['Status']=[ 'OK' if str(a).replace(',','')==str(b).split(' ')[0].replace(',','') or (isinstance(a,str) and a.split(' (')[0]==b.split(' (')[0]) else 'see note' for a,b in zip(C.Result,C.Expected)]
print(C.to_string())
OUT=os.path.join(ROOT,'outputs'); os.makedirs(OUT,exist_ok=True)
d.drop(columns=['full_text']).to_csv(os.path.join(OUT,'dataset_flags_no_text.csv'),index=False)  # no tweet text is written
d.to_pickle(os.path.join(OUT,'dataset_with_text.pkl'))  # local use only; do not publish
C.to_csv(os.path.join(OUT,'build_checks.csv'),index=False)


import re, numpy as np, pandas as pd, openpyxl, os
from feats import *   # keywords, mask(), has_kw(), clean(), SL (slang), LEX (InSet), NEGW
wb=openpyxl.load_workbook(os.path.join(ROOT,'data','Supplementary_Table_S1.xlsx'),read_only=True,data_only=True)
rows=list(wb['S1b Word list'].iter_rows(min_row=4,values_only=True)); rows=[r for r in rows if r[0]]
CATS=[]; SINGLE={}; PHR={}
NEGEQ={'tidak','enggak','tak'}
def canon(t): return 'tidak' if t in NEGEQ else t
for r in rows:
    if r[9]!='Included': continue
    c=r[0]
    if c not in CATS: CATS.append(c); SINGLE[c]=set(); PHR[c]=[]
    form=str(r[2]).lower().strip().split()
    if len(form)==1: SINGLE[c].add(form[0])
    else: PHR[c].append(tuple([canon(form[0])]+form[1:]))
# project-specific corrections of S1d
CORR={}
for a,b in [('ndak','tidak'),('indak','tidak'),('kagak','enggak'),('gua','gue'),('gweh','gue'),('lo','lu'),('anjg','anjing'),('njing','anjing'),('bgst','bangsat'),('kpdmu','kepadamu'),('temenku','temanku'),('tau','tahu'),('tauk','tahu'),('gktau','enggak tahu'),('gatahu','enggak tahu'),('ajg','anjing'),('anjink','anjing'),('anjr','anjir'),('bjir','anjir'),('anjai','anjay'),('bangsad','bangsat'),('bagsat','bangsat'),('kntl','kontol'),('alhamdulillaah','alhamdulillah'),('alhamdullillah','alhamdulillah'),('bismilah','bismillah'),('allaah','allah'),('yallah','ya allah'),('faham','paham'),('sedar','sadar'),('kpikiran','kepikiran'),('ntahlah','entahlah'),('pernh','pernah'),('tidor','tidur'),('smuanya','semuanya'),('smwa','semua'),('sekola','sekolah'),('pcr','pacar'),('tdrnya','tidurnya'),('mengantuk','ngantuk'),('nanges','menangis'),('ngapa','kenapa'),('kenapasi','kenapa sih'),('gweeh','gue'),('gwah','gue'),('akugak','aku enggak'),('blio','beliau'),('belio','beliau'),('diya','dia'),('kelen','kalian'),('tulul','tolol'),('anjrot','anjrit'),('ibun','ibu'),('adeek','adik'),('semuanyah','semuanya')]: CORR[a]=b
LAUGH_RE=re.compile(r'^(?:w[wk]*k[wk]*|(?:a?(?:ha|he|hi)){2,}h?|(?:xi){2,}|(?:hue){2,}|awok(?:a?wok)+)$')
def is_laugh(w):
    w3=re.sub(r'(.)\1{2,}',r'\1',w)
    if w3=='wk': return True
    return (len(w3)>=3 and set(w3)<=set('wk') and 'w' in w3 and 'k' in w3) or bool(LAUGH_RE.match(w3))
ENCL_KU=set('bangku berlaku bersuku diaku dipaku dipangku haiku memaku memangku membeku mengaku ngaku pangku pelaku perilaku selaku sudoku tengku terpaku tungku zhengku'.split())
ENCL_MU=set('berilmu bertamu bertemu dijamu diramu ditemu ketemu ktemu mengemu menjamu meramu'.split())
FPS_FORMS=SINGLE['First-person singular']; SP_FORMS=SINGLE['Second person']
VOCAB=set(SL.values())|set(LEX)|set().union(*SINGLE.values())|set(CORR.values())
def norm_tok(w):
    if is_laugh(w): return [w]
    runs=bool(re.search(r'(.)\1{2,}',w))
    t2=re.sub(r'(.)\1{2,}',r'\1\1',w); t1=re.sub(r'(.)\1{2,}',r'\1',w)
    cands=[w] if not runs else []
    cands+=[t2,t1] if runs else []
    cands2=[]
    for c in cands+([w] if runs else []):
        cands2.append(c)
        if len(c)>2 and c[-1]==c[-2]: cands2.append(c[:-1])
    for c in cands2:
        if c in CORR: return CORR[c].split()
        if c in SL: return str(SL[c]).split()
        if c in VOCAB: return [c]
    return [t1]
def mtokens(t):
    t=t.lower(); t=re.sub(r'https?://\S+|www\.\S+|@\w+|#\w+',' ',t); t=re.sub(r'[^a-z\s]',' ',t)
    out=[]
    for w in t.split(): out+=norm_tok(w)
    return out
SEEDS=S+N+EXTRA_S
LEX2=dict(LEX)
FEATS=CATS+['excl','quest','elong','caps','reply','n_tok','lex_pos','lex_neg','lex_sum']
def psy(raw):
    toks=mtokens(raw); n=max(len(toks),1)
    cnt=dict.fromkeys(CATS,0)
    for c in CATS:
        used=set()
        for ph in PHR[c]:
            L=len(ph)
            for i in range(len(toks)-L+1):
                if i in used: continue
                seg=[canon(toks[i])]+toks[i+1:i+L]
                if tuple(seg)==ph: cnt[c]+=1; used.update(range(i,i+L))
        for i,w in enumerate(toks):
            if i in used: continue
            hit = w in SINGLE[c]
            if c=='Laughter': hit = hit or is_laugh(w)
            if c=='First-person singular' and not hit:
                m=re.match(r'^(.*?)kuu?$',w); hit = bool(m and len(m.group(1))>=3 and w not in ENCL_KU and w not in FPS_FORMS)
            if c=='Second person' and not hit:
                m=re.match(r'^(.*?)muu?$',w); hit = bool(m and len(m.group(1))>=3 and w not in ENCL_MU and w not in SP_FORMS)
            cnt[c]+=hit
    at=re.findall(r'[A-Za-z]+',raw)
    lp=ln=0
    ltoks=[SL.get(w,w) for w in (x.lower() for x in re.findall(r'[a-zA-Z]+',raw))]  # InSet scoring uses colloquial-lexicon normalisation only
    for i,w in enumerate(ltoks):
        s=LEX2.get(w,0)
        if s and any(x in NEGW for x in ltoks[max(0,i-2):i]): s=-s
        if s>0: lp+=s
        elif s<0: ln+=s
    na=max(len(at),1)
    return [cnt[c]/n for c in CATS]+[raw.count('!'),raw.count('?'),len(re.findall(r'([a-zA-Z])\1{2,}',raw)),sum(w.isupper() and len(w)>1 for w in at)/na,int(raw.strip().startswith('@')),len(at),lp/n,ln/n,(lp+ln)/n]

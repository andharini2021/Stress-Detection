import os, re, numpy as np, pandas as pd
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L=os.path.join(ROOT,'data','lexicons')+os.sep  # positive.tsv, negative.tsv (InSet), slang.csv (colloquial Indonesian lexicon); see download_lexicons.py
slang=pd.read_csv(L+'slang.csv').drop_duplicates('slang'); SL=dict(zip(slang.slang.astype(str),slang.formal.astype(str)))
pos=pd.read_csv(L+'positive.tsv',sep='\t'); neg=pd.read_csv(L+'negative.tsv',sep='\t')
LEX={}
for d in (pos,neg):
    for w,s in zip(d.word.astype(str),d.weight): LEX[w]=LEX.get(w,0)+s
S="capek lelah tertekan pusing beban stress stres frustasi kewalahan panik menegangkan sedih kecewa marah takut overthinking insomnia susah tekanan".split()
N="gembira senang bahagia rileks santai nyaman lega menenangkan damai bersyukur beruntung sabar optimis berani semangat segar riang".split()
EXTRA_S=['cape','cpk','nyedih','strees','pusyi']  # spelling variants of the seed keywords
KW=S+N+EXTRA_S
_kw=re.compile(r'\b\w*(?:'+'|'.join(sorted(KW,key=len,reverse=True))+r')\w*\b',re.I)
_ok={'legal','kolega','legalitas','caper','capernya','caperr'}
def mask(t,tok=' '):
    return _kw.sub(lambda m: m.group(0) if m.group(0).lower() in _ok else tok, t)
def has_kw(t,lst):
    pat=re.compile(r'\w*(?:'+'|'.join(lst)+r')\w*')
    return any(pat.fullmatch(w) and w not in _ok for w in re.findall(r'\w+',t.lower()))
def clean(t):
    t=t.lower(); t=re.sub(r'http\S+|@\w+|#\w+',' ',t); t=re.sub(r'(.)\1{2,}',r'\1',t)
    t=re.sub(r'[^a-z\s]',' ',t); return ' '.join(SL.get(w,w) for w in t.split())
NEGW=set('tidak tak ga gak nggak enggak engga ngga gk g bukan belum jangan jgn blm ndak kagak gausah'.split())
FPS=set('aku saya gue gua gw ak sy ane aq daku'.split()); FPP=set('kita kami'.split()); SP=set('kamu lu lo elu kau km anda lau'.split())
ABS=set('selalu semua semuanya seluruh total terus pasti mutlak setiap tiap sepenuhnya'.split())
INT=set('banget bgt bngt sangat parah amat sekali bener beneran bnr'.split())
PROF=set('anjir anjing anjrit anjay njir njing bangsat bgst bangke bangkek sialan sial tai kontol babi goblok tolol bego brengsek asu jancok kampret anjg anj'.split())
LAUGH=re.compile(r'\b(wk(wk)+|(ha){2,}|(he){2,}|awok\w*|xixi\w*|kwkw\w*)\b')
WORK=set('deadline tugas kerja kerjaan skripsi ujian lembur kuliah revisi uts uas kantor bos dosen laporan tagihan utang hutang duit uang gaji'.split())
SLEEP=set('tidur begadang ngantuk bangun mimpi'.split())
BODY=set('sakit kepala demam badan perut mual lapar'.split())
CRY=set('nangis menangis nangisin tangis'.split())
QW=set('kenapa mengapa gimana bagaimana apa kapan'.split())
NEG_E=set('😭😢😞😔😩😫😤😡🥲💔😣😖😓😰😥🙃😒')
POS_E=set('😊😁😂🤣🥰😍✨🙏🥳😆😄😘💕💖🤗👍')
FEATS=['n_tok','fps','fpp','sp','neg','abs','int','prof','laugh','work','sleep','body','cry','qword','excl','quest','elong','caps','emo_neg','emo_pos','reply','lex_pos','lex_neg','lex_sum']
def psy(raw):
    toks=re.findall(r'[a-zA-Z]+',raw); low=[w.lower() for w in toks]; norm=[SL.get(w,w) for w in low]; n=max(len(norm),1)
    c=lambda S_: sum(w in S_ for w in norm)/n
    # lexicon with negation flip
    lp=ln=0
    for i,w in enumerate(norm):
        s=LEX.get(w,0)
        if s and any(x in NEGW for x in norm[max(0,i-2):i]): s=-s
        if s>0: lp+=s
        elif s<0: ln+=s
    return [len(norm),c(FPS)+sum(w.endswith('ku') and len(w)>4 for w in norm)/n,c(FPP),c(SP),c(NEGW),c(ABS),c(INT),c(PROF),len(LAUGH.findall(raw.lower()))/n,c(WORK),c(SLEEP),c(BODY),c(CRY),c(QW),
            raw.count('!'),raw.count('?'),len(re.findall(r'([a-zA-Z])\1{2,}',raw)),sum(w.isupper() and len(w)>1 for w in toks)/n,
            sum(ch in NEG_E for ch in raw),sum(ch in POS_E for ch in raw),int(raw.strip().startswith('@')),lp/n,ln/n,(lp+ln)/n]

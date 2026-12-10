"""Download the two third-party lexicons used by the scripts into data/lexicons/.

  InSet (Koto & Rahmaningtyas, 2017): https://github.com/fajri91/InSet
  Colloquial Indonesian lexicon (Salsabila et al., 2018): https://github.com/nasalsabila/kamus-alay

Check the licence of each repository before reuse. Run once: python src/download_lexicons.py
"""
import os, urllib.request
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(ROOT, 'data', 'lexicons'); os.makedirs(DEST, exist_ok=True)
FILES = {
    'positive.tsv': 'https://raw.githubusercontent.com/fajri91/InSet/master/positive.tsv',
    'negative.tsv': 'https://raw.githubusercontent.com/fajri91/InSet/master/negative.tsv',
    'slang.csv': 'https://raw.githubusercontent.com/nasalsabila/kamus-alay/master/colloquial-indonesian-lexicon.csv',
}
for name, url in FILES.items():
    urllib.request.urlretrieve(url, os.path.join(DEST, name)); print('saved', name)

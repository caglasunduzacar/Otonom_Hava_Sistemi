# RTDETR TEST KODU.


import os, glob, json
from google.colab import drive

if not os.path.exists('/content/drive/MyDrive'):
    drive.mount('/content/drive')

search_terms = ['0.8911', '0.8396', 'RT-DETR-L TEST SONUÇLARI', '0.8441']

# 1. Tüm .ipynb dosyalarında ara (hem kod hem çıktı içinde)
nbs = sorted(set(
    glob.glob('/content/*.ipynb') +
    glob.glob('/content/drive/MyDrive/**/*.ipynb', recursive=True)
))

found_any = False
for nb in nbs:
    try:
        with open(nb, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for idx, cell in enumerate(data.get('cells', []), start=1):
            src = ''.join(cell.get('source', []))
            outputs_txt = ''
            for out in cell.get('outputs', []):
                outputs_txt += ''.join(out.get('text', []))
                if 'data' in out and 'text/plain' in out['data']:
                    outputs_txt += ''.join(out['data']['text/plain'])
            combined = src + '\n' + outputs_txt
            if any(t in combined for t in search_terms):
                found_any = True
                print("=" * 75)
                print(f"📘 Defter : {nb}")
                print(f"🔢 Hücre  : {idx} ({cell.get('cell_type')})")
                print("-" * 75)
                print(src)
    except Exception:
        pass

# 2. .py dosyalarında ara
pys = sorted(set(
    glob.glob('/content/**/*.py', recursive=True) +
    glob.glob('/content/drive/MyDrive/**/*.py', recursive=True)
))
for py in pys:
    try:
        with open(py, 'r', encoding='utf-8', errors='ignore') as f:
            txt = f.read()
        if 'rtdetr' in txt.lower() and ('.val(' in txt or 'test sonuçlari' in txt.lower()):
            print(f"🐍 İlgili .py dosyası: {py}")
    except Exception:
        pass

if not found_any:
    print("ℹ️ Bu oturumda veya kayıtlı defterlerde bu çıktı metni bulunamadı (farklı bir Google hesabında veya kaydedilmemiş hücrede kalmış olabilir).")

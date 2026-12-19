import json
from pathlib import Path
import pandas as pd
import yaml

KEYS = ['model', 'epochs', 'imgsz', 'batch', 'close_mosaic', 'optimizer', 'lr0', 'momentum', 'weight_decay', 'seed']
rows = []
for args_file in sorted(Path('results').rglob('args.yaml')):
    cfg = yaml.safe_load(args_file.read_text(encoding='utf-8'))
    row = {'run_name': args_file.parent.name}
    for k in KEYS:
        row[k] = cfg.get(k)
    rows.append(row)

df = pd.DataFrame(rows)
out_dir = Path('results/04_hiperparametre_kaniti')
out_dir.mkdir(parents=True, exist_ok=True)
df.to_csv(out_dir / 'hiperparametre_esitlik_kaniti.csv', index=False)
(out_dir / 'hiperparametre_esitlik_kaniti.json').write_text(df.to_json(orient='records', indent=2, force_ascii=False), encoding='utf-8')

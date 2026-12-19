import json
from pathlib import Path
import pandas as pd, yaml

proof = {}
for af in sorted(Path('runs_multiseed').rglob('args.yaml')):
    a = yaml.safe_load(af.read_text(encoding='utf-8'))
    proof[af.parent.name] = {k: a.get(k) for k in ['model','epochs','imgsz','batch','close_mosaic','optimizer','lr0','seed']}
Path('results/04_hiperparametre_kaniti/hiperparametre_esitlik_kaniti.json').write_text(json.dumps(proof, indent=2), encoding='utf-8')

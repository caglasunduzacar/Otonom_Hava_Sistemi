import json
from pathlib import Path
import pandas as pd, yaml
rows = [{'run': p.parent.name, **yaml.safe_load(p.read_text())} for p in Path('results').rglob('args.yaml')]
pd.DataFrame(rows).to_csv('results/04_hiperparametre_kaniti/param_kanit.csv', index=False)

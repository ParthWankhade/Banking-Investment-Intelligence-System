from __future__ import annotations
import importlib.util,json
from pathlib import Path
source=Path(__file__).resolve().parents[3]/"tests/test_duplicate_safe_split.py"
spec=importlib.util.spec_from_file_location("duplicate_safe_split_checks",source)
module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
results=[]
for name,value in vars(module).items():
    if name.startswith("test_") and callable(value):
        try: value(); results.append({"test":name,"status":"PASS","error":""})
        except Exception as exc: results.append({"test":name,"status":"FAIL","error":f"{type(exc).__name__}: {exc}"})
print(json.dumps(results,indent=2))
if any(r["status"]!="PASS" for r in results): raise SystemExit(1)

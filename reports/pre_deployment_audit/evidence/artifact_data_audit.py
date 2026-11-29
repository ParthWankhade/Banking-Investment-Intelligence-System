from __future__ import annotations
import hashlib,json,sys,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, pandas as pd, scipy, sklearn, streamlit
from PIL import Image
import joblib
ROOT=Path(__file__).resolve().parents[3]
result={"environment":{"python":sys.version.split()[0],"numpy":np.__version__,"scipy":scipy.__version__,"scikit_learn":sklearn.__version__,"pandas":pd.__version__,"streamlit":streamlit.__version__},"datasets":{},"metrics":{},"artifacts":{},"charts":[],"integrity":{"checked":0,"mismatches":[]}}
m1=pd.read_csv(ROOT/"data/raw/01_original_dataset.csv")
result["datasets"]["model1"]={"shape":list(m1.shape),"records":len(m1),"columns":len(m1.columns),"feature_columns_from_manifest":len(json.loads((ROOT/"data/splits/duplicate_safe_v2/manifest.json").read_text(encoding="utf-8"))["model_feature_columns"]),"target_counts":m1.y.value_counts().to_dict(),"missing_cells":int(m1.isna().sum().sum())}
m2=pd.read_csv(ROOT/"data/model2/raw/CODED_DATA(paper).csv")
ready=pd.read_csv(ROOT/"data/model2/model2_ready.csv")
expected=((m2.BI1+m2.BI2)/2).to_numpy()
result["datasets"]["model2"]={"shape":list(m2.shape),"records":len(m2),"columns":len(m2.columns),"missing_cells":int(m2.isna().sum().sum()),"exact_duplicate_rows":int(m2.duplicated().sum()),"beh_equals_mutual_funds_all_rows":bool(m2.BEH.equals(m2.MUTUAL_FUNDS)),"goal_unique_values":int(m2.GOAL.nunique()),"bi_score_formula_matches_model_ready":bool("BI_SCORE" in ready and np.allclose(ready.BI_SCORE.to_numpy(),expected)),"features_in_metadata":json.loads((ROOT/"ml/model2/artifacts/model_metadata.json").read_text(encoding="utf-8"))["features"]}
config=json.loads((ROOT/"reports/model_training/duplicate_safe_v2/training_configuration.json").read_text(encoding="utf-8"))
m1metrics=json.loads((ROOT/"reports/model_evaluation/duplicate_safe_v2/test_metrics.json").read_text(encoding="utf-8"))
cm=pd.read_csv(ROOT/"reports/model_evaluation/duplicate_safe_v2/confusion_matrix.csv",index_col=0)
cv=pd.read_csv(ROOT/"reports/model_training/duplicate_safe_v2/model_comparison_summary.csv")
result["metrics"]["model1"]={"selected_model":config["selected_model"],"scikit_learn_version":config["scikit_learn_version"],"cv_mean_f1":float(cv.loc[cv.model=="random_forest","mean_f1"].iloc[0]),"cv_sd_f1":float(cv.loc[cv.model=="random_forest","std_f1"].iloc[0]),**m1metrics,"confusion_matrix":cm.to_numpy().tolist(),"confusion_total":int(cm.to_numpy().sum())}
m2metrics=pd.read_csv(ROOT/"reports/model2/model_comparison.csv").set_index("model").loc["Lasso"]
m2meta=json.loads((ROOT/"ml/model2/artifacts/model_metadata.json").read_text(encoding="utf-8"))
result["metrics"]["model2"]={"selected_model":m2meta["model_name"],"alpha":m2meta["best_params"]["model__alpha"],"training_rows":m2meta["training_rows"],"test_rows":m2meta["test_rows"],"cv_rmse_mean":float(m2metrics.cv_rmse_mean),"cv_rmse_std":float(m2metrics.cv_rmse_std),"test_mae":float(m2metrics.test_mae),"test_mse":float(m2metrics.test_mse),"test_rmse":float(m2metrics.test_rmse),"test_r2":float(m2metrics.test_r2)}
m1model=joblib.load(ROOT/"ml/saved_models/duplicate_safe_v2/selected_model.joblib")
m2model=joblib.load(ROOT/"ml/model2/artifacts/intention_pipeline.joblib")
result["artifacts"]={"model1_loaded":True,"model1_estimator":type(m1model[-1]).__name__,"model1_sklearn":sklearn.__version__,"model2_loaded":True,"model2_estimator":type(m2model[-1]).__name__,"model2_sklearn":sklearn.__version__}
manifest=json.loads((ROOT/"reports/integrity/phase2L_artifact_manifest.json").read_text(encoding="utf-8"))
for item in manifest["files"]:
    p=ROOT/item["path"]
    result["integrity"]["checked"]+=1
    if not p.is_file(): result["integrity"]["mismatches"].append({"path":item["path"],"issue":"missing"}); continue
    digest=hashlib.sha256(p.read_bytes()).hexdigest(); size=p.stat().st_size
    if digest!=item["sha256"] or size!=item["file_size_bytes"]: result["integrity"]["mismatches"].append({"path":item["path"],"issue":"hash or size mismatch"})
for p in sorted((ROOT/"reports").rglob("*")):
    if not p.is_file() or p.suffix.lower() not in {".png",".svg"}: continue
    record={"path":p.relative_to(ROOT).as_posix(),"bytes":p.stat().st_size,"format":p.suffix.lower()}
    if p.suffix.lower()==".png":
        with Image.open(p) as im: im.verify()
        with Image.open(p) as im: record.update({"width":im.width,"height":im.height})
    else:
        ET.parse(p)
    result["charts"].append(record)
print(json.dumps(result,indent=2,ensure_ascii=False))

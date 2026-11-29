from __future__ import annotations
import csv,io,json,sys
from pathlib import Path
from streamlit.testing.v1 import AppTest
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from utils import prediction
model=prediction._load_saved_pipeline(); schema=prediction.get_model_schema(model)
base={"age":42,"campaign":1,"pdays":999,"previous":0,"emp.var.rate":-1.8,"cons.price.idx":92.893,"cons.conf.idx":-46.2,"euribor3m":1.313,"nr.employed":5099.1,"job":"admin.","marital":"married","education":"university.degree","default":"no","housing":"yes","loan":"no","contact":"cellular","month":"nov","day_of_week":"mon","poutcome":"nonexistent"}
rows=[]
for ix in range(2):
    row=dict(base,extra_note="=1+1")
    if ix==1: row["age"]="not-a-number"
    rows.append(row)
buf=io.StringIO(newline="")
writer=csv.DictWriter(buf,fieldnames=[*schema.required_upload_fields,"extra_note"])
writer.writeheader(); writer.writerows(rows)
app=AppTest.from_file(str(ROOT/"main.py")).run().switch_page("pages/8_Bulk_Prediction.py").run()
app.file_uploader[0].set_value(("synthetic_audit.csv",buf.getvalue().encode("utf-8"),"text/csv"))
app.form_submit_button[0].click().run()
errors=[str(getattr(x,"value",x)) for x in app.exception]
report={"status":"FAIL" if errors else "PASS","exceptions":errors,"metric_count":len(app.metric),"dataframe_count":len(app.dataframe),"download_button_count":len(app.download_button),"warnings":[str(getattr(x,"value",x)) for x in app.warning],"successes":[str(getattr(x,"value",x)) for x in app.success],"record_count":2,"expected_valid_predictions":1,"expected_invalid_rows":1,"fixture_contains_formula_text":True}
print(json.dumps(report,indent=2,ensure_ascii=False))
if errors or not app.download_button or len(app.dataframe)<2: raise SystemExit(1)

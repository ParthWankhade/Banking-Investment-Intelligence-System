from __future__ import annotations
import json, sys
from pathlib import Path
from streamlit.testing.v1 import AppTest
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
results=[]

def set_key(app,key,value):
    widgets=app.get_by_key(key)
    widgets.set_value(value)

def record(name,app,extra=None):
    exceptions=[str(getattr(x,"value",x)) for x in app.exception]
    results.append({"test":name,"status":"FAIL" if exceptions else "PASS","exceptions":exceptions,"metrics":[str(getattr(x,"value",x)) for x in app.metric],"errors":[str(getattr(x,"value",x)) for x in app.error],"successes":[str(getattr(x,"value",x)) for x in app.success],"extra":extra or {}})

# Customer form: verify required-field feedback, then submit safe synthetic values.
app=AppTest.from_file(str(ROOT/"main.py")).run().switch_page("pages/7_Customer_Prediction.py").run()
record("Model 1 empty submission validation",app)
app.form_submit_button[0].click().run()
record("Model 1 empty submission displays required-field errors",app)
values={"age":42,"campaign":1,"pdays":999,"previous":0,"emp.var.rate":1.1,"cons.price.idx":93.2,"cons.conf.idx":-40.0,"euribor3m":4.0,"nr.employed":5200.0}
for key,value in values.items(): set_key(app,"customer_"+key,value)
for key,value in {"job":"admin.","marital":"married","education":"university.degree","default":"no","housing":"yes","loan":"no","contact":"cellular","month":"may","day_of_week":"mon","poutcome":"nonexistent"}.items(): set_key(app,"customer_"+key,value)
app.form_submit_button[0].click().run()
record("Model 1 valid synthetic individual prediction",app,{"values":values,"synthetic_categories":"common documented categories"})

# Model 2 prediction form via an import wrapper, values remain synthetic.
def m2_prediction():
    from utils.integrated_pages import render_model2_page
    render_model2_page("prediction")
app=AppTest.from_function(m2_prediction).run()
app.form_submit_button[0].click().run()
record("Model 2 empty questionnaire validation",app)
for feature in ("FQPB","PBC1","PBC2","PBC3","PBC4","RP1","RP2","RP3","RA1","RA2","RA3"):
    set_key(app,"integrated_model2_prediction_"+feature,4)
app.form_submit_button[0].click().run()
record("Model 2 valid synthetic questionnaire prediction",app,{"responses":"all 11 ordinal items set to 4"})

# Bulk form missing-file branch (upload parsing is covered by backend tests).
app=AppTest.from_file(str(ROOT/"main.py")).run().switch_page("pages/8_Bulk_Prediction.py").run()
app.form_submit_button[0].click().run()
record("Bulk upload missing-file feedback",app)

# Layer 3 UI displays the default independent scenario; unit suite tests all 6 combinations and exact boundaries.
def layer3():
    from utils.integrated_pages import render_decision_support
    render_decision_support()
app=AppTest.from_function(layer3).run()
record("Layer 3 renders default scenario",app,{"model1":"yes","score":4.0})
print(json.dumps(results,indent=2,ensure_ascii=False))



from __future__ import annotations
import json
import sys
from pathlib import Path
from streamlit.testing.v1 import AppTest
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))

def wrap_explorer():
    from utils.integrated_pages import render_model2_page
    render_model2_page("explorer")
def wrap_eda():
    from utils.integrated_pages import render_model2_page
    render_model2_page("eda")
def wrap_preprocessing():
    from utils.integrated_pages import render_model2_page
    render_model2_page("preprocessing")
def wrap_development():
    from utils.integrated_pages import render_model2_page
    render_model2_page("development")
def wrap_cv():
    from utils.integrated_pages import render_model2_page
    render_model2_page("cv")
def wrap_evaluation():
    from utils.integrated_pages import render_model2_page
    render_model2_page("evaluation")
def wrap_prediction():
    from utils.integrated_pages import render_model2_page
    render_model2_page("prediction")
def wrap_decision():
    from utils.integrated_pages import render_decision_support
    render_decision_support()
def wrap_ethics():
    from utils.integrated_pages import render_integrated_ethics
    render_integrated_ethics()

pages=[
    ("Dashboard","main",None),
    ("Dataset Explorer","file","pages/1_Dataset_Explorer.py"),
    ("EDA & Analytics","file","pages/2_EDA_Analytics.py"),
    ("Preprocessing","file","pages/3_Preprocessing.py"),
    ("Model Development","file","pages/4_Model_Development.py"),
    ("Train/Test Split & Cross-Validation","file","pages/5_Train_Test_Split_CV.py"),
    ("Model Evaluation","file","pages/6_Model_Evaluation.py"),
    ("Customer Prediction","file","pages/7_Customer_Prediction.py"),
    ("Bulk Prediction","file","pages/8_Bulk_Prediction.py"),
    ("Investment Dataset Explorer","func",wrap_explorer),
    ("Investment EDA & Analytics","func",wrap_eda),
    ("Investment Data Preprocessing","func",wrap_preprocessing),
    ("Investment Model Development","func",wrap_development),
    ("Investment Train/Test & Cross-Validation","func",wrap_cv),
    ("Investment Model Evaluation","func",wrap_evaluation),
    ("Investment Intention Prediction","func",wrap_prediction),
    ("Cross-Layer Decision Support","func",wrap_decision),
    ("Ethical Considerations","func",wrap_ethics),
]
results=[]
for name,kind,target in pages:
    try:
        if kind=="main": app=AppTest.from_file(str(ROOT/"main.py")).run()
        elif kind=="file": app=AppTest.from_file(str(ROOT/"main.py")).run().switch_page(target).run()
        else: app=AppTest.from_function(target).run()
        exceptions=[str(getattr(x,"value",x)) for x in app.exception]
        counts={k:len(app.get(k)) for k in ("title","header","subheader","markdown","metric","dataframe","image","button","number_input","selectbox","radio","file_uploader","download_button")}
        results.append({"page":name,"status":"FAIL" if exceptions else "PASS","exceptions":exceptions,"element_counts":counts})
    except Exception as e:
        results.append({"page":name,"status":"FAIL","exceptions":[f"{type(e).__name__}: {e}"],"element_counts":{}})
print(json.dumps(results,indent=2,ensure_ascii=False))

from pathlib import Path
import csv, html, json, zipfile, os, subprocess
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports' / 'pre_deployment_audit'
EVIDENCE = OUT / 'evidence'
OUT.mkdir(parents=True, exist_ok=True)

pages = [
('Dashboard','Dashboard','PASS — AppTest rendered'),
('Dataset Explorer','Model 1','PASS — AppTest rendered'),('Exploratory Data Analysis','Model 1','PASS — AppTest rendered'),('Preprocessing','Model 1','PASS — AppTest rendered'),('Model Development','Model 1','PASS — AppTest rendered'),('Train/Test and Cross-Validation','Model 1','PASS — AppTest rendered'),('Model Evaluation','Model 1','PASS — AppTest rendered'),('Customer Prediction','Model 1','PASS — AppTest rendered'),('Bulk Prediction','Model 1','PASS — AppTest rendered'),
('Dataset Explorer','Model 2','PASS — AppTest rendered'),('Exploratory Data Analysis','Model 2','PASS — AppTest rendered'),('Preprocessing','Model 2','PASS — AppTest rendered'),('Model Development','Model 2','PASS — AppTest rendered'),('Train/Test and Cross-Validation','Model 2','PASS — AppTest rendered'),('Model Evaluation','Model 2','PASS — AppTest rendered'),('Investment Intention Prediction','Model 2','PASS — AppTest rendered'),
('Cross-Layer Decision Support','Layer 3','PASS — AppTest rendered'),('Ethical Considerations','Governance','PASS — AppTest rendered')]
with (OUT/'website_page_inventory.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['page','section','AppTest status','browser visual/responsive test']);
    w.writerows((p,s,t,'NOT TESTED — no browser automation/manual viewport check') for p,s,t in pages)

tests = [
('T001-T023','Model 1 and application unit tests','23 unittest tests','PASS','evidence/unittest_project.log'),
('T024-T034','Model 2 unit tests','11 unittest tests','PASS','evidence/unittest_model2.log'),
('T035-T041','Pytest-style extra checks','7 plain Python checks, invoked without pytest','PASS','evidence/pytest_style_checks.log'),
('T042','Streamlit page rendering','18 pages via AppTest','PASS — no page exceptions','evidence/streamlit_apptest_pages.log'),
('T043','Model 1 required fields and prediction','Empty form errors; synthetic input yielded class no, scores 65.9%/34.1%','PASS','evidence/streamlit_interactions.log'),
('T044','Model 2 questionnaire interaction','Blank inputs rejected; all 4s yielded 4.44/7','PASS','evidence/streamlit_interactions.log'),
('T045','Bulk upload UI','Missing file rejected; synthetic valid+invalid CSV gave 1 prediction and 1 invalid row','PASS','evidence/bulk_ui_test.log'),
('T046','Layer 3 default scenario','YES plus score 4.0 rendered middle-band result','PASS','evidence/streamlit_interactions.log'),
('T047','Datasets, metrics and chart files','Data checks, metric checks, 28 PNG decodes and 5 SVG parses','PASS','evidence/artifact_data_audit.log'),
('T048','Artifact integrity baseline','106 manifest-listed files; zero mismatches','PASS','evidence/artifact_data_audit.log'),
('T049','pytest CLI','pytest not installed in project venv','NOT RUN — dependency absent','evidence/pytest.log'),
('T050','Browser layout, responsive behavior, tooltips','No browser automation/manual viewport check','NOT TESTED',''),
('T051','Clean external deployment / fresh environment','No deployment attempted','NOT TESTED',''),
('T052','Fairness, probability calibration and external validity','No separate validation conducted in this audit','NOT TESTED',''),
('T053','Windows security incident reproduction','Prior 3077/3033 records inspected read-only; no additional import attempt','OBSERVED IN EVENT LOG','CodeIntegrity Operational; event record 345962')]
with (OUT/'test_case_inventory.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['ID','area','scope/result','status','evidence']); w.writerows(tests)

chart_files = sorted([*ROOT.glob('reports/**/*.png'),*ROOT.glob('reports/**/*.svg')])
chart_rows=[]
for p in chart_files:
    rel=p.relative_to(ROOT).as_posix()
    n=p.stem.lower()
    if n=='target_distribution': desc='Outcome category on x; customer records on y.'
    elif n=='age_distribution': desc='Age interval on x; customer records on y.'
    elif n=='job_subscription_rate': desc='Job on y; subscription rate on x; sample counts in tooltip/labels.'
    elif n=='month_subscription_rate': desc='Month on x; subscription rate on y.'
    elif n=='numeric_correlation_heatmap': desc='Pearson correlation between numeric fields; colors encode correlation from -1 to 1.'
    elif n=='coded_value_frequencies': desc='Observed code on x and records on y; GOAL restricted to top 20.'
    elif n=='scale_item_correlation_heatmap': desc='Scale item versus scale item; Spearman ordinal correlation.'
    elif n=='scale_item_boxplots': desc='Response code distributions for 12 feature/target items.'
    elif n=='intention_item_distributions': desc='Investment-intention item response distributions and BI1-vs-BI2 comparison.'
    elif n=='features_vs_target': desc='Questionnaire feature response distributions grouped by BI_SCORE.'
    elif n=='algorithm_rmse_comparison': desc='Model on x; holdout RMSE and cross-validation RMSE with standard-deviation error bars.'
    elif n=='cross_validation_rmse': desc='Model on y; mean cross-validation RMSE on x with standard-deviation error bars.'
    elif n=='mae_rmse_r2_comparison': desc='Three panels compare holdout MAE, RMSE and R-squared by model.'
    elif n=='best_model_diagnostics': desc='Lasso diagnostic panels: actual versus predicted, residual versus predicted, and residual histogram.'
    elif n=='permutation_importance': desc='Feature on y; increase in RMSE after permutation on x, with uncertainty.'
    elif 'confusion_matrix' in n: desc='Confusion matrix heatmap; actual and predicted class counts. Historical artifacts may refer to older model runs.'
    elif 'roc' in n: desc='ROC curve: false-positive rate on x and true-positive rate on y; identify model version from its folder.'
    elif 'precision_recall' in n: desc='Precision-recall curve: recall on x and precision on y; identify model version from its folder.'
    elif n=='model_metrics_comparison': desc='Comparison of classification metrics across models; historical artifact, not evidence for current v2 model.'
    else: desc='Static saved plot; model/version context follows its containing report folder.'
    chart_rows.append([rel,'Saved report artifact',desc,'Present; artifact validation PASS'])
dynamic = [
('Dataset Explorer — target distribution','Records by target class'),('EDA — age distribution','Age interval by customer records'),('EDA — job subscription rate','Subscription rate by job'),('EDA — month subscription rate','Subscription rate by month'),('EDA — numeric correlation heatmap','Pearson correlation between numeric fields'),('Model Development — CV F1','Mean cross-validation F1 by candidate model'),('Model Evaluation — confusion matrix','Predicted vs actual class counts'),('Model 2 — coded value frequencies','Records by observed coded value')]
for name,desc in dynamic: chart_rows.append(['Streamlit-rendered: '+name,'Interactive application chart',desc,'AppTest render PASS; visual inspection NOT TESTED'])
with (OUT/'chart_inventory.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['chart/path','kind','purpose / axes summary','validation status']); w.writerows(chart_rows)

checklist=[
('Local app availability','PASS','HTTP localhost:8501 returned 200 at audit time'),('Registered page rendering','PASS','18/18 Streamlit AppTest pages rendered'),('Automated test coverage','PASS WITH LIMIT','41 test methods/checks passed; pytest CLI absent'),('Browser visual/responsive validation','NOT TESTED','AppTest does not verify browser layout or viewport behavior'),('Model 1 saved artifact load/prediction','PASS','Saved pipeline tested; selected RF'),('Model 1 performance review','REVIEW','F1 0.4939; recall 0.6113; precision 0.4143; AP 0.4725; inspect threshold and operational costs'),('Model 1 MLP convergence','REVIEW','16 CV convergence warnings at max_iter 300; do not treat as a final optimized model'),('Model 2 saved artifact load/prediction','PASS','Lasso metadata and predictions reviewed'),('Model 2 predictive validity','REVIEW','Holdout 85; R2 0.4807, RMSE 1.058; stated intention only'),('Model 2 source documentation','REVIEW','Dataset n=423 vs linked article n=321; BEH equals MUTUAL_FUNDS in all rows despite reverse-code description'),('Layer 3 rule behavior','PASS WITH LIMIT','Six combinations and boundaries tested; rule-based illustrative scenario only'),('Feature and target leakage','PASS WITH LIMIT','duration excluded; post-call feature should remain excluded in production'),('Fairness / calibration / external validation','NOT TESTED','No such evaluation performed'),('Windows policy compatibility','BLOCKED','SAC/WDAC Code Integrity enforcement blocked SciPy cp315 extension'),('Fresh install / deployment rehearsal','NOT TESTED','No clean deployment attempted'),('Secrets/path scan','PASS WITH LIMIT','No exposed secrets or user-specific absolute paths found by scoped source scan; not a full security review'),('Encoding / UI text','REVIEW','Mojibake-looking strings should be reviewed against UTF-8 source before external release'),('External deployment decision','NOT READY','Controlled local demo only pending policy-compatible runtime and listed reviews')]
with (OUT/'deployment_readiness_checklist.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['area','status','evidence / action']); w.writerows(checklist)

summary='''# Pre-deployment audit summary

Audit date: 2026-11-29 (local machine time, Asia/Kolkata)  
Project: Banking & Investment Intelligence System (`BankMarketingPredictionSystem`)  
Scope: read-only review and safe local application tests. No app logic, data, models, metrics, security policy, or deployment configuration was changed.

## Decision

**Not ready for external/public deployment.** The application is available locally (HTTP 200) and 18/18 registered Streamlit pages rendered under AppTest. Recommend a controlled local academic demonstration only while addressing the runtime block and review items in the checklist. AppTest is not browser visual/responsive testing.

## Windows Application Control finding

Code Integrity Operational event 3077 at 2026-11-29 13:55:15 local time (record 345962) identifies the blocked file as `C:\\Users\\parth\\AppData\\Local\\Python\\pythoncore-3.15-64\\Lib\\site-packages\\scipy\\special\\_special_ufuncs.cp315-win_amd64.pyd`, loaded by `...\\Python\\bin\\streamlit.exe`. It reports requested signing level 2, validated level 1, status `0xc0e90002`, and policy name `VerifiedAndReputableDesktop`, GUID `{0283ac0f-fff1-49ae-ada1-8a933130cad6}`. Event 3033 for the same path corroborates the signing-level failure. Microsoft documents this inbox policy as Smart App Control enforcement. AppLocker EXE/DLL log had policy-applied information events (8001), not this block. This is not evidence of Defender antivirus quarantine. `CiTool -lp` was attempted read-only but access was denied, so broader policy enumeration was unavailable; the event itself is decisive for SAC on this block. A virtual environment isolates packages but does not exempt native extensions from host Code Integrity policy; another venv on the same machine can be blocked too.

## Runtime and dependencies

The failing user runtime is Python 3.15.0 with SciPy 1.18.1 and a CPython 3.15 extension (`cp315`). The extension was blocked by Windows policy; the event does not show a Python/SciPy ABI incompatibility. SciPy 1.18.1 and scikit-learn 1.9.1 publish Python 3.15 wheel artifacts, so Python 3.15 can be viable when the exact interpreter/build, wheels and host policy are compatible. The project’s own existing `.venv` is Python 3.13.17 with NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, pandas 3.1.1, Streamlit 1.67.0, Altair 6.3.0, joblib 1.6.0 and matplotlib 3.11.2; it is the tested project runtime. Its saved Model 1 pipeline metadata requires scikit-learn 1.9.1. Recommend Python 3.13.17 with the repository’s pinned versions as the stable deployment baseline for this project because that exact environment has been exercised. A venv alone is not a policy workaround. Keep the project’s pinned versions together; use an approved runtime and package provenance accepted by the device’s Code Integrity policy. If Python 3.13 native modules are blocked too, ask the administrator/security owner for an approved build/runtime rather than changing policy.

## Test and model results

41 tests/checks passed (23 project unittest tests, 11 Model 2 tests, 7 pytest-style checks run directly without pytest); 18 pages rendered. `pytest` CLI itself was unavailable. Interactive safe form and synthetic bulk upload checks passed. Artifact/data inspection validated 106 manifest files with zero mismatches and 33 saved chart files (28 PNGs and 5 SVGs); inventory also lists 8 dynamic UI chart types. The manifest is a pre-existing baseline and does not cover all ignored temporary/cache outputs.

Model 1 (41,188 rows; 11.27% positive): selected Random Forest; 5-fold group-aware CV F1 0.4941 (SD 0.0112); held-out accuracy 0.8589, precision 0.4143, recall 0.6113, F1 0.4939, ROC AUC 0.8047, average precision 0.4725. Confusion matrix TN 10,847; FP 1,336; FN 601; TP 945. Review operating threshold, costs, calibration and fairness before operational decisions. The model score was not validated as calibrated probability. Six candidate models include an MLP with 16 convergence warnings at iteration limit.

Model 2: Lasso on 11 questionnaire features, train 338/test 85; RMSE 1.0579 and R² 0.4807; CV RMSE 1.0498 (SD 0.0721). Target is stated investment intention on a 1–7 response scale, not actual investment behavior or probability. Source documentation discrepancy: supplied data has 423 records while linked article reports 321, and BEH duplicates MUTUAL_FUNDS across every row despite the dataset description calling BEH reverse coded. Exact RP/RA item wording and response anchors were not verified; do not invent these in a user-facing interpretation.

Layer 3 is a rule-based combination of two separate models/populations, not a third trained model and not linked-person evidence. Tested thresholds: `<3` lower, `3–<5` middle, `>=5` higher. Treat output as illustrative, not a validated combined outcome.

## Recommendation

1. Keep Windows protection enabled. Ask the device administrator/security owner to review the event 3077 and approved Python/SciPy package provenance. Do not disable or modify policy.
2. Use Python 3.13.17 and the repository’s pinned dependencies as the deployment baseline after confirming the target machine accepts the native modules. Python 3.15 package compatibility is not the cause shown in this event; policy acceptance is. If blocked, use an administrator-approved, signed/recognized deployment build/runtime. A new venv by itself will not resolve host policy enforcement.
3. Before release, complete browser layout/responsiveness, clean deployment, fairness/calibration/external validity, model threshold, MLP convergence, source-data discrepancy, and user-visible encoding review.

## Evidence and citations

Detailed inventories and captured test logs are adjacent to this file. Microsoft references: [Inbox App Control policies](https://learn.microsoft.com/en-us/windows/security/application-security/application-control/app-control-for-business/operations/inbox-appcontrol-policies), [event ID explanations](https://learn.microsoft.com/en-us/windows/security/application-security/application-control/app-control-for-business/operations/event-id-explanations), [Smart App Control overview](https://learn.microsoft.com/en-us/windows/apps/develop/smart-app-control/overview). Package release evidence: [SciPy 1.18.1](https://pypi.org/project/scipy/1.18.1/), [scikit-learn 1.9.1](https://pypi.org/project/scikit-learn/1.9.1/). Research context: [Mendeley dataset](https://data.mendeley.com/datasets/5mwtm4d25g/1), [linked article](https://www.researchgate.net/publication/361556703_Do_Emotions_Desires_and_Habits_influence_mutual_fund_investing_A_study_using_the_Model_of_Goal-Directed_Behavior).
'''
(OUT/'pre_deployment_audit_summary.md').write_text(summary,encoding='utf-8')

# Build a minimal, standards-compliant DOCX using only Python's standard library.
def para(text, style=None):
    sty=f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ''
    return f'<w:p>{sty}<w:r><w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'
body=[]
for line in summary.splitlines():
    if line.startswith('# '): body.append(para(line[2:],'Title'))
    elif line.startswith('## '): body.append(para(line[3:],'Heading1'))
    elif line.startswith('**') and line.endswith('**'): body.append(para(line.strip('*')))
    elif line.startswith('- '): body.append(para('• '+line[2:]))
    elif line[:1].isdigit() and line[1:3]=='. ': body.append(para(line))
    elif line.strip(): body.append(para(line.replace('**','').replace('`','')))
xml=f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>{''.join(body)}<w:sectPr><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="900" w:right="900" w:bottom="900" w:left="900"/></w:sectPr></w:body></w:document>'''
styles='''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial"/><w:sz w:val="20"/></w:rPr></w:style><w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:rPr><w:b/><w:sz w:val="32"/></w:rPr></w:style><w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:rPr><w:b/><w:sz w:val="26"/></w:rPr></w:style></w:styles>'''
docx=OUT/'Banking_Investment_Intelligence_System_Testing_Report.docx'
with zipfile.ZipFile(docx,'w',zipfile.ZIP_DEFLATED) as z:
    z.writestr('[Content_Types].xml','''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/></Types>''')
    z.writestr('_rels/.rels','''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>''')
    z.writestr('word/document.xml',xml)
    z.writestr('word/styles.xml',styles)
    z.writestr('word/_rels/document.xml.rels','''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>''')

# Edge headless prints a local HTML copy to PDF. No network, app code, or policy changes.
pdf=OUT/'Banking_Investment_Intelligence_System_Testing_Report.pdf'
html_doc='<!doctype html><meta charset="utf-8"><style>body{font-family:Arial,sans-serif;margin:2cm;font-size:10pt;line-height:1.45}h1{font-size:22pt}h2{font-size:15pt;margin-top:22pt}p{margin:0 0 8pt;white-space:normal}a{color:#164c78}</style><h1>Banking &amp; Investment Intelligence System Testing Report</h1>'+''.join('<h2>'+html.escape(line[3:])+'</h2>' if line.startswith('## ') else '<p>'+html.escape(line.replace('**','').replace('`',''))+'</p>' for line in summary.splitlines() if line.strip() and not line.startswith('# '))
html_path=OUT/'report_render_source.html'; html_path.write_text(html_doc,encoding='utf-8')
edge=Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
try:
    if not edge.exists(): raise RuntimeError('Edge executable not found')
    subprocess.run([str(edge),'--headless','--disable-gpu','--no-pdf-header-footer',f'--print-to-pdf={pdf}',html_path.as_uri()],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=45)
except Exception as ex:
        # Fallback: create a readable paginated PDF using built-in Helvetica.
        import re
        lines=[]
        for raw in summary.splitlines():
            s=raw.replace('**','').replace('`','').replace('#','').strip()
            if not s: lines.append(''); continue
            width=94 if raw.startswith('#') else 100
            words=s.split(); row=''
            for word in words:
                if row and len(row)+len(word)+1>width: lines.append(row); row=word
                else: row=(row+' '+word).strip()
            if row: lines.append(row)
        pages_text=[lines[i:i+52] for i in range(0,len(lines),52)]
        objects=[]
        def obj(data): objects.append(data if isinstance(data,bytes) else data.encode('latin-1','replace')); return len(objects)
        catalog=obj(b''); pages_obj=obj(b''); font=obj(b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>')
        kids=[]
        for page_lines in pages_text:
            commands=['BT','/F1 9 Tf','48 790 Td','12 TL']
            for line in page_lines:
                safe=line.encode('cp1252','replace').decode('cp1252')
                safe=safe.replace('\\','\\\\').replace('(','\\(').replace(')','\\)')
                commands.append(f'({safe}) Tj'); commands.append('T*')
            commands.append('ET'); stream='\n'.join(commands).encode('latin-1','replace')
            content=obj(b'<< /Length '+str(len(stream)).encode()+b' >>\nstream\n'+stream+b'\nendstream')
            page=obj(f'<< /Type /Page /Parent {pages_obj} 0 R /MediaBox [0 0 612 842] /Resources << /Font << /F1 {font} 0 R >> >> /Contents {content} 0 R >>'.encode())
            kids.append(f'{page} 0 R')
        objects[catalog-1]=f'<< /Type /Catalog /Pages {pages_obj} 0 R >>'.encode()
        objects[pages_obj-1]=f'<< /Type /Pages /Kids [{" ".join(kids)}] /Count {len(kids)} >>'.encode()
        data=bytearray(b'%PDF-1.4\n%\xe2\xe3\xcf\xd3\n'); offsets=[0]
        for i,o in enumerate(objects,1): offsets.append(len(data)); data.extend(f'{i} 0 obj\n'.encode()+o+b'\nendobj\n')
        xref=len(data); data.extend(f'xref\n0 {len(objects)+1}\n0000000000 65535 f \n'.encode())
        for off in offsets[1:]: data.extend(f'{off:010d} 00000 n \n'.encode())
        data.extend(f'trailer\n<< /Size {len(objects)+1} /Root {catalog} 0 R >>\nstartxref\n{xref}\n%%EOF'.encode())
        pdf.write_bytes(data)
        (OUT/'pdf_generation_status.txt').write_text(f'Edge PDF rendering failed ({type(ex).__name__}); a {len(pages_text)}-page text PDF was generated with the Python standard library fallback.\n',encoding='utf-8')
print(json.dumps({'pages':len(pages),'chart_files':len(chart_files),'chart_inventory_rows':len(chart_rows),'docx_exists':docx.exists(),'pdf_exists':pdf.exists(),'summary_bytes':len(summary.encode('utf-8'))},indent=2))

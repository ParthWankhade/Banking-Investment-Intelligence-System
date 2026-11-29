# Duplicate-Safe Split and Cross-Validation

- Experiment version: **v1**
- Source: `data/raw/01_original_dataset.csv` (41,188 rows)
- Source SHA-256: `5797716d254c8259177486baf6b0695df48c2fa8e33bda4c40c2fbf5cf34e475`
- Train/test method: `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)`
- Training rows: **27,458**
- Testing rows: **13,730**
- Training distribution: no=24,365 (88.74%), yes=3,093 (11.26%)
- Testing distribution: no=12,183 (88.73%), yes=1,547 (11.27%)
- CV method: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`
- Duplicate-feature groups: **12**
- Conflicting identical-feature/target groups: **0**
- Train/test duplicate-group crossings: **0**
- CV duplicate-group crossings: **0**
- Verification status: **PASSED**

## Scope
These artifacts prepare a duplicate-safe split and CV plan. No model was trained or tuned and the test partition was not evaluated.
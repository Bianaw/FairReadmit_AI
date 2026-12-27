# הרחבת שלב ד' ("Stage E") – FairReadmit AI: עיצוב מחדש של הממשק

> **מעמד המסמך:** בפרויקט השדרוג נקרא "Stage E" (שלב ה'), אבל **זה לא שלב חמישי שנדרש בקורס**. זו הרחבה של שלב ד' (אפליקציית ה-Web) לפי דרישות המרצה: אותו מודל, אותו שירות חיזוי, אותו כלל החלטה ואותו API, עם ממשק משתמש חדש. ראו גם `docs/stage_D_app.md`.

> שדרוג UI/UX בלבד. **לא** אומן מודל, לא שונו המאגר, שיטות האיזון, הספים, כללי הבחירה או תוצאות המחקר.
> **אב-טיפוס לימודי.** המערכת לא אומתה קלינית ואין להשתמש בה להחלטות רפואיות.

## 1. מה השתנה
| לפני (שלב ד') | אחרי (שלב ה') |
|---|---|
| עמוד אחד בעברית: טופס ארוך + תוצאה + כרטיס מודל | 6 מסכים באנגלית עם Layout משותף (Sidebar, Header, Breadcrumbs, חיווי מצב המודל) |
| טופס של 41 שדות בגלילה אחת, עם ערכי ברירת מחדל (ממוצעי Train) | טופס רב-שלבי (4 שלבים + Review), מתחיל ריק, ולידציה ליד כל שדה |
| טבלאות פשוטות | KPI, גרפי Chart.js, טבלאות, תובנות אתיות |
| מספרים מתוך `selected_final_model.json` בלבד | כל קובצי התוצאות הרלוונטיים ב-`outputs/tables` |

## 2. ארכיטקטורה
```
Browser ── HTTP ──► webapp.py (Flask routes, display labels)
                       │                     │
                       ▼                     ▼
              service.py (Predictor)    results.py (ResearchResults)
              validation, score,         reads outputs/tables/*.csv|json,
              age-group threshold,       reloads a file when it changes,
              TreeSHAP                   None -> "Not available"
                       │
                       ▼
        outputs/models/final_model.joblib  +  selected_final_model.json
```
* `service.py`: הכלל `score ≥ threshold[age_group]` (או סף גלובלי אחד, אם זה מה שנשמר במודל הסופי), וההסבר הוא TreeSHAP של מודל ה-LightGBM ביחידות log-odds.
* `results.py` (חדש) קורא את הקבצים ולא מחשב מחדש. התובנות האתיות מנוסחות מתוך המספרים, ולכן מציגות גם הרעה (כרגע: עליית פער ה-EO במגדר, ב-Validation וב-Test).
* `samples.py` (חדש): שלושה מטופלים **סינתטיים** (A, B, C). הם קלט בלבד; הציון וההחלטה מחושבים על ידי המודל בכל הרצה.
* `config.py`: נוספו רק מטא-נתונים של המאגר (שם, ציטוט, 130 בתי חולים לפי כותרת המאגר, כי אין בקובץ מזהה בית חולים).

## 3. נתיבים
| נתיב | תיאור |
|---|---|
| `GET /` | Dashboard |
| `GET /predict`, `?sample=A\|B\|C` | הטופס, ריק או עם מטופל לדוגמה (מסומן כסינתטי) |
| `POST /predict` (וגם `POST /` מהשלב הקודם) | תוצאה, או 400 + הטופס עם השגיאות |
| `POST /predict/edit` | חזרה לטופס עם הערכים שנשלחו |
| `GET /fairness`, `/models`, `/dataset`, `/about` | מסכי המחקר |
| `POST /api/predict`, `GET /api/model-info`, `GET /health` | ללא שינוי |

אם המודל לא נטען, מסכי המחקר ממשיכים לעבוד, ה-Header מציג "Model not loaded" והחיזוי מחזיר 503.

## 3א. המסכים והגרפים
כל הגרפים נבנים ב-Chart.js מתוך נתונים שהשרת קורא מ-`outputs/tables` (בלי מספרים קבועים בקוד).
| מסך | תוכן עיקרי |
|---|---|
| **Dashboard** | KPI (רשומות, מאפיינים רגישים, שיטות איזון, המודל שנבחר, **Model Accuracy** על Test עם ציון אם יעד ה-90% הושג, שינוי פער ה-EO); עוגת התפלגות המחלקות; עמודות פער EO לפי גיל/גזע/מגדר (בסיס מול סופי); מדדי ביצוע (Accuracy, Balanced Accuracy, Recall, Precision, F1); תהליך המחקר |
| **Patient Prediction** | טופס רב-שלבי (סעיף 4), שלושה מטופלים סינתטיים A/B/C |
| **Prediction Results** | Gauge עם הציון וסימון הסף; סיווג Flagged / Not Flagged; כרטיס ספי הגיל (או הסף הגלובלי); גרף TreeSHAP אופקי וטבלה ל-10 השדות המשפיעים ביותר (log-odds); הסבר כלל ההחלטה ו-Accuracy Priority; הערה שהציון אינו הסתברות מכוילת |
| **Fairness Analysis** | KPI של פער בסיס/סופי; בורר מדד (EO, Equal Opportunity, DP, DI, פערי TPR/FPR/FNR) עם עמודות בסיס מול סופי; שיעורי Recall/FPR לכל קבוצה; טבלת קבוצות (Recall, FPR, גודל, מקרים חיוביים); **Majority vs. Minority Group Comparison** (סעיף 3ב); תובנות אתיות שנגזרות מהמספרים, **כולל הרעות** (כרגע: עליית פער המגדר) |
| **Model Comparison** | עמוד אחד עם ארבעה חלקים (סעיף 3ג): Selected Final Model, Base Model Comparison, Bias Mitigation Comparison, Final Model Results |
| **Dataset Analysis** | KPI של המאגר; התפלגויות מטרה/גיל/מגדר/גזע; שיעור חוזרים לפי קבוצה; ערכים חסרים; חלוקת Train/Val/Test; התפלגות לפני/אחרי resampling |
| **About the Project** | רקע, בעיה, מטרות, מאגר, מודלים, מדדים, שיטות, דיאגרמת ארכיטקטורה, שיקולים אתיים ומגבלות |

**מטופלים סינתטיים (נבדק מול המודל הנוכחי):** A – ציון 68.9%, סף 59.0% (60+), Flagged; B – ציון 20.7%, סף 60.0% (30-60), Not Flagged; C – ציון 43.1%, סף 60.0% (‎<30), Not Flagged. הציונים גבוהים כי המודל אומן עם משקל מחלקה; הם משמשים לדירוג ולא כהסתברות.

## 3ב. Majority vs. Minority Group Comparison (במסך Fairness Analysis)
נוסף בעקבות משוב המרצה. הנתונים נקראים ב-`results.group_comparison()` מ-`mitigation_<split>_by_group.csv` ומ-`eda_representation_<attribute>.csv`, ללא חיזוי מחדש.
* **סימון רוב ומיעוט לפי מספר הרשומות בפועל במאגר הנקי**, לא לפי הנחות על האוכלוסייה:
  * **גיל:** 60+ (66.9%) הוא הרוב, ‎<30 (2.5%) המיעוט, 30-60 קבוצת ביניים.
  * **גזע:** Caucasian (74.7%) הוא הרוב. AfricanAmerican, Hispanic, Other ו-Asian הן קבוצות בייצוג נמוך, ומוצגות בנפרד וגם בשורה מאוחדת שמחושבת מסכום ה-TP/FP/FN/TN שלהן.
  * **מגדר:** Female (53.8%) מול Male (46.2%), עם הערה שההתפלגות מאוזנת יחסית (הפרש קטן מ-10 נקודות אחוז).
  * **Unknown race** מוצג כ"Missing data / Not a group" ולא נכלל בהשוואות.
* **בקרות:** מאפיין רגיש, מדד (Accuracy – ברירת המחדל, Balanced Accuracy, Recall, Precision, FPR, FNR, F1), מודל ה"לפני" (ברירת מחדל: Baseline), מודל ה"אחרי" (כל אחת משש השיטות; המודל הסופי נבחר כברירת מחדל) ו-Validation/Test. השוואה לגרסאות קודמות הוסרה מהממשק; הן נשמרו בארכיון בלבד.
* **תצוגה:**
  * Grouped Bar Chart לפני (Baseline) ואחרי.
  * פער מיעוט–רוב לפני ואחרי (Gap narrowed / widened).
  * שינוי לכל קבוצה (Improved / Worsened, בנקודות אחוז, לפי כיוון המדד).
  * טבלה עם שורות Before/After לכל קבוצה: רשומות, אחוז ייצוג במאגר, חיוביים/שליליים וכל שבעת המדדים. ערכי "אחרי" צבועים בירוק אם השתפרו ובאדום אם נפגעו.
* **יציבות:** קבוצות עם פחות מ-30 חיוביים או שליליים בסט שנבחר מסומנות `*` ו-Unstable.
* **בדיקות:** `tests/test_group_comparison.py`. נבדקים הסימון לפי ספירה, אי-הכללת Unknown, זהות לקובצי שלב ג', סכימת השורה המאוחדת, סימון היציבות והופעת הבקרות בעמוד.

## 3ג. Model Comparison – ארבעה חלקים (Accuracy Priority)
העמוד עונה בקצרה על ארבע שאלות: מה בדקנו, מה בחרנו, למה בחרנו ומה השגנו. אין בו לשוניות ואין אזור Advanced Details.
הנתונים נקראים ב-`results.models_page()` (כולל `models_overview()`) מקובצי שלבים ב' ו-ג', בלי אימון ובלי בחירה מחדש.
1. **Selected Final Model:** ‏LightGBM + Group Threshold Adjustment (Age). ארבעה כרטיסים: Accuracy, ‏Recall, ‏Balanced Accuracy ו-Fairness Gap Reduction (ערך חיובי עם המילה reduction), כל אחד עם Validation ועם Test. משפט אחד שמסביר למה המודל נבחר: Accuracy תחרותי ופער ההוגנות הקטן ביותר מבין המועמדים הזכאים בעלי Accuracy דומה. **המודל אינו בעל ה-Accuracy הגבוה ביותר**. שורה קצרה מסבירה מה Validation ומה Test, ומציינת שתוצאות Test של גרסאות קודמות כבר נצפו.
2. **Base Model Comparison (שלב ב', Validation):** טבלה של 8 שורות, אחת לכל אלגוריתם (Logistic Regression, ‏Random Forest, ‏Extra Trees, ‏XGBoost, ‏LightGBM, ‏CatBoost, ‏Soft-voting, ‏Stacking): הגרסה הזכאית המדויקת ביותר (ב-LightGBM: הגרסה שנבחרה), מספר הגרסאות, Accuracy, ‏Recall, ‏Balanced Accuracy, ‏Precision, ‏F1 ופער EO. LightGBM מודגש, ומתחת לטבלה יש הסבר קצר: 15 מועמדים בטווח 0.5 נקודת אחוז מה-Accuracy הטוב ביותר, ומביניהם ל-LightGBM פער ה-EO הנמוך ביותר.
3. **Bias Mitigation Comparison (שלב ג', Validation):** טבלה של הבסיס ושש השיטות, עם סוג השיטה (Pre / In / Post) ותוצאה לכל שורה (Selected, ‏Similar accuracy, או כמה נקודות Accuracy פחות). Group Threshold Adjustment מודגש, עם הסבר קצר וגרף אחד (Scatter של Accuracy מול פער EO, עם קו שמסמן את טווח ה-Accuracy הדומה).
4. **Final Model Results:** מתג Validation / Test. טבלת ביצועים (המודל הסופי, מודל הבסיס, Dummy) עם הערה קצרה למה Accuracy לבדו לא מספיק במאגר לא מאוזן; טבלת הוגנות לפי גיל, גזע ומגדר (EO, ‏Equal Opportunity, ‏Demographic Parity, ‏Disparate Impact ופער הבסיס); ספי ההחלטה לפי גיל (מתחת ל-30, ‏30–59, ‏60 ומעלה); וארבע מסקנות: תוצאות, שיפור ההוגנות, Recall נמוך ופער הגיל על Test.

**לא מוצגים במסך** (נשמרו בקובצי התוצאות ובתיעוד): כל 41 התצורות של שלב ב', תרחישי הסף, ה-Cross-validation, שלב ג' על Test, יעד ה-90% וכל השוואה לגרסאות קודמות. הם נמצאים ב-`outputs/tables` (`baseline_selection_validation.csv`, `selected_base_scenarios.csv`, `accuracy_goals_validation.csv`, `mitigation_cv_summary.csv`, `mitigation_comparison_test.csv`), ב-`docs/stage_AB_findings.md`, ב-`docs/stage_C_findings.md` וב-`docs/accuracy_priority_update.md`.
הסף מתואר כ-**Model Score** ולא כ-Predicted Risk, כי הציון אינו הסתברות מכוילת.

## 4. הטופס הרב-שלבי
1. Patient & Admission · 2. Medical History · 3. Diagnoses & Lab Results · 4. Diabetes Medication · Review & Predict.
* כל השלבים נמצאים ב-`<form>` אחד, ולכן הערכים נשמרים במעבר בין שלבים. אפשר לקפוץ לשלב דרך ה-Stepper או דרך `#step-1`…`#step-4` / `#review`.
* הוולידציה בדפדפן משתמשת באותם טווחים וערכים מותרים כמו השרת (`schema` שנוצר מה-encoder של המודל), והשרת בודק שוב בכל מקרה.
* 21 התרופות מקובצות לפי משפחה תרופתית (Accordion), עם חיפוש ומונה "in use / unanswered". אין בחירה מראש: הכפתור "Mark unanswered as Not prescribed" הוא פעולה מפורשת של המשתמש.
* שמות השדות, הטיפוסים והערכים הפנימיים לא שונו. בדיקה מוודאת שהטופס מבקש בדיוק את שדות הקלט של המודל השמור (כרגע 40), ואת הגיל רק כשהמודל משתמש בספים לפי גיל. מאפיינים מחושבים לא נשאלים.

## 5. עיצוב
* צבעים: Primary `#153D4A`, Secondary `#237F83`, Accent `#E5F2F1`, רקע `#F1F6F8`; צבעי סטטוס שמורים לסטטוס בלבד ותמיד עם אייקון ותווית.
* צבעי הגרפים (Baseline `#8E8BD8`, Final `#00949A`, וסדרה קטגורית של 6 צבעים) נבדקו בכלי בדיקת פלטה: בהירות, רוויה, הפרדה לעיוורון צבעים וניגודיות.
* Inter, Lucide ו-Chart.js נשמרים מקומית ב-`static/`, כך שהמערכת עובדת גם בלי אינטרנט.
* רספונסיבי: Sidebar נפתח מכפתור בטאבלט ובמובייל. יש תמיכה ב-`prefers-reduced-motion`.

## 6. בדיקות
`tests/test_webui.py` (21 פונקציות בדיקה): כל המסכים, הטופס (שדות, שלבים, היעדר ערכי ברירת מחדל נסתרים, שגיאות, עריכה), חישוב חי של מטופלים לדוגמה, התאמת המספרים לקבצים, הצגת הרעות, "Not available" לקבצים חסרים, עבודה בלי מודל, והיעדר מספרי מחקר בתוך ה-HTML/JS.
`tests/test_model_search.py` בודק גם את מסך Model Comparison: ארבעת החלקים בסדר הנכון, שאין Advanced Details, תרחישי סף או יעד 90%, שהמודל לא מתואר כמדויק ביותר, תוויות הגיל וה-Model Score, והגילוי על חשיפת ה-Test.
ב-`tests/test_app.py` עודכנו רק שתי בדיקות שבדקו טקסט בעברית (הממשק עבר לאנגלית); מטרתן נשמרה.
דו"ח ההרצה העדכני של כל הבדיקות: `outputs/logs/pytest_report.txt`.

## 7. צילומי מסך
| | |
|---|---|
| ![](screenshots/01_dashboard.png) | ![](screenshots/02_prediction_form.png) |
| ![](screenshots/03_prediction_result.png) | ![](screenshots/04_fairness.png) |
| ![](screenshots/05_model_comparison.png) | ![](screenshots/06_dataset.png) |
| ![](screenshots/07_about.png) | |

צילומי המסך עודכנו ב-14.12.2026 מהאפליקציה הנוכחית (Chrome, רוחב 1440 פיקסלים; בחיזוי: מטופל סינתטי A).

# רשימת הקבצים להגשה

## מה כלול
| נתיב | תוכן | נדרש ל- |
|---|---|---|
| `README.md` | תיאור הפרויקט, התוצאות והוראות ההרצה | קריאה |
| `requirements.txt`, `pytest.ini`, `.gitignore` | סביבת ההרצה והבדיקות | התקנה, בדיקות |
| `src/readmission_fairness/` | קוד המחקר והאפליקציה, כולל `templates/` ו-`static/` | אפליקציה, מחקר |
| `scripts/` | סקריפטי ההרצה של כל שלב והאפליקציה (`04_app.py`) | אפליקציה, מחקר |
| `tests/` | הבדיקות האוטומטיות | בדיקות |
| `docs/` | מסמכי המחקר, צילומי המסך וארכיון המסמכים | קריאה |
| `data/raw/` | מאגר הנתונים המקורי (UCI #296) | שחזור המחקר, בדיקות על הנתונים |
| `outputs/models/` | המודלים השמורים. `final_model.joblib` הוא המודל הפעיל | אפליקציה |
| `outputs/tables/` | תוצאות המחקר והבחירה הנעולה (`locked_selection.json`) | אפליקציה, מחקר |
| `outputs/figures/`, `outputs/logs/` | גרפים, פלטי ההרצה ודו"ח הבדיקות (`pytest_report.txt`) | תיעוד |
| `outputs/stage_F/tables/`, `outputs/stage_F/figures/` | חיפוש המודלים וקצבי הלמידה | אפליקציה (Learning Rate Experiments), מחקר |
| `outputs/stage_C/cache/` | המודלים שאומנו בשלב ג' | הרצה חוזרת של שלב ג' בלי אימון |
| `outputs/max_accuracy/`, `outputs/acc_sweep/` | חיפושי הספים | אפליקציה (Parameter Experiments), תיעוד |
| `outputs/archive/` | תוצאות הגרסאות הקודמות | מחקר (סקריפטים 05 ו-14 קוראים ממנה), תיעוד |
| `outputs/acc85_review/` | ניתוח קודם של דרישת ה-Accuracy | תיעוד |

## מה לא כלול
| נתיב | סיבה |
|---|---|
| `backup/` | גיבויים מקומיים. נתיבי `backup/` שמוזכרים במסמכי ההיסטוריה מתייחסים אליהם |
| `.venv/` | נוצר מחדש לפי `requirements.txt` |
| `outputs/stage_F/cache/` | מודלי הביניים של שלב ב', כ-650MB |
| `__pycache__/`, `.pytest_cache/` | קבצים זמניים של Python |

כל אלה נשארו בפרויקט המקורי ולא נמחקו.

## שחזור בלי ה-cache של שלב ב'
* **האפליקציה, הבדיקות ושלב ג'** לא צריכים אותו.
* **הרצה מחדש של שלב ב'** (`05_model_improvement.py`, `07_ensembles.py`, ואחריהם `02_baseline.py`) מאמנת את המודלים האלה מחדש ויוצרת את ה-cache. תוצאות הכוונון ב-`tuning_cv_train.csv` נקראות מהקובץ ולא מחושבות שוב.

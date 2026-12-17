# AI-Powered Smart Assessment and Student Performance Analyzer

## Requirements
- Windows 10/11
- Python 3.10 or 3.11 recommended
- Internet connection for the first package installation

## 1. Install Python
Install Python 3.11 from https://www.python.org/downloads/.
During installation, select **Add Python to PATH**.

Open Command Prompt and verify:
```bat
py --version
```

## 2. Open the project folder
Extract this ZIP file. Open Command Prompt in the extracted folder:
```bat
cd path\to\AI_Powered_Smart_Assessment_Project
```

## 3. Create and activate a virtual environment
```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
```

If `py -3.11` is unavailable but `py --version` works, use:
```bat
py -m venv .venv
.venv\Scripts\activate
```

## 4. Install packages
```bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Run the project
```bat
python -m streamlit run app.py
```
Streamlit will open the application in your browser. If it does not, open:
http://localhost:8501

## CSV dataset format
The CSV must contain these exact column names:
```csv
student_id,name,attendance,assignments,internal,midterm,final
```
All numeric values must be between 0 and 100. Example:
```csv
101,Aarav,92,85,80,78,88
102,Diya,76,70,68,72,74
```

## Database
Student records are stored in `database/students.db`. The database is created automatically the first time the app runs.

## Important project notes
- The weighted academic score uses: assignments 15%, internal 25%, midterm 25%, and final examination 35%. Attendance is tracked separately and contributes to risk detection.
- Grades and risk categories are rule-based.
- Random Forest predicts final marks from attendance, assignments, internal marks, and midterm marks.
- The prediction model needs at least 10 records to train. A larger, representative real dataset is strongly recommended. Predictions from a small or synthetic dataset must not be used for actual academic decisions.
- Back up `database/students.db` before moving the project to another computer.

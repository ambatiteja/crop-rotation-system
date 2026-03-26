
SUSTAINABLE CROP ROTATION ADVISOR - Single-file web app
Files in this zip:
- app.py : single-file Flask application (run with python app.py)

Quick start (recommended):
1. Create and activate a virtual environment (optional but recommended):
   python -m venv venv
   # Windows: venv\Scripts\activate
   # mac/linux: source venv/bin/activate
2. Install dependencies:
   pip install flask scikit-learn pandas
3. Run:
   python app.py
4. Open your browser at http://127.0.0.1:5000

Notes:
- This app trains a tiny synthetic model at startup (fast). It's a demo/friend's project starting point.
- Expand the dataset, integrate real climate and soil data, and add persistent storage for production use.

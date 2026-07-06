# AI-Based Attendance Management System

This is a Streamlit-ready AI attendance management app using:

- Streamlit frontend
- SQLite database
- Secure password hashing
- Student registration
- Browser-camera face capture
- OpenCV Haar Cascade face detection
- LBPH face recognition
- Attendance reports with CSV download

## Default login

```text
admin / admin123
faculty / faculty123
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Upload to GitHub

Upload the full folder contents to your GitHub repository. Make sure these files are in the repository root:

```text
app.py
requirements.txt
runtime.txt
.streamlit/config.toml
```

## Deploy on Streamlit Cloud

1. Go to Streamlit Community Cloud.
2. Create a new app.
3. Select your GitHub repository.
4. Set the main file path as:

```text
app.py
```

## Important note

This fixed version is intentionally single-file, so it does not depend on `from modules import ...`. This avoids the common `ModuleNotFoundError` that happens when the `modules/` folder is not committed or is not placed at the repository root.

Face recognition uses `opencv-contrib-python-headless`, because LBPH is available only in the contrib OpenCV package.

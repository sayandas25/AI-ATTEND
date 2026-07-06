# AI-Based Attendance Management System

This is a complete Streamlit starter package for an AI-based attendance management system using facial recognition.

## Features

- Streamlit homepage and sidebar navigation
- Secure login with bcrypt password hashing
- Role-based access for Admin and Faculty users
- Student registration
- Browser camera-based face sample capture
- OpenCV Haar Cascade face detection
- OpenCV LBPH face recognition model training
- Attendance marking with duplicate prevention for the same student on the same date
- Attendance reports with CSV download
- SQLite database backup
- Activity logs

## Default Demo Login

```text
Admin:
username: admin
password: admin123

Faculty:
username: faculty
password: faculty123
```

Change these passwords before real deployment.

## Folder Structure

```text
ai_attendance_streamlit_package/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── modules/
│   ├── __init__.py
│   ├── database.py
│   ├── face_engine.py
│   └── security.py
├── data/
│   └── .gitkeep
├── face_samples/
│   └── .gitkeep
├── models/
│   └── .gitkeep
└── exports/
    └── .gitkeep
```

## Run Locally

1. Create and activate a virtual environment.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. Run the app.

```bash
streamlit run app.py
```

## Upload to GitHub

1. Create a new GitHub repository.
2. Upload all files and folders from this package to the root of the repository.
3. Make sure `app.py` and `requirements.txt` are in the root folder.

## Deploy on Streamlit Community Cloud

1. Open Streamlit Community Cloud.
2. Choose **New app**.
3. Select your GitHub repository.
4. Set the main file path as:

```text
app.py
```

5. Deploy.

## Notes for Streamlit Cloud

- This version uses `st.camera_input`, which works through the browser camera.
- Streamlit Cloud storage is temporary. For production use, connect a persistent database and external storage.
- The app uses `opencv-contrib-python-headless` because LBPH is part of OpenCV contrib.

## Suggested Real-World Improvements

- Replace demo credentials after first login.
- Add institution-specific roles and permissions.
- Store face samples in cloud storage for permanent deployment.
- Add consent and privacy notices before face capture.
- Add admin-only student deletion and record editing tools.
- Use HTTPS deployment and secure secrets management.

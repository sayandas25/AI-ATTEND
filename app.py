from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import shutil
import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# ==================================================
# Streamlit page setup
# ==================================================
st.set_page_config(
    page_title="AI Attendance Management System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================================================
# Paths and constants
# ==================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SAMPLE_DIR = BASE_DIR / "face_samples"
MODEL_DIR = BASE_DIR / "models"
EXPORT_DIR = BASE_DIR / "exports"
DB_PATH = DATA_DIR / "attendance.db"
MODEL_PATH = MODEL_DIR / "trainer.yml"
LABEL_MAP_PATH = MODEL_DIR / "label_map.json"
FACE_SIZE = (200, 200)

for folder in [DATA_DIR, SAMPLE_DIR, MODEL_DIR, EXPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# ==================================================
# Optional OpenCV loader
# ==================================================
def load_cv2():
    """Load OpenCV only when face functions are used."""
    try:
        import cv2  # type: ignore
        return cv2, None
    except Exception as exc:
        return None, str(exc)


# ==================================================
# Password helpers
# ==================================================
def hash_password(password: str) -> str:
    """Hash password using bcrypt when available, otherwise PBKDF2."""
    if not password:
        raise ValueError("Password cannot be empty.")

    try:
        import bcrypt  # type: ignore
        salt = bcrypt.gensalt()
        hashed = bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")
        return "bcrypt$" + hashed
    except Exception:
        salt = secrets.token_hex(16)
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120000)
        return "pbkdf2$" + salt + "$" + base64.b64encode(digest).decode("utf-8")


def verify_password(password: str, stored_hash: str) -> bool:
    if not password or not stored_hash:
        return False

    try:
        if stored_hash.startswith("bcrypt$"):
            import bcrypt  # type: ignore
            real_hash = stored_hash.replace("bcrypt$", "", 1)
            return bcrypt.checkpw(password.encode("utf-8"), real_hash.encode("utf-8"))

        if stored_hash.startswith("pbkdf2$"):
            _, salt, digest_b64 = stored_hash.split("$", 2)
            expected = base64.b64decode(digest_b64.encode("utf-8"))
            actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120000)
            return hmac.compare_digest(expected, actual)
    except Exception:
        return False

    return False


# ==================================================
# Database layer
# ==================================================
def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('Admin', 'Faculty')),
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS students (
                student_id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_code TEXT UNIQUE NOT NULL,
                student_name TEXT NOT NULL,
                class_section TEXT NOT NULL,
                face_folder TEXT,
                created_by INTEGER,
                created_at TEXT NOT NULL,
                FOREIGN KEY(created_by) REFERENCES users(user_id)
            );

            CREATE TABLE IF NOT EXISTS face_samples (
                sample_id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                image_path TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(student_id) REFERENCES students(student_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS attendance (
                attendance_id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                attendance_date TEXT NOT NULL,
                attendance_time TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Present',
                confidence REAL,
                marked_by INTEGER,
                source TEXT DEFAULT 'Facial Recognition',
                created_at TEXT NOT NULL,
                UNIQUE(student_id, attendance_date),
                FOREIGN KEY(student_id) REFERENCES students(student_id) ON DELETE CASCADE,
                FOREIGN KEY(marked_by) REFERENCES users(user_id)
            );

            CREATE TABLE IF NOT EXISTS system_logs (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                action TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(user_id)
            );
            """
        )
        conn.commit()

    seed_default_users()


def seed_default_users() -> None:
    defaults = [
        ("admin", "admin123", "Admin"),
        ("faculty", "faculty123", "Faculty"),
    ]
    with get_connection() as conn:
        for username, password, role in defaults:
            exists = conn.execute("SELECT user_id FROM users WHERE username = ?", (username,)).fetchone()
            if exists:
                continue
            conn.execute(
                "INSERT INTO users(username, password_hash, role, is_active, created_at) VALUES (?, ?, ?, 1, ?)",
                (username, hash_password(password), role, datetime.now().isoformat(timespec="seconds")),
            )
        conn.commit()


def log_action(user_id: int | None, action: str) -> None:
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO system_logs(user_id, action, created_at) VALUES (?, ?, ?)",
            (user_id, action, datetime.now().isoformat(timespec="seconds")),
        )
        conn.commit()


def authenticate_user(username: str, password: str) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ? AND is_active = 1",
            (username.strip(),),
        ).fetchone()

    if row and verify_password(password, row["password_hash"]):
        user = {"user_id": row["user_id"], "username": row["username"], "role": row["role"]}
        log_action(user["user_id"], "Login")
        return user

    log_action(None, f"Failed login attempt for username: {username}")
    return None


def create_user(username: str, password: str, role: str) -> tuple[bool, str]:
    if role not in ["Admin", "Faculty"]:
        return False, "Role must be Admin or Faculty."
    try:
        with get_connection() as conn:
            conn.execute(
                "INSERT INTO users(username, password_hash, role, is_active, created_at) VALUES (?, ?, ?, 1, ?)",
                (username.strip(), hash_password(password), role, datetime.now().isoformat(timespec="seconds")),
            )
            conn.commit()
        return True, "User created successfully."
    except sqlite3.IntegrityError:
        return False, "Username already exists."
    except Exception as exc:
        return False, f"Could not create user: {exc}"


def list_users() -> pd.DataFrame:
    with get_connection() as conn:
        return pd.read_sql_query(
            "SELECT user_id, username, role, is_active, created_at FROM users ORDER BY created_at DESC",
            conn,
        )


def add_student(student_code: str, student_name: str, class_section: str, created_by: int | None) -> tuple[bool, str]:
    try:
        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO students(student_code, student_name, class_section, created_by, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    student_code.strip(),
                    student_name.strip(),
                    class_section.strip(),
                    created_by,
                    datetime.now().isoformat(timespec="seconds"),
                ),
            )
            conn.commit()
        return True, "Student registered successfully."
    except sqlite3.IntegrityError:
        return False, "Student ID already exists."
    except Exception as exc:
        return False, f"Could not register student: {exc}"


def list_students() -> pd.DataFrame:
    with get_connection() as conn:
        return pd.read_sql_query(
            """
            SELECT
                s.student_id,
                s.student_code,
                s.student_name,
                s.class_section,
                COUNT(fs.sample_id) AS face_samples,
                s.created_at
            FROM students s
            LEFT JOIN face_samples fs ON fs.student_id = s.student_id
            GROUP BY s.student_id, s.student_code, s.student_name, s.class_section, s.created_at
            ORDER BY s.student_name
            """,
            conn,
        )


def get_student(student_id: int) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM students WHERE student_id = ?", (student_id,)).fetchone()
    return dict(row) if row else None


def add_face_sample(student_id: int, image_path: str) -> None:
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO face_samples(student_id, image_path, created_at) VALUES (?, ?, ?)",
            (student_id, image_path, datetime.now().isoformat(timespec="seconds")),
        )
        conn.commit()


def get_face_samples() -> pd.DataFrame:
    with get_connection() as conn:
        return pd.read_sql_query(
            """
            SELECT fs.sample_id, fs.student_id, s.student_code, s.student_name, s.class_section, fs.image_path
            FROM face_samples fs
            JOIN students s ON s.student_id = fs.student_id
            ORDER BY fs.sample_id
            """,
            conn,
        )


def mark_attendance(student_id: int, confidence: float | None, marked_by: int | None, source: str = "Facial Recognition") -> tuple[bool, str]:
    now = datetime.now()
    try:
        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO attendance(student_id, attendance_date, attendance_time, status, confidence, marked_by, source, created_at)
                VALUES (?, ?, ?, 'Present', ?, ?, ?, ?)
                """,
                (
                    student_id,
                    now.date().isoformat(),
                    now.strftime("%H:%M:%S"),
                    confidence,
                    marked_by,
                    source,
                    now.isoformat(timespec="seconds"),
                ),
            )
            conn.commit()
        return True, "Attendance marked successfully."
    except sqlite3.IntegrityError:
        return False, "Attendance already marked for this student today."
    except Exception as exc:
        return False, f"Could not mark attendance: {exc}"


def attendance_report(start_date: date | None = None, end_date: date | None = None, class_section: str | None = None) -> pd.DataFrame:
    query = """
        SELECT
            a.attendance_id,
            s.student_code AS student_id,
            s.student_name,
            s.class_section,
            a.attendance_date,
            a.attendance_time,
            a.status,
            ROUND(a.confidence, 2) AS confidence,
            a.source
        FROM attendance a
        JOIN students s ON s.student_id = a.student_id
        WHERE 1 = 1
    """
    params: list[Any] = []

    if start_date:
        query += " AND a.attendance_date >= ?"
        params.append(start_date.isoformat())
    if end_date:
        query += " AND a.attendance_date <= ?"
        params.append(end_date.isoformat())
    if class_section and class_section != "All":
        query += " AND s.class_section = ?"
        params.append(class_section)

    query += " ORDER BY a.attendance_date DESC, a.attendance_time DESC"

    with get_connection() as conn:
        return pd.read_sql_query(query, conn, params=params)


def class_sections() -> list[str]:
    with get_connection() as conn:
        rows = conn.execute("SELECT DISTINCT class_section FROM students ORDER BY class_section").fetchall()
    return [row[0] for row in rows]


def dashboard_counts() -> dict[str, int]:
    today = date.today().isoformat()
    with get_connection() as conn:
        students = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        samples = conn.execute("SELECT COUNT(*) FROM face_samples").fetchone()[0]
        today_present = conn.execute("SELECT COUNT(*) FROM attendance WHERE attendance_date = ?", (today,)).fetchone()[0]
        users = conn.execute("SELECT COUNT(*) FROM users WHERE is_active = 1").fetchone()[0]
    return {"students": students, "samples": samples, "today_present": today_present, "users": users}


def backup_database() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = EXPORT_DIR / f"attendance_backup_{timestamp}.db"
    shutil.copy2(DB_PATH, out_path)
    return out_path


# ==================================================
# Face engine
# ==================================================
def ensure_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.array(image.convert("RGB"))
    if image.ndim == 2:
        cv2, _ = load_cv2()
        if cv2 is None:
            return np.stack([image, image, image], axis=-1)
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        cv2, _ = load_cv2()
        if cv2 is None:
            return image[:, :, :3]
        return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    return image


def get_detector():
    cv2, err = load_cv2()
    if cv2 is None:
        raise RuntimeError("OpenCV is not installed. Check requirements.txt and Streamlit Cloud logs. Error: " + str(err))
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError("Could not load Haar Cascade face detector.")
    return cv2, detector


def detect_largest_face(image: Image.Image | np.ndarray) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None, np.ndarray]:
    cv2, detector = get_detector()
    rgb = ensure_rgb_array(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None, None, rgb
    x, y, w, h = max(faces, key=lambda item: item[2] * item[3])
    face = gray[y : y + h, x : x + w]
    face = cv2.resize(face, FACE_SIZE)
    return face, (int(x), int(y), int(w), int(h)), rgb


def draw_face_box(rgb: np.ndarray, box: tuple[int, int, int, int] | None) -> np.ndarray:
    cv2, err = load_cv2()
    boxed = rgb.copy()
    if cv2 is not None and box:
        x, y, w, h = box
        cv2.rectangle(boxed, (x, y), (x + w, y + h), (0, 255, 0), 3)
    return boxed


def save_face_sample(student_id: int, image: Image.Image | np.ndarray) -> tuple[bool, str, str | None, np.ndarray | None]:
    try:
        cv2, err = load_cv2()
        if cv2 is None:
            return False, "OpenCV is not installed. Check requirements.txt and Streamlit Cloud logs.", None, None

        student = get_student(student_id)
        if not student:
            return False, "Student not found.", None, None

        face, box, rgb = detect_largest_face(image)
        if face is None:
            return False, "No clear frontal face detected. Try again with better lighting and face position.", None, rgb

        student_code = student["student_code"].replace("/", "_").replace("\\", "_")
        student_dir = SAMPLE_DIR / student_code
        student_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out_path = student_dir / f"{student_code}_{timestamp}.jpg"
        cv2.imwrite(str(out_path), face)
        add_face_sample(student_id, str(out_path.relative_to(BASE_DIR)))

        preview = draw_face_box(rgb, box)
        return True, f"Face sample saved for {student['student_name']}.", str(out_path), preview
    except Exception as exc:
        return False, f"Face sample could not be saved: {exc}", None, None


def create_lbph_recognizer():
    cv2, err = load_cv2()
    if cv2 is None:
        raise RuntimeError("OpenCV is not installed. Error: " + str(err))
    if not hasattr(cv2, "face") or not hasattr(cv2.face, "LBPHFaceRecognizer_create"):
        raise RuntimeError("LBPH is unavailable. Use opencv-contrib-python-headless in requirements.txt.")
    return cv2, cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)


def train_model() -> tuple[bool, str, dict[str, Any]]:
    try:
        cv2, recognizer = create_lbph_recognizer()
    except Exception as exc:
        return False, str(exc), {}

    samples_df = get_face_samples()
    if samples_df.empty:
        return False, "No face samples found. Capture student faces before training.", {}

    faces: list[np.ndarray] = []
    labels: list[int] = []
    label_map: dict[str, dict[str, Any]] = {}
    skipped = 0

    for _, row in samples_df.iterrows():
        image_path = BASE_DIR / row["image_path"]
        if not image_path.exists():
            skipped += 1
            continue
        face = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if face is None:
            skipped += 1
            continue
        face = cv2.resize(face, FACE_SIZE)
        student_id = int(row["student_id"])
        faces.append(face)
        labels.append(student_id)
        label_map[str(student_id)] = {
            "student_id": student_id,
            "student_code": row["student_code"],
            "student_name": row["student_name"],
            "class_section": row["class_section"],
        }

    if len(faces) == 0:
        return False, "No valid face images could be used for training.", {"skipped": skipped}

    recognizer.train(faces, np.array(labels, dtype=np.int32))
    recognizer.write(str(MODEL_PATH))

    with open(LABEL_MAP_PATH, "w", encoding="utf-8") as fh:
        json.dump(label_map, fh, indent=2)

    details = {
        "students_trained": len(set(labels)),
        "samples_used": len(faces),
        "samples_skipped": skipped,
        "model_path": str(MODEL_PATH.relative_to(BASE_DIR)),
    }
    return True, "Model trained successfully.", details


def model_available() -> bool:
    return MODEL_PATH.exists() and LABEL_MAP_PATH.exists()


def recognize_face(image: Image.Image | np.ndarray, threshold: float = 70.0) -> tuple[bool, str, dict[str, Any], np.ndarray | None]:
    if not model_available():
        return False, "No trained model found. Train the model first.", {}, None

    try:
        cv2, recognizer = create_lbph_recognizer()
        face, box, rgb = detect_largest_face(image)
        if face is None:
            return False, "No clear frontal face detected.", {}, rgb

        recognizer.read(str(MODEL_PATH))
        predicted_label, confidence = recognizer.predict(face)
        confidence = float(confidence)

        with open(LABEL_MAP_PATH, "r", encoding="utf-8") as fh:
            label_map = json.load(fh)

        student_info = label_map.get(str(predicted_label))
        preview = draw_face_box(rgb, box)

        if not student_info:
            return False, "Face predicted but student label was not found in the label map.", {
                "confidence": confidence,
                "student_id": predicted_label,
            }, preview

        result = {
            **student_info,
            "confidence": confidence,
            "threshold": threshold,
            "recognized": confidence <= threshold,
        }

        if confidence <= threshold:
            return True, f"Recognized: {student_info['student_name']}", result, preview

        return False, "Face detected but confidence was below the selected threshold. Treat as unrecognized.", result, preview
    except Exception as exc:
        return False, f"Recognition failed: {exc}", {}, None


# ==================================================
# Styling
# ==================================================
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    .hero {
        padding: 2.2rem;
        border-radius: 1.2rem;
        background: linear-gradient(135deg, #0f172a, #1d4ed8);
        color: white;
        margin-bottom: 1.2rem;
    }
    .hero h1 {font-size: 2.6rem; margin-bottom: 0.4rem;}
    .hero p {font-size: 1.05rem; color: #dbeafe; max-width: 950px;}
    .module-card {
        padding: 1.25rem;
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 1rem;
        min-height: 145px;
        box-shadow: 0 6px 18px rgba(15,23,42,0.06);
    }
    .module-card h3 {font-size: 1.05rem; margin: 0 0 0.4rem 0; color: #1e3a8a;}
    .module-card p {font-size: 0.92rem; color: #475569; line-height: 1.45;}
    .footer-note {color:#64748b; font-size:0.85rem; text-align:center; margin-top: 2rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ==================================================
# Session and auth helpers
# ==================================================
init_db()

if "user" not in st.session_state:
    st.session_state.user = None


def current_user():
    return st.session_state.get("user")


def require_login() -> bool:
    if current_user() is None:
        st.warning("Please log in to access this module.")
        return False
    return True


def require_admin() -> bool:
    if not require_login():
        return False
    if current_user()["role"] != "Admin":
        st.error("Only administrators can access this page.")
        return False
    return True


def image_from_uploaded_or_camera(uploaded_file, camera_file):
    source = uploaded_file or camera_file
    if source is None:
        return None
    return Image.open(source).convert("RGB")


# ==================================================
# Sidebar
# ==================================================
with st.sidebar:
    st.title("🎓 AI Attendance")
    st.caption("Facial-recognition attendance system")

    if current_user():
        st.success(f"Logged in as {current_user()['username']} ({current_user()['role']})")
        if st.button("Logout", use_container_width=True):
            log_action(current_user()["user_id"], "Logout")
            st.session_state.user = None
            st.rerun()
    else:
        st.info("Not logged in")

    pages = ["Home", "Login"] if current_user() is None else [
        "Home",
        "Dashboard",
        "Student Registration",
        "Face Capture",
        "Train Model",
        "Mark Attendance",
        "Reports",
        "System Settings",
    ]
    if current_user() and current_user()["role"] == "Admin":
        pages.append("User Management")

    page = st.radio("Navigation", pages)

    st.divider()
    st.caption("Default demo login")
    st.code("admin / admin123\nfaculty / faculty123", language="text")


# ==================================================
# Pages
# ==================================================
def home_page():
    st.markdown(
        """
        <div class="hero">
            <h1>AI-Based Attendance Management System</h1>
            <p>
                A Streamlit application for secure login, student registration, browser-camera face capture,
                LBPH model training, facial-recognition attendance marking, and report generation.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    counts = dashboard_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Registered students", counts["students"])
    c2.metric("Face samples", counts["samples"])
    c3.metric("Present today", counts["today_present"])
    c4.metric("Active users", counts["users"])

    st.subheader("Core system modules")
    m1, m2, m3 = st.columns(3)
    cards = [
        ("🔐 Authentication", "Secure login with password hashing and role-based access for Admin and Faculty users."),
        ("👨‍🎓 Student Registration", "Create student records with ID, name, class or section, and link them to captured face samples."),
        ("📷 Face Capture", "Use browser camera input to capture frontal face samples and store them for training."),
        ("🧠 Model Training", "Train an OpenCV LBPH recognizer from the saved student face images."),
        ("✅ Attendance Marking", "Recognize a face from camera input and create one attendance entry per student per day."),
        ("📊 Reports", "Filter attendance by date and class, view tabular reports, and download CSV outputs."),
    ]
    for col, (title, text) in zip([m1, m2, m3, m1, m2, m3], cards):
        with col:
            st.markdown(f"<div class='module-card'><h3>{title}</h3><p>{text}</p></div>", unsafe_allow_html=True)
            st.write("")

    st.info("Workflow: Login → Register Student → Capture Face Samples → Train Model → Mark Attendance → Generate Reports")
    st.markdown(
        f"<div class='footer-note'>Homepage loaded on {datetime.now().strftime('%d-%m-%Y %I:%M %p')}</div>",
        unsafe_allow_html=True,
    )


def login_page():
    st.header("🔐 Login")
    if current_user():
        st.success("You are already logged in.")
        return

    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login", use_container_width=True)

    if submitted:
        user = authenticate_user(username, password)
        if user:
            st.session_state.user = user
            st.success("Login successful.")
            st.rerun()
        else:
            st.error("Invalid username or password.")


def dashboard_page():
    if not require_login():
        return
    st.header("📌 Dashboard")
    counts = dashboard_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students", counts["students"])
    c2.metric("Face samples", counts["samples"])
    c3.metric("Today present", counts["today_present"])
    c4.metric("Users", counts["users"])

    st.subheader("Recent attendance")
    report = attendance_report()
    if report.empty:
        st.info("No attendance records yet.")
    else:
        st.dataframe(report.head(20), use_container_width=True)


def student_registration_page():
    if not require_login():
        return
    st.header("👨‍🎓 Student Registration")

    with st.form("student_form", clear_on_submit=True):
        col1, col2, col3 = st.columns(3)
        student_code = col1.text_input("Student ID", placeholder="Example: S001")
        student_name = col2.text_input("Student Name", placeholder="Example: Amit Kumar")
        class_section = col3.text_input("Class / Section", placeholder="Example: BCA-1A")
        submitted = st.form_submit_button("Save Student", use_container_width=True)

    if submitted:
        if not student_code or not student_name or not class_section:
            st.error("Please fill all fields.")
        else:
            ok, msg = add_student(student_code, student_name, class_section, current_user()["user_id"])
            if ok:
                log_action(current_user()["user_id"], f"Registered student {student_code}")
                st.success(msg)
            else:
                st.error(msg)

    st.subheader("Registered Students")
    students = list_students()
    if students.empty:
        st.info("No students registered yet.")
    else:
        st.dataframe(students, use_container_width=True)


def face_capture_page():
    if not require_login():
        return
    st.header("📷 Face Capture")

    students = list_students()
    if students.empty:
        st.warning("Register at least one student first.")
        return

    students["display"] = students["student_code"] + " - " + students["student_name"] + " (" + students["class_section"] + ")"
    selected_display = st.selectbox("Select Student", students["display"].tolist())
    student_id = int(students.loc[students["display"] == selected_display, "student_id"].iloc[0])

    st.write("Capture one clear frontal face image at a time. For better training, capture 5–10 samples per student.")
    col1, col2 = st.columns(2)
    with col1:
        camera_file = st.camera_input("Capture from camera")
    with col2:
        uploaded_file = st.file_uploader("Or upload a face image", type=["jpg", "jpeg", "png"])

    image = image_from_uploaded_or_camera(uploaded_file, camera_file)
    if image is not None:
        st.image(image, caption="Selected image", width=320)
        if st.button("Save Face Sample", use_container_width=True):
            ok, msg, _, preview = save_face_sample(student_id, image)
            if ok:
                log_action(current_user()["user_id"], f"Captured face sample for student_id {student_id}")
                st.success(msg)
                if preview is not None:
                    st.image(preview, caption="Detected face", width=320)
            else:
                st.error(msg)
                if preview is not None:
                    st.image(preview, caption="Image checked", width=320)

    st.subheader("Existing Face Samples")
    samples = get_face_samples()
    if samples.empty:
        st.info("No face samples captured yet.")
    else:
        st.dataframe(samples, use_container_width=True)


def train_model_page():
    if not require_login():
        return
    st.header("🧠 Train Model")
    samples = get_face_samples()
    st.metric("Available face samples", len(samples))
    st.metric("Model available", "Yes" if model_available() else "No")

    st.warning("Train the model after adding or updating face samples.")
    if st.button("Start LBPH Training", use_container_width=True):
        with st.spinner("Training model..."):
            ok, msg, details = train_model()
        if ok:
            log_action(current_user()["user_id"], "Trained face recognition model")
            st.success(msg)
            st.json(details)
        else:
            st.error(msg)
            if details:
                st.json(details)


def mark_attendance_page():
    if not require_login():
        return
    st.header("✅ Mark Attendance")

    if not model_available():
        st.warning("No trained model found. Please capture face samples and train the model first.")
        return

    threshold = st.slider("Recognition threshold", min_value=30.0, max_value=120.0, value=70.0, step=5.0)
    st.caption("For LBPH, lower confidence/distance is better. Increase the threshold if valid students are not recognized.")

    col1, col2 = st.columns(2)
    with col1:
        camera_file = st.camera_input("Capture attendance image")
    with col2:
        uploaded_file = st.file_uploader("Or upload image", type=["jpg", "jpeg", "png"])

    image = image_from_uploaded_or_camera(uploaded_file, camera_file)
    if image is not None:
        st.image(image, caption="Attendance image", width=320)
        if st.button("Recognize and Mark Attendance", use_container_width=True):
            ok, msg, result, preview = recognize_face(image, threshold=threshold)
            if preview is not None:
                st.image(preview, caption="Recognition preview", width=320)

            if ok and result.get("recognized"):
                marked, mark_msg = mark_attendance(
                    int(result["student_id"]),
                    float(result.get("confidence", 0)),
                    current_user()["user_id"],
                )
                st.success(msg)
                st.json(result)
                if marked:
                    log_action(current_user()["user_id"], f"Marked attendance for student_id {result['student_id']}")
                    st.success(mark_msg)
                else:
                    st.warning(mark_msg)
            else:
                st.error(msg)
                if result:
                    st.json(result)


def reports_page():
    if not require_login():
        return
    st.header("📊 Attendance Reports")

    col1, col2, col3 = st.columns(3)
    start = col1.date_input("Start date", value=date.today())
    end = col2.date_input("End date", value=date.today())
    classes = ["All"] + class_sections()
    selected_class = col3.selectbox("Class / Section", classes)

    report = attendance_report(start, end, selected_class)
    if report.empty:
        st.info("No attendance records found for the selected filters.")
    else:
        st.dataframe(report, use_container_width=True)
        csv = report.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download CSV Report",
            data=csv,
            file_name=f"attendance_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True,
        )


def settings_page():
    if not require_login():
        return
    st.header("⚙️ System Settings")

    cv2, cv2_error = load_cv2()
    st.subheader("Environment check")
    st.write("OpenCV:", "Installed" if cv2 is not None else f"Not installed: {cv2_error}")
    if cv2 is not None:
        st.write("LBPH support:", "Available" if hasattr(cv2, "face") and hasattr(cv2.face, "LBPHFaceRecognizer_create") else "Not available")

    st.subheader("Storage paths")
    st.code(f"Database: {DB_PATH}\nFace samples: {SAMPLE_DIR}\nModels: {MODEL_DIR}", language="text")

    if st.button("Create Database Backup", use_container_width=True):
        path = backup_database()
        log_action(current_user()["user_id"], "Created database backup")
        st.success(f"Backup created: {path.name}")

    st.subheader("System logs")
    with get_connection() as conn:
        logs = pd.read_sql_query(
            """
            SELECT l.log_id, u.username, l.action, l.created_at
            FROM system_logs l
            LEFT JOIN users u ON u.user_id = l.user_id
            ORDER BY l.created_at DESC
            LIMIT 100
            """,
            conn,
        )
    st.dataframe(logs, use_container_width=True)


def user_management_page():
    if not require_admin():
        return
    st.header("👥 User Management")

    with st.form("user_form", clear_on_submit=True):
        col1, col2, col3 = st.columns(3)
        username = col1.text_input("Username")
        password = col2.text_input("Password", type="password")
        role = col3.selectbox("Role", ["Admin", "Faculty"])
        submitted = st.form_submit_button("Create User", use_container_width=True)

    if submitted:
        if not username or not password:
            st.error("Username and password are required.")
        else:
            ok, msg = create_user(username, password, role)
            if ok:
                log_action(current_user()["user_id"], f"Created user {username}")
                st.success(msg)
            else:
                st.error(msg)

    st.subheader("Users")
    st.dataframe(list_users(), use_container_width=True)


# ==================================================
# Router
# ==================================================
if page == "Home":
    home_page()
elif page == "Login":
    login_page()
elif page == "Dashboard":
    dashboard_page()
elif page == "Student Registration":
    student_registration_page()
elif page == "Face Capture":
    face_capture_page()
elif page == "Train Model":
    train_model_page()
elif page == "Mark Attendance":
    mark_attendance_page()
elif page == "Reports":
    reports_page()
elif page == "System Settings":
    settings_page()
elif page == "User Management":
    user_management_page()

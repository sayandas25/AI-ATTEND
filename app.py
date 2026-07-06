from __future__ import annotations

from datetime import date, datetime
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from modules import database as db
from modules import face_engine

# --------------------------------------------------
# Initial setup
# --------------------------------------------------
st.set_page_config(
    page_title="AI Attendance Management System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

db.init_db()

# --------------------------------------------------
# Styling
# --------------------------------------------------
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
    .small-muted {color: #64748b; font-size: 0.9rem;}
    .footer-note {color:#64748b; font-size:0.85rem; text-align:center; margin-top: 2rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------
# Session state
# --------------------------------------------------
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


# --------------------------------------------------
# Sidebar navigation
# --------------------------------------------------
with st.sidebar:
    st.title("🎓 AI Attendance")
    st.caption("Facial recognition attendance system")

    if current_user():
        st.success(f"Logged in as {current_user()['username']} ({current_user()['role']})")
        if st.button("Logout", use_container_width=True):
            db.log_action(current_user()["user_id"], "Logout")
            st.session_state.user = None
            st.rerun()
    else:
        st.info("Not logged in")

    base_pages = ["Home", "Login"] if current_user() is None else [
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
        base_pages.append("User Management")

    page = st.radio("Navigation", base_pages)

    st.divider()
    st.caption("Default demo login")
    st.code("admin / admin123\nfaculty / faculty123", language="text")


# --------------------------------------------------
# Pages
# --------------------------------------------------
def home_page():
    st.markdown(
        """
        <div class="hero">
            <h1>AI-Based Attendance Management System</h1>
            <p>
                A Streamlit application for secure login, student registration, webcam-based face capture,
                LBPH model training, facial-recognition attendance marking, and report generation.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    counts = db.dashboard_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Registered students", counts["students"])
    c2.metric("Face samples", counts["samples"])
    c3.metric("Present today", counts["today_present"])
    c4.metric("Active users", counts["users"])

    st.subheader("Core system modules")
    m1, m2, m3 = st.columns(3)
    cards = [
        ("🔐 Authentication", "Secure login with bcrypt password hashing and role-based access for Admin and Faculty users."),
        ("👨‍🎓 Student Registration", "Create student records with ID, name, class or section, and link them to captured face samples."),
        ("📷 Face Capture", "Use browser camera input to capture frontal face samples and store them for training."),
        ("🧠 Model Training", "Train an OpenCV LBPH recognizer from the saved student face images."),
        ("✅ Attendance Marking", "Recognize a face from camera input and automatically create one attendance entry per student per day."),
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
        user = db.authenticate_user(username, password)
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
    counts = db.dashboard_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students", counts["students"])
    c2.metric("Face samples", counts["samples"])
    c3.metric("Today present", counts["today_present"])
    c4.metric("Users", counts["users"])

    st.subheader("Recent attendance")
    report = db.attendance_report()
    if report.empty:
        st.info("No attendance records yet.")
    else:
        st.dataframe(report.head(20), use_container_width=True)


def student_registration_page():
    if not require_login():
        return
    st.header("👨‍🎓 Student Registration")

    with st.form("student_form", clear_on_submit=True):
        student_code = st.text_input("Student ID / Roll Number")
        student_name = st.text_input("Student Name")
        class_section = st.text_input("Class / Section")
        submitted = st.form_submit_button("Save Student", use_container_width=True)

    if submitted:
        if not all([student_code.strip(), student_name.strip(), class_section.strip()]):
            st.error("Please fill all fields.")
        else:
            ok, message = db.create_student(
                student_code, student_name, class_section, current_user()["user_id"]
            )
            if ok:
                db.log_action(current_user()["user_id"], f"Registered student {student_code}")
                st.success(message)
            else:
                st.error(message)

    st.subheader("Registered students")
    students = db.list_students()
    st.dataframe(students, use_container_width=True, hide_index=True)


def face_capture_page():
    if not require_login():
        return
    st.header("📷 Face Capture")
    students = db.list_students()
    if students.empty:
        st.warning("Register at least one student first.")
        return

    display_map = {
        f"{row.student_code} - {row.student_name} ({row.class_section})": int(row.student_id)
        for row in students.itertuples()
    }
    selected = st.selectbox("Select student", list(display_map.keys()))
    student_id = display_map[selected]

    st.write("Capture one clear frontal face at a time. For best results, capture 5–10 samples per student.")
    col1, col2 = st.columns(2)
    with col1:
        camera_file = st.camera_input("Capture from webcam")
    with col2:
        uploaded_file = st.file_uploader("Or upload a face image", type=["jpg", "jpeg", "png"])

    image = image_from_uploaded_or_camera(uploaded_file, camera_file)
    if image:
        st.image(image, caption="Input image", use_container_width=True)
        if st.button("Save detected face sample", use_container_width=True):
            ok, message, path, preview = face_engine.save_face_sample(student_id, image)
            if preview is not None:
                st.image(preview, caption="Detected face preview", use_container_width=True)
            if ok:
                db.log_action(current_user()["user_id"], f"Captured face sample for student_id {student_id}")
                st.success(message)
                st.caption(f"Saved at: {path}")
            else:
                st.error(message)

    st.subheader("Current sample counts")
    st.dataframe(db.list_students(), use_container_width=True, hide_index=True)


def train_model_page():
    if not require_login():
        return
    st.header("🧠 Train Face Recognition Model")
    samples = db.get_face_samples()
    if samples.empty:
        st.warning("No face samples available. Capture face samples before training.")
        return

    summary = samples.groupby(["student_code", "student_name", "class_section"]).size().reset_index(name="sample_count")
    st.dataframe(summary, use_container_width=True, hide_index=True)

    st.info("The app uses OpenCV's LBPH recognizer. For LBPH, lower confidence/distance is better during recognition.")
    if st.button("Start Training", use_container_width=True):
        with st.spinner("Training model..."):
            ok, message, details = face_engine.train_model()
        if ok:
            db.log_action(current_user()["user_id"], "Trained LBPH face model")
            st.success(message)
            st.json(details)
        else:
            st.error(message)
            if details:
                st.json(details)


def mark_attendance_page():
    if not require_login():
        return
    st.header("✅ Mark Attendance")
    if not face_engine.model_available():
        st.warning("No trained model found. Please train the model first.")
        return

    threshold = st.slider(
        "Recognition threshold",
        min_value=30.0,
        max_value=120.0,
        value=70.0,
        step=1.0,
        help="For LBPH, lower confidence/distance is better. Increase only if genuine matches are being missed.",
    )

    col1, col2 = st.columns(2)
    with col1:
        camera_file = st.camera_input("Capture face for attendance")
    with col2:
        uploaded_file = st.file_uploader("Or upload image for recognition", type=["jpg", "jpeg", "png"])

    image = image_from_uploaded_or_camera(uploaded_file, camera_file)
    if image:
        st.image(image, caption="Attendance input", use_container_width=True)
        if st.button("Recognize and Mark Attendance", use_container_width=True):
            ok, message, result, preview = face_engine.recognize_face(image, threshold=threshold)
            if preview is not None:
                st.image(preview, caption="Detected face", use_container_width=True)
            if ok:
                student_id = int(result["student_id"])
                marked, mark_msg = db.mark_attendance(
                    student_id=student_id,
                    confidence=float(result["confidence"]),
                    marked_by=current_user()["user_id"],
                )
                st.success(message)
                st.write(f"**Student:** {result['student_name']}  ")
                st.write(f"**Student ID:** {result['student_code']}  ")
                st.write(f"**Class:** {result['class_section']}  ")
                st.write(f"**Confidence/Distance:** {result['confidence']:.2f}")
                if marked:
                    db.log_action(current_user()["user_id"], f"Marked attendance for student_id {student_id}")
                    st.success(mark_msg)
                else:
                    st.warning(mark_msg)
            else:
                st.error(message)
                if result:
                    st.json(result)


def reports_page():
    if not require_login():
        return
    st.header("📊 Attendance Reports")

    classes = ["All"] + db.get_classes()
    c1, c2, c3 = st.columns(3)
    with c1:
        start_date = st.date_input("Start date", value=date.today())
    with c2:
        end_date = st.date_input("End date", value=date.today())
    with c3:
        class_section = st.selectbox("Class / Section", classes)

    report = db.attendance_report(
        start_date=start_date.isoformat(),
        end_date=end_date.isoformat(),
        class_section=class_section,
    )

    st.write(f"Records found: **{len(report)}**")
    st.dataframe(report, use_container_width=True, hide_index=True)

    csv = report.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download CSV Report",
        data=csv,
        file_name=f"attendance_report_{start_date}_{end_date}.csv",
        mime="text/csv",
        use_container_width=True,
    )


def system_settings_page():
    if not require_login():
        return
    st.header("⚙️ System Settings")
    st.subheader("Database backup")
    if st.button("Create SQLite backup", use_container_width=True):
        backup_path = db.backup_database()
        db.log_action(current_user()["user_id"], f"Created database backup {backup_path.name}")
        st.success(f"Backup created: {backup_path.name}")
        with open(backup_path, "rb") as fh:
            st.download_button(
                "Download backup database",
                data=fh.read(),
                file_name=backup_path.name,
                mime="application/octet-stream",
                use_container_width=True,
            )

    st.subheader("Model status")
    if face_engine.model_available():
        st.success("A trained face recognition model is available.")
    else:
        st.warning("No trained model is available yet.")

    st.subheader("Activity logs")
    with db.get_connection() as conn:
        logs = pd.read_sql_query(
            """
            SELECT l.log_id, u.username, l.action, l.created_at
            FROM logs l
            LEFT JOIN users u ON u.user_id = l.user_id
            ORDER BY l.log_id DESC
            LIMIT 100
            """,
            conn,
        )
    st.dataframe(logs, use_container_width=True, hide_index=True)


def user_management_page():
    if not require_admin():
        return
    st.header("👥 User Management")
    with st.form("create_user_form", clear_on_submit=True):
        username = st.text_input("New username")
        password = st.text_input("New password", type="password")
        role = st.selectbox("Role", ["Admin", "Faculty"])
        submitted = st.form_submit_button("Create User", use_container_width=True)

    if submitted:
        if not username.strip() or not password.strip():
            st.error("Please enter username and password.")
        else:
            ok, message = db.create_user(username, password, role)
            if ok:
                db.log_action(current_user()["user_id"], f"Created user {username}")
                st.success(message)
            else:
                st.error(message)

    st.subheader("Existing users")
    st.dataframe(db.list_users(), use_container_width=True, hide_index=True)


page_map = {
    "Home": home_page,
    "Login": login_page,
    "Dashboard": dashboard_page,
    "Student Registration": student_registration_page,
    "Face Capture": face_capture_page,
    "Train Model": train_model_page,
    "Mark Attendance": mark_attendance_page,
    "Reports": reports_page,
    "System Settings": system_settings_page,
    "User Management": user_management_page,
}

page_map[page]()

from flask import Flask, render_template, Response, request, redirect, url_for, session, send_file
from camera import generate_frames
import os
from werkzeug.utils import secure_filename
import pandas as pd
from collections import Counter
import json

# PDF
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

from functools import wraps

app = Flask(__name__)
app.secret_key = "supersecretkey123"

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

user_data = {}

# =========================
# LOGIN REQUIRED DECORATOR (FIXED)
# =========================
def login_required(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        if 'user' not in session:
            return redirect(url_for('login'))
        return func(*args, **kwargs)
    return wrapper

# =========================
# HOME PAGE
# =========================
@app.route('/', methods=['GET', 'POST'])
@login_required
def index():
    global user_data

    if request.method == 'POST':
        try:
            user_data = {
                "age": int(request.form.get("age", 25)),
                "working_hours": int(request.form.get("working_hours", 8)),
                "break_time": int(request.form.get("break_time", 1)),
                "overtime": int(request.form.get("overtime", 0)),
                "stress": int(request.form.get("stress", 5)),
                "task": int(request.form.get("task", 70))
            }

            # clear old images
            for f in os.listdir(UPLOAD_FOLDER):
                os.remove(os.path.join(UPLOAD_FOLDER, f))

            files = request.files.getlist("images")
            name = request.form.get("name", "employee")

            for i, file in enumerate(files):
                if file and file.filename != "":
                    filename = secure_filename(f"{name}_{i}.jpg")
                    file.save(os.path.join(UPLOAD_FOLDER, filename))

            return redirect(url_for('camera_page'))

        except Exception as e:
            return f"Error: {str(e)}"

    return render_template("index.html", user=session.get('user'))

# =========================
# LOGIN
# =========================
@app.route('/login', methods=['GET', 'POST'])
def login():

    if request.method == 'POST':
        username = request.form.get("username")
        password = request.form.get("password")

        if not os.path.exists("users.json"):
            return "No users found"

        with open("users.json", "r") as f:
            users = json.load(f)

        if username in users and users[username] == password:
            session['user'] = username
            return redirect('/')
        else:
            return render_template("login.html", error="Invalid Credentials")

    return render_template("login.html")

# =========================
# REGISTER
# =========================
@app.route('/register', methods=['POST'])
def register():

    username = request.form.get("username")
    password = request.form.get("password")

    if not os.path.exists("users.json"):
        with open("users.json", "w") as f:
            json.dump({}, f)

    with open("users.json", "r") as f:
        users = json.load(f)

    users[username] = password

    with open("users.json", "w") as f:
        json.dump(users, f)

    return redirect('/login')

# =========================
# LOGOUT
# =========================
@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect('/login')

# =========================
# CAMERA PAGE
# =========================
@app.route('/camera')
@login_required
def camera_page():
    return render_template("camera.html", user=session.get('user'))

# =========================
# VIDEO STREAM
# =========================
@app.route('/video')
@login_required
def video():
    return Response(
        generate_frames(user_data),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

# =========================
# DASHBOARD
# =========================
@app.route('/dashboard')
@login_required
def dashboard():

    if not os.path.exists("burnout_history.csv"):
        return "No data available yet"

    try:
        df = pd.read_csv("burnout_history.csv", on_bad_lines='skip')

        if df.empty:
            return "No valid records found"

        # 🔥 CLEAN VALUES
        df["Burnout"] = df["Burnout"].astype(str)
        df["Burnout"] = df["Burnout"].str.replace("🔴","").str.replace("🟢","")
        df["Burnout"] = df["Burnout"].str.replace("????","")
        df["Burnout"] = df["Burnout"].str.strip()

        counts = df["Burnout"].value_counts().to_dict()

        print("DEBUG COUNTS:", counts)  # check in terminal

        return render_template("dashboard.html", counts=counts)

    except Exception as e:
        return f"Dashboard Error: {str(e)}"

# =========================
# PDF REPORT (PROFESSIONAL)
# =========================
@app.route('/report')
@login_required
def report():

    if not os.path.exists("burnout_history.csv"):
        return "No data"

    df = pd.read_csv("burnout_history.csv", on_bad_lines='skip')

    file_path = "report.pdf"

    pdf = SimpleDocTemplate(file_path)
    styles = getSampleStyleSheet()

    content = []

    # Title
    content.append(Paragraph("Employee Burnout Report", styles['Title']))
    content.append(Spacer(1, 20))

    # Table Data
    table_data = [list(df.columns)]

    for _, row in df.iterrows():
        table_data.append(list(row))

    table = Table(table_data)

    table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.grey),
        ('TEXTCOLOR',(0,0),(-1,0),colors.white),
        ('ALIGN',(0,0),(-1,-1),'CENTER'),
        ('GRID', (0,0), (-1,-1), 1, colors.black),
        ('FONTSIZE', (0,0), (-1,-1), 8)
    ]))

    content.append(table)

    pdf.build(content)

    return send_file(file_path, as_attachment=True)

# =========================
# RUN APP
# =========================
if __name__ == "__main__":
    print("🔥 Starting Flask Server...")
    app.run(debug=True, use_reloader=False)
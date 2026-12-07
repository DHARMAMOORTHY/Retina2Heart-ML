# ============================================================
# 🧠 HEART RISK AI – FINAL COMPLETE SYSTEM
# DragDrop + Graph + FULL Clinical Recommendation
# ============================================================

import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

from PyQt5.QtWidgets import *
from PyQt5.QtGui import *
from PyQt5.QtCore import *
from tensorflow.keras.models import load_model

# =============================
# CONFIG
# =============================
MODEL_PATH = "best_cpu_mobilenet_model.keras"
IMG_SIZE = 160

CLASS_NAMES = [
    "Very Low Risk",
    "Low Risk",
    "Moderate Risk",
    "High Risk",
    "Critical Risk"
]

model = load_model(MODEL_PATH)

# =============================
# DRAG & DROP LABEL
# =============================
class DragDropLabel(QLabel):

    def __init__(self, parent):
        super().__init__()
        self.parent = parent
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            self.setStyleSheet("border: 3px solid #22c55e;")
            event.accept()
        else:
            event.ignore()

    def dragLeaveEvent(self, event):
        self.setStyleSheet("")

    def dropEvent(self, event):
        self.setStyleSheet("")
        file_path = event.mimeData().urls()[0].toLocalFile()

        if file_path.lower().endswith(('.png', '.jpg', '.jpeg')):
            self.parent.load_image_from_path(file_path)

# =============================
# MAIN WINDOW
# =============================
class HeartRiskAI(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("HeartRisk AI - Final Medical Dashboard")
        self.setGeometry(100, 50, 1550, 900)
        self.setStyleSheet(self.style())

        self.original_image = None
        self.processed_image = None

        self.init_ui()

    # =============================
    # UI SETUP
    # =============================
    def init_ui(self):

        main_layout = QHBoxLayout()

        # SIDEBAR
        sidebar = QVBoxLayout()

        self.btn_dashboard = QPushButton("🏠 Dashboard")
        self.btn_reports = QPushButton("📊 Reports")

        for btn in [self.btn_dashboard, self.btn_reports]:
            btn.clicked.connect(self.switch_page)
            sidebar.addWidget(btn)

        sidebar.addStretch()

        side_widget = QWidget()
        side_widget.setLayout(sidebar)
        side_widget.setFixedWidth(200)
        side_widget.setObjectName("sidebar")

        # STACKED PAGES
        self.stack = QStackedWidget()
        self.stack.addWidget(self.dashboard_page())
        self.stack.addWidget(QLabel("📊 Reports Coming Soon"))

        main_layout.addWidget(side_widget)
        main_layout.addWidget(self.stack)

        container = QWidget()
        container.setLayout(main_layout)
        self.setCentralWidget(container)

    # =============================
    # DASHBOARD PAGE
    # =============================
    def dashboard_page(self):

        layout = QHBoxLayout()

        # LEFT
        left = QVBoxLayout()

        self.image_label = DragDropLabel(self)
        self.image_label.setText("Drag & Drop Image\nor Click Browse")
        self.image_label.setFixedSize(280, 280)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setObjectName("box")

        btn_upload = QPushButton("Browse")
        btn_upload.clicked.connect(self.load_image)

        left.addWidget(self.image_label)
        left.addWidget(btn_upload)

        # MIDDLE
        mid = QVBoxLayout()

        self.proc_label = QLabel("Processed Image")
        self.proc_label.setFixedSize(280, 280)
        self.proc_label.setAlignment(Qt.AlignCenter)
        self.proc_label.setObjectName("box")

        btn_pre = QPushButton("Run Preprocessing")
        btn_pre.clicked.connect(self.preprocess)

        mid.addWidget(self.proc_label)
        mid.addWidget(btn_pre)

        # RIGHT
        right = QVBoxLayout()

        self.progress = QProgressBar()

        btn_pred = QPushButton("Predict Risk")
        btn_pred.clicked.connect(self.predict)

        self.result = QLabel("Prediction Result")
        self.result.setAlignment(Qt.AlignCenter)

        btn_graph = QPushButton("Show Graph")
        btn_graph.clicked.connect(self.show_graph)

        self.doctor = QTextEdit()
        self.doctor.setReadOnly(True)
        self.doctor.setFixedHeight(350)

        right.addWidget(self.progress)
        right.addWidget(btn_pred)
        right.addWidget(self.result)
        right.addWidget(btn_graph)
        right.addWidget(self.doctor)

        layout.addLayout(left)
        layout.addLayout(mid)
        layout.addLayout(right)

        w = QWidget()
        w.setLayout(layout)
        return w

    # =============================
    # SWITCH PAGE
    # =============================
    def switch_page(self):
        if self.sender() == self.btn_dashboard:
            self.stack.setCurrentIndex(0)
        else:
            self.stack.setCurrentIndex(1)

    # =============================
    # LOAD IMAGE
    # =============================
    def load_image(self):

        file, _ = QFileDialog.getOpenFileName(
            self,
            "Select Image",
            "C:/",
            "Images (*.png *.jpg *.jpeg)"
        )

        if file:
            self.load_image_from_path(file)

    def load_image_from_path(self, file):

        self.original_image = cv2.imread(file)

        pix = QPixmap(file).scaled(280, 280, Qt.KeepAspectRatio)
        self.image_label.setPixmap(pix)

    # =============================
    # PREPROCESS
    # =============================
    def preprocess(self):

        if self.original_image is None:
            QMessageBox.warning(self, "Error", "Upload image first")
            return

        lab = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(2.5, (8, 8))
        l = clahe.apply(l)

        merged = cv2.merge((l, a, b))
        enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

        self.processed_image = enhanced

        rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch*w, QImage.Format_RGB888)

        self.proc_label.setPixmap(QPixmap.fromImage(qimg).scaled(280,280))

    # =============================
    # PREDICT
    # =============================
    def predict(self):

        if self.processed_image is None:
            QMessageBox.warning(self, "Error", "Run preprocessing first")
            return

        self.progress.setValue(30)

        img = cv2.resize(self.processed_image, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0
        img = np.expand_dims(img, axis=0)

        self.preds = model.predict(img)[0]

        self.progress.setValue(100)

        idx = np.argmax(self.preds)
        risk = CLASS_NAMES[idx]
        conf = self.preds[idx] * 100

        self.result.setText(f"{risk}\nConfidence: {conf:.2f}%")

        self.doctor.setText(self.get_recommendation(risk))

    # =============================
    # GRAPH
    # =============================
    def show_graph(self):

        if not hasattr(self, 'preds'):
            QMessageBox.warning(self, "Error", "Run prediction first")
            return

        plt.figure()
        plt.bar(CLASS_NAMES, self.preds * 100)
        plt.title("Risk Probability Distribution")
        plt.ylabel("Percentage")
        plt.xticks(rotation=30)
        plt.show()

    # =============================
    # FULL CLINICAL RECOMMENDATION
    # =============================
    def get_recommendation(self, risk):

        recommendations = {

            "Very Low Risk": """
🟢 VERY LOW RISK

• Condition:
The retinal image indicates normal vascular structure with no visible abnormalities.

• Medical Interpretation:
No signs of cardiovascular stress or microvascular damage.

• Lifestyle Recommendations:
- Maintain a balanced diet (low fat, high fiber)
- Engage in daily physical activity (30 minutes walking or exercise)
- Stay hydrated and manage stress effectively

• Preventive Measures:
- Routine health monitoring
- Maintain ideal body weight

• Suggested Medical Tests:
- Blood pressure check once a year
- Cholesterol (lipid profile) annually

• Follow-Up Plan:
Regular yearly check-ups are sufficient.
""",

            "Low Risk": """
🟢 LOW RISK

• Condition:
Minor variations observed in retinal blood vessels.

• Medical Interpretation:
Early indicators of possible cardiovascular changes.

• Lifestyle Recommendations:
- Reduce salt intake
- Increase physical activity
- Avoid smoking and limit alcohol consumption

• Suggested Medical Tests:
- Blood pressure monitoring
- Lipid profile (cholesterol levels)

• Doctor Recommendation:
Visit a general physician within 6–12 months.

• Warning Signs to Monitor:
- Occasional fatigue
- Mild chest discomfort

• Follow-Up Plan:
Periodic monitoring is advised.
""",

            "Moderate Risk": """
🟡 MODERATE RISK

• Condition:
Noticeable retinal vascular abnormalities indicating moderate cardiovascular stress.

• Medical Interpretation:
Possible hypertension or early-stage heart disease.

• Lifestyle Modifications:
- Strict dietary control (low cholesterol, low salt)
- Regular exercise (minimum 150 minutes per week)
- Stress reduction (meditation, yoga)

• Required Medical Tests:
- ECG (Electrocardiogram)
- Blood glucose test
- Lipid profile

• Doctor Recommendation:
Consult a cardiologist within 2–4 weeks.

• Warning Symptoms:
- Chest pain
- Shortness of breath
- Dizziness or fatigue

• Follow-Up Plan:
Monthly monitoring recommended.
""",

            "High Risk": """
🔴 HIGH RISK

• Condition:
Significant abnormalities detected in retinal vessels.

• Medical Interpretation:
Strong indication of cardiovascular disease or hypertension.

• Immediate Lifestyle Actions:
- Avoid high-fat and high-salt foods
- Stop smoking and alcohol immediately
- Begin medically supervised lifestyle plan

• Urgent Medical Tests:
- ECG and Echocardiogram
- Continuous blood pressure monitoring
- Cardiac enzyme tests

• Doctor Recommendation:
Immediate consultation with a cardiologist (within a few days).

• Critical Warning Symptoms:
- Severe chest pain
- Irregular heartbeat
- Excessive sweating and fatigue

• Follow-Up Plan:
Weekly monitoring is necessary.
""",

            "Critical Risk": """
🚨 CRITICAL RISK

• Condition:
Severe abnormalities indicating critical cardiovascular condition.

• Medical Interpretation:
High probability of heart attack or severe cardiac disorder.

• Emergency Actions:
- Seek immediate hospitalization
- Avoid any physical exertion
- Remain under continuous medical supervision

• Emergency Medical Tests:
- Emergency ECG
- Troponin test
- CT Angiography

• Doctor Recommendation:
Immediate admission to cardiac care unit (ICU if required).

• Critical Symptoms:
- Intense chest pain
- Loss of consciousness
- Difficulty breathing

• Follow-Up Plan:
Continuous monitoring and advanced treatment required.
"""
        }

        return recommendations.get(risk, "No recommendation available")

    # =============================
    # STYLE
    # =============================
    def style(self):
        return """
        QMainWindow {
            background-color: #f1f5f9;
            font-family: Segoe UI;
        }

        #sidebar {
            background-color: #1e293b;
        }

        QPushButton {
            background-color: #3b82f6;
            color: white;
            border-radius: 8px;
            padding: 8px;
        }

        QPushButton:hover {
            background-color: #2563eb;
        }

        #box {
            border: 2px dashed #3b82f6;
            border-radius: 10px;
            background-color: white;
        }

        QTextEdit {
            background-color: white;
            border-radius: 10px;
            padding: 10px;
        }

        QProgressBar {
            background: #e2e8f0;
        }

        QProgressBar::chunk {
            background: #3b82f6;
        }
        """

# =============================
# RUN
# =============================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = HeartRiskAI()
    win.show()
    sys.exit(app.exec_())
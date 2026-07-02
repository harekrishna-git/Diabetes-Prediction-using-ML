import tkinter as tk
from tkinter import messagebox
import joblib
import numpy as np
from docx import Document
from datetime import datetime

# Load models
knn = joblib.load("KNN_model.pkl")
lr = joblib.load("LR_model.pkl")
dt = joblib.load("DT_model.pkl")
rf = joblib.load("RF_model.pkl")
conf_matrices=joblib.load("confusion_matrices.pkl")
accuracy = joblib.load("accuracy.pkl")

def show_knn():
    messagebox.showinfo("KNN Accuracy", f"KNN Accuracy = {accuracy['KNN']} %")

def show_lr():
    messagebox.showinfo("Logistic Regression", f"Logistic Regression Accuracy = {accuracy['LR']} %")

def show_dt():
    messagebox.showinfo("Decision Tree", f"Decision Tree Accuracy = {accuracy['DT']} %")

def show_rf():
    messagebox.showinfo("Random Forest", f"Random Forest Accuracy = {accuracy['RF']} %")

def show_rf_cm():
    cm = conf_matrices["RF"]
    tn, fp, fn, tp = cm.ravel()

    text = f"""
Confusion Matrix (Random Forest)

TN = {tn}   FP = {fp}
FN = {fn}   TP = {tp}

True Positive  = Correctly predicted Diabetic
True Negative  = Correctly predicted Non-Diabetic
False Positive = Healthy predicted as Diabetic ⚠
False Negative = Diabetic predicted as Healthy ⚠⚠ (Dangerous!)
"""
    messagebox.showinfo("Random Forest Confusion Matrix", text)

def reset_form():
    # Clear patient info
    name_entry.delete(0, tk.END)
    pid_entry.delete(0, tk.END)

    # Reset gender to Female (default)
    gender_var.set("Female")

    # Clear ML input fields
    for ent in [e1, e2, e3, e4, e5, e6, e7, e8]:
        ent.config(state="normal")
        ent.delete(0, tk.END)

    
def show_help():
    text = """
Where to get these values?

• Glucose, Insulin → Blood test report
• Blood Pressure → BP machine / pharmacy
• BMI → Weight / (Height in meters)^2

Tip: You can use approximate values for a basic risk check,
but for accuracy, use lab reports.
"""
    messagebox.showinfo("How to use this app", text)


def compare():
    text = f"""
KNN = {accuracy['KNN']} %
Logistic = {accuracy['LR']} %
Decision Tree = {accuracy['DT']} %
Random Forest = {accuracy['RF']} %

Best Model: Random Forest
"""
    messagebox.showinfo("Model Comparison", text)

def predict():
    try:
        values = [
            float(e1.get()), float(e2.get()), float(e3.get()), float(e4.get()),
            float(e5.get()), float(e6.get()), float(e7.get()), float(e8.get())
        ]
        data = np.array(values).reshape(1,-1)

        result = rf.predict(data)
        proba = rf.predict_proba(data)[0]

        diabetic_prob = round(proba[1]*100,2)
        healthy_prob = round(proba[0]*100,2)

        if result[0] == 1:
            messagebox.showwarning(
                "Prediction",
                f"⚠ Patient is Diabetic\n\nConfidence: {diabetic_prob}%\n\n"
                "⚠ False Positive Risk:\n"
                "Healthy person may be classified as diabetic.\n"
                "Doctor verification recommended."
            )
        else:
            messagebox.showinfo(
                "Prediction",
                f"Patient is Not Diabetic\n\nConfidence: {healthy_prob}%\n\n"
                "⚠ False Negative Risk:\n"
                "Diabetic patient may be classified as healthy.\n"
                "Medical test strongly advised."
            )

    except:
        messagebox.showerror("Error","Enter valid numbers")

def generate_report_text(values, prediction, confidence, name, pid, gender):
    preg, glucose, bp, skin, insulin, bmi, pedigree, age = values

    report = []
    report.append("Doctor Prescription Report")
    report.append("=" * 45)
    report.append(f"Patient Name : {name}")
    report.append(f"Patient ID   : {pid}")
    report.append(f"Gender       : {gender}")
    report.append(f"Date         : {datetime.now().strftime('%d-%m-%Y %H:%M')}")
    report.append("\nDiagnosis Summary")
    report.append("-" * 45)
    report.append(f"Prediction : {'Diabetic' if prediction==1 else 'Not Diabetic'}")
    report.append(f"Confidence : {confidence}%\n")

    report.append("Risk Factors & Observations:\n")

    if glucose > 140:
        report.append("• High Blood Sugar detected")
        report.append("  → Reduce sugar intake & consult a doctor")
    elif glucose > 100:
        report.append("• Borderline Blood Sugar")
        report.append("  → Monitor sugar levels regularly")
    elif glucose < 77:
        report.append("• Low Blood Sugar")
        report.append("  → Increase slightly the intake of sugar")
    else:
        report.append("• Blood Sugar in normal range")

    if insulin > 25:
        report.append("• High Insulin Level (Possible insulin resistance)")
        report.append("  → Exercise regularly, avoid junk food")
    elif insulin < 2.5:
        report.append("• Low Insulin Level")
        report.append("  → Doctor consultation advised")

    if bmi >= 30:
        report.append("• Obese (High Risk)")
        report.append("  → Weight reduction, Avoid food containing fat, Daily Exercise")
    elif bmi >= 25:
        report.append("• Overweight")
        report.append("  → Control calories, light exercise")
    elif bmi < 18.5:
        report.append("• Underweight")
        report.append("  → Increase calories,protein and a bit of fat intake")
    else:
        report.append("• BMI in healthy range")

    if bp > 120:
        report.append("• High Blood Pressure")
        report.append("  → Reduce salt intake & manage stress")
    
    if age >= 45:
        report.append("• Age-based risk factor present")
        report.append("  → Regular diabetes screening recommended")

    report.append("\nGENERAL PRECAUTIONS:")
    report.append("• Exercise 30 minutes daily")
    report.append("• Avoid consumption of sugar")
    report.append("• Drink enough water")
    report.append("• Improve your sleep cycles")
    report.append("• Follow prescribed diet")

    report.append("\nDisclaimer: This is an AI-assisted report. Consult a certified doctor for final diagnosis.")

    return "\n".join(report)


def generate_word_report():
    try:
        name = name_entry.get()
        pid = pid_entry.get()
        gender = gender_var.get()

        if name.strip() == "" or pid.strip() == "":
            messagebox.showerror("Error", "Enter Patient Name and ID")
            return

        values = [
            float(e1.get()), float(e2.get()), float(e3.get()), float(e4.get()),
            float(e5.get()), float(e6.get()), float(e7.get()), float(e8.get())
        ]

        data = np.array(values).reshape(1, -1)
        result = rf.predict(data)
        proba = rf.predict_proba(data)[0]
        confidence = round(proba[result[0]] * 100, 2)

        report_text = generate_report_text(values, result[0], confidence, name, pid, gender)

        doc = Document()
        doc.add_heading("Diabetes Prescription Report", level=1)

        for line in report_text.split("\n"):
            doc.add_paragraph(line)

        filename = f"Diabetes_Report_{pid}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"
        doc.save(filename)

        messagebox.showinfo("Report Generated", f"Word report saved as:\n{filename}")

    except:
        messagebox.showerror("Error", "Please enter valid inputs in all fields")

root = tk.Tk()
root.title("Diabetes Prediction System")
root.geometry("720x1200")
root.config(bg="#e6f2ff")

tk.Label(root,text="Diabetes Prediction Using ML",font=("Arial",18,"bold"),bg="#e6f2ff").pack(pady=10)

# Buttons
tk.Button(root,text="KNN Accuracy",command=show_knn,width=20,bg="lightblue").pack(pady=5)
tk.Button(root,text="Logistic Regression Accuracy",command=show_lr,width=20,bg="lightgreen").pack(pady=5)
tk.Button(root,text="Decision Tree Accuracy",command=show_dt,width=20,bg="lightyellow").pack(pady=5)
tk.Button(root,text="Random Forest Accuracy",command=show_rf,width=20,bg="orange").pack(pady=5)
tk.Checkbutton(root,text="select best model",command=compare,width=20,bg="violet").pack(pady=10)
tk.Button(root,text="RF Confusion Matrix",command=show_rf_cm,width=20,bg="pink").pack(pady=5)

# Patient Info
tk.Label(root, text="Patient Details", font=("Arial",14,"bold"), bg="#e6f2ff").pack(pady=5)

tk.Label(root, text="Patient Name", bg="#e6f2ff").pack()
name_entry = tk.Entry(root)
name_entry.pack()

tk.Label(root, text="Patient ID", bg="#e6f2ff").pack()
pid_entry = tk.Entry(root)
pid_entry.pack()

tk.Label(root, text="Gender", bg="#e6f2ff").pack()

gender_var = tk.StringVar(value="Female")

def on_gender_change():
    if gender_var.get() == "Male":
        e1.delete(0, tk.END)
        e1.insert(0, "0")
        e1.config(state="disabled")
    else:
        e1.config(state="normal")

tk.Radiobutton(root, text="Female", variable=gender_var, value="Female", 
               bg="#e6f2ff", command=on_gender_change).pack()
tk.Radiobutton(root, text="Male", variable=gender_var, value="Male", 
               bg="#e6f2ff", command=on_gender_change).pack()

# Input Fields (2-column grid layout)
labels = ["Pregnancies", "Glucose(mg/dL)", "Blood Pressure(mmHg)", "Skin Thicknes(mm)",
          "Insulin(μIU/mL)", "BMI(w/h^2)", "Pedigree", "Age"]

entries = []

form_frame = tk.Frame(root, bg="#e6f2ff")
form_frame.pack(pady=10)

for i, label in enumerate(labels):
    row = i // 2          
    col = (i % 2) * 2   

    tk.Label(form_frame, text=label, bg="#e6f2ff", anchor="w", width=18)\
        .grid(row=row, column=col, padx=10, pady=6, sticky="w")

    e = tk.Entry(form_frame, width=22)
    e.grid(row=row, column=col + 1, padx=10, pady=6)
    entries.append(e)

e1, e2, e3, e4, e5, e6, e7, e8 = entries

tk.Button(root, text="How to Get These Values?", command=show_help).pack(pady=5)
action_frame=tk.Frame(root,bg="#e6f2ff")
action_frame.pack(pady=10)
tk.Button(action_frame,text="Predict Diabetes",command=predict,
          bg="green",fg="black",font=("Arial",12)).grid(row=0,column=0,padx=10)
tk.Button(action_frame, text="Reset", command=reset_form,
          bg="#c0392b",fg="black",font=("Arial",11,"bold")).grid(row=0,column=1,padx=10)
for i in range(2):
    action_frame.grid_columnconfigure(i,weight=1)
tk.Button(root, text="Generate Doctor Report (Word)", 
          command=generate_word_report, 
          bg="#2e86c1", fg="black", font=("Arial",11,"bold")).pack(pady=10)

on_gender_change()
root.mainloop()
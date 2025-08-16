import tkinter as tk
from tkinter import filedialog, Text, Scrollbar, messagebox
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import LabelEncoder, normalize
from sklearn.metrics import mean_squared_error
from sklearn.tree import DecisionTreeRegressor


# Main Window
main = tk.Tk()
main.title("🌾 Crop Yield & Field Prediction 🌱")
main.geometry("1100x700")
main.config(bg="#e0f7fa")

global filename, dataset, model, X_train, X_test, y_train, y_test, X, Y, le


# ------------------ Functions ------------------
def upload():
    global filename, dataset
    text_area.delete('1.0', tk.END)
    filename = filedialog.askopenfilename(initialdir="Dataset")
    path_label.config(text=filename)
    dataset = pd.read_csv(filename)
    dataset.fillna(0, inplace=True)
    dataset['Production'] = dataset['Production'].astype(np.int64)
    text_area.insert(tk.END, "✅ Dataset Loaded Successfully!\n\n")
    text_area.insert(tk.END, str(dataset.head()) + "\n")


def processDataset():
    global le, dataset, X_train, X_test, y_train, y_test, X, Y
    text_area.delete('1.0', tk.END)

    le = LabelEncoder()
    dataset['State_Name'] = pd.Series(le.fit_transform(dataset['State_Name']))
    dataset['District_Name'] = pd.Series(le.fit_transform(dataset['District_Name']))
    dataset['Season'] = pd.Series(le.fit_transform(dataset['Season']))
    dataset['Crop'] = pd.Series(le.fit_transform(dataset['Crop']))

    text_area.insert(tk.END, "🔄 Preprocessing Done!\n\n")
    text_area.insert(tk.END, str(dataset.head()) + "\n")

    datasets = dataset.values
    cols = datasets.shape[1] - 1
    X, Y = datasets[:, 0:cols], datasets[:, cols]
    Y = Y.astype('uint8')
    X = normalize(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=0.2, random_state=0
    )
    text_area.insert(tk.END, f"\n📊 Records: {len(X)}\n")
    text_area.insert(tk.END, f"🟢 Train: {X_train.shape[0]} | 🔵 Test: {X_test.shape[0]}\n")


def trainModel():
    global model, X_train, X_test, y_train, y_test, X, Y
    text_area.delete('1.0', tk.END)

    model = DecisionTreeRegressor(
        max_depth=100, random_state=0, max_leaf_nodes=20, max_features=5, splitter="random"
    )
    model.fit(X, Y)

    predict = model.predict(X_test)
    mse = mean_squared_error(predict, y_test)
    rmse = np.sqrt(mse) / 1000

    text_area.insert(tk.END, "✅ Model Training Completed!\n\n")
    text_area.insert(tk.END, f"📉 RMSE Error Rate: {rmse:.4f}\n")


def cropYieldPredict():
    global model, le
    text_area.delete('1.0', tk.END)

    testname = filedialog.askopenfilename(initialdir="Dataset")
    test = pd.read_csv(testname)
    test.fillna(0, inplace=True)

    test['State_Name'] = pd.Series(le.fit_transform(test['State_Name']))
    test['District_Name'] = pd.Series(le.fit_transform(test['District_Name']))
    test['Season'] = pd.Series(le.fit_transform(test['Season']))
    test['Crop'] = pd.Series(le.fit_transform(test['Crop']))

    test = test.values
    test = normalize(test)

    predict = model.predict(test)
    text_area.insert(tk.END, "🌱 Prediction Results:\n\n")
    for i in range(len(predict)):
        production = predict[i] * 100
        crop_yield = (production / 10000) / 10
        text_area.insert(tk.END, f"🔹 Record {i+1}: Production = {production:.2f} KGs | Yield = {crop_yield:.2f} KGs/acre\n")


def close():
    main.destroy()


# ------------------ UI Design ------------------

# Title Banner
title = tk.Label(
    main,
    text="🌾 Crop Yield & Field Prediction using ML 🌱",
    font=("Arial", 22, "bold"),
    bg="#00796b",
    fg="white",
    pady=15
)
title.pack(fill=tk.X)

# Frame for Buttons
button_frame = tk.Frame(main, bg="#b2dfdb", padx=20, pady=20)
button_frame.pack(side=tk.LEFT, fill=tk.Y)

btn_style = {
    "font": ("Arial", 12, "bold"),
    "bg": "#004d40",
    "fg": "white",
    "activebackground": "#26a69a",
    "activeforeground": "white",
    "width": 25,
    "height": 2,
    "relief": tk.RAISED,
    "bd": 3
}

upload_btn = tk.Button(button_frame, text="📂 Upload Dataset", command=upload, **btn_style)
upload_btn.pack(pady=10)

process_btn = tk.Button(button_frame, text="🔄 Preprocess Dataset", command=processDataset, **btn_style)
process_btn.pack(pady=10)

train_btn = tk.Button(button_frame, text="🤖 Train Model", command=trainModel, **btn_style)
train_btn.pack(pady=10)

predict_btn = tk.Button(button_frame, text="📊 Upload Test Data & Predict", command=cropYieldPredict, **btn_style)
predict_btn.pack(pady=10)

close_btn = tk.Button(button_frame, text="❌ Close", command=close, **btn_style)
close_btn.pack(pady=10)

# Output Area
output_frame = tk.Frame(main, bg="#e0f7fa")
output_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

path_label = tk.Label(output_frame, text="", bg="#80cbc4", fg="black", font=("Arial", 12, "italic"))
path_label.pack(fill=tk.X, pady=5)

text_area = Text(output_frame, height=30, width=70, font=("Courier New", 12), bg="#f1f8e9", fg="black", wrap=tk.WORD)
scroll = Scrollbar(output_frame, command=text_area.yview)
text_area.configure(yscrollcommand=scroll.set)
scroll.pack(side=tk.RIGHT, fill=tk.Y)
text_area.pack(fill=tk.BOTH, expand=True)

main.mainloop()

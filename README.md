# 🤖 ML Auto App

---

## 🧩 Overview

**ML Auto App** is a web-based machine learning automation platform built with **Streamlit** and **PyCaret**.
It enables users to perform **regression** and **classification** tasks seamlessly — from data upload and preprocessing to model training, visualization, and predictions — all through an intuitive, no-code interface.

Ideal for students, beginners, and data professionals who want to quickly build ML prototypes without writing complex code.

---

## ✨ Key Features

* 📂 **Data Upload & Setup** – Upload CSV/XLSX datasets and choose your target column.
* ⚙️ **Automated ML Workflow** – PyCaret auto-detects the task (regression/classification) and compares models.
* 📊 **Visual Analytics** – View residual plots, ROC curves, and feature importance graphs.
* 🧠 **Prediction & Export** – Generate predictions on new data and export results or models.
* 💡 **Streamlined Navigation** – A four-step guided sidebar workflow: Upload → Train → Visualize → Predict.
* 🌐 **Lightweight Interface** – Simple, responsive, and perfect for any system.

---

## 📂 Project Structure

```
ML-Auto-App/
├── main.py                  # Streamlit entry point
├── requirements.txt         # Project dependencies
├── README.md                # Project documentation
└── pages/
    ├── __init__.py
    ├── upload_setup.py      # Step 1: Upload & setup
    ├── preprocess_train.py  # Step 2: Preprocessing & training
    ├── visualize_results.py # Step 3: Model visualization
    └── predict_export.py    # Step 4: Predictions & export
```

🖥️ **Run the App**

```bash
streamlit run main.py
```

---

## ⚙️ Installation

1. **Clone the Repository**

   ```bash
   git clone https://github.com/Adarsh152004/ML-Automation.git
   cd ML-Auto-App
   ```

2. **Create a Virtual Environment**

   ```bash
   python -m venv venv
   source venv/bin/activate     # On Windows: venv\Scripts\activate
   ```

3. **Install Dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the App**

   ```bash
   streamlit run main.py
   ```

   Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🚀 Usage Guide

1. **Upload & Setup**

   * Upload a dataset (CSV/XLSX).
   * Select the target variable for prediction.
   * The app automatically determines if it’s a regression or classification task.

2. **Preprocess & Train**

   * Handles missing values, encodes categorical features, and scales numeric columns.
   * Compares top ML models and displays performance metrics.

3. **Visualize Results**

   * Analyze model performance through plots like ROC curves and residual plots.
   * Explore data relationships and variable importance.

4. **Predict & Export**

   * Upload new datasets for prediction.
   * Export trained models (`.pkl`) and predicted results (`.csv`).

---

## 🧩 Dependencies

Main libraries:

* `streamlit`
* `pycaret`
* `pandas`
* `matplotlib`
* `seaborn`
* `openpyxl`

---

## 🛠 Troubleshooting

* **PyCaret Errors:** Install full version

  ```bash
  pip install pycaret[full]
  ```
* **Large Files:** Adjust upload limits in `.streamlit/config.toml`.
* **Excel Issues:** Ensure `openpyxl` is installed.

---

## 🤝 Contributing

1. Fork this repository
2. Create your feature branch
3. Commit changes and open a pull request

Feedback, bug reports, and ideas are always welcome!

---

> 💡 *Built with ❤️ by [Adarsh Pathak](https://github.com/Adarsh152004)*
> Powered by **Streamlit** & **PyCaret**

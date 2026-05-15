# UniQuery Priority Predictor 🎓

An AI-powered university help-desk query classification system built using **Machine Learning** and **Streamlit**. This project predicts the priority level (**High, Medium, Low**) of student support queries based on the query text, department, and deadline urgency.

---

## 🚀 Features

- 🎯 Predicts query priority using a trained **Support Vector Classifier (SVC)**
- 🏫 Supports multiple university departments
- ⚡ Real-time prediction with confidence score
- 📊 Interactive analytics dashboard using Plotly
- 🌌 Futuristic bioluminescent UI design
- 📈 Prediction history tracking
- 🔍 Urgency keyword detection
- 🎨 Fully responsive Streamlit interface

---

## 🧠 Machine Learning Model

The project uses a **Support Vector Machine (SVM)** classifier with:

- **Kernel:** RBF (Radial Basis Function)
- **C Value:** 10
- **Gamma:** 0.1
- **Classification Type:** One-vs-Rest (OVR)

### Priority Classes
- 🔴 High
- 🟡 Medium
- 🟢 Low

---

## 🏢 Supported Departments

- Academic Office
- Administration
- Examination Cell
- Finance Office
- Hostel Office
- IT Support
- Library

---

## 🛠️ Technologies Used

- Python
- Streamlit
- Scikit-learn
- Pandas
- NumPy
- Plotly
- Joblib

---

## 📂 Project Structure

```bash
UniQuery-Priority-Predictor/
│
├── app.py
├── best_model__1_.pkl
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/UniQuery-Priority-Predictor.git
cd UniQuery-Priority-Predictor
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install streamlit scikit-learn joblib plotly pandas numpy
```

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

---

## 📋 Example Query

### Input:
- **Query:** "My exam form was not submitted and tomorrow is the last date."
- **Department:** Examination Cell
- **Days to Deadline:** 1

### Output:
- **Priority:** High
- **Confidence Score:** 96%

---

## 📊 Dashboard Features

- Prediction Confidence Gauge
- Priority Distribution Charts
- Prediction History
- Accuracy Meter
- Department Analytics

---

## 🔥 Urgency Detection

The model identifies urgent keywords like:

```python
urgent, asap, deadline, failed, error, blocked, emergency
```

These keywords help improve priority prediction accuracy.

---

## 🎨 UI Highlights

- Futuristic cyberpunk-inspired interface
- Animated glowing effects
- Responsive dashboard
- Interactive visualizations
- Neon bioluminescent theme

---

## 📈 Model Accuracy

✅ Achieved approximately **98.9% accuracy** on test data.

---

## 💡 Future Improvements

- NLP-based text embeddings
- Database integration
- Admin panel for query management
- Email/SMS notifications
- Multi-language support
- Deep Learning implementation

---

## 👨‍💻 Author

Developed by **Adarsh Paul**

---

## 📜 License

This project is licensed under the MIT License.

---

## ⭐ Support

If you like this project, give it a ⭐ on GitHub and share it with others!
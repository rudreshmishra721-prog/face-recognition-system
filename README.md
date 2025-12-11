# **Real-Time Face Recognition System (Python + OpenCV)**  

A lightweight real-time face detection and recognition system built using Python and OpenCV.  
It demonstrates the full workflow: **dataset capture → model training (LBPH) → live recognition with stability filtering**.

---

## ⭐ **Features**
- Real-time face detection using **Haar Cascade**
- Face recognition using **LBPH (Local Binary Patterns Histogram)**
- Webcam-based dataset creation
- Training pipeline that generates a local `trainer.yml`
- Multi-frame confidence averaging for more stable predictions
- Clean structure and easy-to-run scripts

---

## 🚀 **How to Run**

### **1. Install dependencies**
```bash
pip install -r requirements.txt
```

### **2. Capture your dataset**
```bash
python capture_dataset.py
```

### **3. Train the model**
```bash
python train_model.py
```

### **4. Run real-time face recognition**
```bash
python recognize.py
```

---

## ⚠️ **Important Notes**
- `dataset/` and `trainer.yml` are **ignored** for privacy and security.  
- These files must be generated locally before running the system.  

---

## 📌 **Project Structure**
```
.
├── capture_dataset.py
├── train_model.py
├── recognize.py
├── haarcascade_frontalface_default.xml
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 📉 **Limitations**
- Haar Cascade works best on frontal faces only  
- LBPH may struggle with low lighting or very similar faces  
- Not suitable for production usage without upgrading to deep learning models  

---

## 🔮 **Future Improvements**
- Replace LBPH with **FaceNet / ArcFace / DeepFace**
- Use a stronger detector (SSD, MTCNN, RetinaFace)
- Add attendance logging with CSV/Excel export
- Build a simple **web dashboard** (Flask / FastAPI / Next.js)
- Integrate with Firebase or a database
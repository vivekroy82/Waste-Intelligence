♻️ Waste Intelligence

AI-Based Waste Classification and Multi-Object Detection

Waste Intelligence is an AI-powered waste identification application that combines deep learning and computer vision to classify waste images and detect multiple waste objects through an interactive Streamlit dashboard.

🚀 Features

* Waste Classification: Classifies uploaded waste images into six categories using MobileNetV2.
* Object Detection: Detects and localizes multiple waste objects using YOLO11n.
* Interactive Dashboard: Provides a user-friendly interface built with Streamlit.
* Prediction Results: Displays predicted categories, confidence scores, and detection bounding boxes.
* Waste Insights: Provides basic waste analytics and handling recommendations.

🧠 Models and Datasets

Model	Dataset	Task
MobileNetV2	TrashNet	Image Classification
YOLO11n	TACO	Multi-Object Detection

Waste Classification Categories

* Cardboard
* Glass
* Metal
* Paper
* Plastic
* Trash

Model Evaluation

The YOLO11n experiments were evaluated using precision, recall, mAP50, and mAP50–95.

Best-performing configuration:

* Image size: 1024 × 1024
* Precision: 31.35%
* Recall: 28.18%
* mAP50: 20.95%
* mAP50–95: 17.14%

These results represent an experimental model and are not intended for production-level deployment.

🛠️ Tech Stack

* Python
* PyTorch
* Torchvision
* YOLO11n
* OpenCV
* Streamlit
* Pandas
* NumPy
* Matplotlib
* Scikit-learn

📂 Project Structure

Waste-Intelligence/
│
├── app/
│   ├── main.py
│   └── classifier.py
│
├── src/
│   ├── train_classifier.py
│   ├── train_taco_yolo.py
│   ├── predict_taco_yolo.py
│   └── evaluate_taco_yolo.py
│
├── notebooks/
├── reports/
├── requirements.txt
├── .gitignore
└── README.md

The structure above represents the intended repository organization.

⚙️ Installation and Setup

1. Clone the repository:

git clone https://github.com/YOUR-USERNAME/Waste-Intelligence.git
cd Waste-Intelligence

2. Create a virtual environment:

python -m venv venv

3. Activate the environment:

Mac/Linux:

source venv/bin/activate

4. Install dependencies:

pip install -r requirements.txt

5. Run the application:

python -m streamlit run app/main.py

🔮 Future Scope

* Real-time camera-based waste detection.
* Improved model performance and dataset balancing.
* Geographic waste hotspot mapping.
* Integration with smart waste management systems.

👨‍💻 Author

Developed as part of an industrial internship project in Machine Learning and Model Development.

Technologies: Python | PyTorch | MobileNetV2 | YOLO11n | Streamlit
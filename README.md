# 🎗️ Breast Cancer Prediction with Neural Networks (Keras)

This project uses a **Neural Network built with TensorFlow/Keras** to classify whether a tumor is **malignant** or **benign** based on the Breast Cancer Wisconsin dataset.

---

## 📂 Project Structure

├── breast_cancer_nn.py # Main script (preprocessing, training, evaluation, prediction)
├── requirements.txt # Dependencies
└── README.md # Project documentation

> ⚠️ Note: The dataset is loaded directly from `sklearn.datasets.load_breast_cancer()`, so no separate dataset file is required.

---

## ⚙️ Requirements

Install dependencies using:

```bash
pip install -r requirements.txt

🚀 How to Run

Clone the repository:

git clone https://github.com/omarfoud/breast-cancer-prediction-nn.git

cd breast-cancer-prediction-nn

Run the script:

python breast_cancer_nn.py

Outputs:

Console prints:

Dataset shape

Final accuracy on test set

Prediction result for sample input (Benign or Malignant)

Visualizations:

Training vs validation accuracy curve

Training vs validation loss curve

🔬 Approach

Dataset:

Loaded using sklearn.datasets.load_breast_cancer()

30 numerical features per sample

Preprocessing:

Train-test split (80/20)

Standardized features with StandardScaler

Model Architecture:

Input Layer: Flatten

Hidden Layer: Dense(20, ReLU)

Output Layer: Dense(2, Sigmoid)

Training:

Optimizer: Adam

Loss: Sparse Categorical Crossentropy

Epochs: 10

Evaluation:

Accuracy on test set

Accuracy and loss curves

Prediction:

Accepts new input data and predicts tumor type

📊 Example Output

Final Test Accuracy: 96.49%

Prediction for Input Data: Malignant

📸 Example Visuals

Accuracy Plot:
Shows training and validation accuracy across epochs

Loss Plot:
Shows training and validation loss convergence

🤝 Contribution

Contributions are welcome! Open an issue or submit a pull request to improve the project.
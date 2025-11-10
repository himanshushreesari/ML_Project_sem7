# NLP Text Classification: Recipe & Cuisine Categorization

A comprehensive comparison of classical machine learning and deep learning approaches for multi-class text classification.

## 📋 Project Overview

This project implements and compares three different text classification models across two datasets:
- **Recipe Categories** (10 classes, 17,979 samples)
- **Cuisines** (10 classes, 4,137 samples)

### Models Implemented
1. **Logistic Regression** (TF-IDF features) - Baseline
2. **Linear SVM** (TF-IDF features) - Classical ML
3. **BiLSTM + GloVe** - Deep Learning

## 🎯 Key Results

| Model | Recipe F1 | Cuisine F1 | Avg Time | Winner |
|-------|-----------|------------|----------|--------|
| **Logistic Regression** | **0.7022** | **0.6944** | 28s | 🏆 |
| Linear SVM | 0.6983 | 0.6868 | 6s | ⚡ Fastest |
| BiLSTM + GloVe | 0.6905 | 0.3203 | 1789s | ❌ Slowest |

**Winner: Logistic Regression** - Best balance of accuracy, speed, and interpretability.

## 🚀 Quick Start

### Prerequisites
```bash
Python 3.8+
Jupyter Notebook
GPU recommended (optional, for BiLSTM)
```

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd ML_Project_Himanshu
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download NLTK data:
```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt')
```

### Running the Project

#### Option 1: Jupyter Notebook (Recommended)
```bash
jupyter notebook main.ipynb
```
- Run cells sequentially from top to bottom
- Each stage is clearly marked with markdown headers
- GPU will be automatically detected and used if available

#### Option 2: Kaggle (Original Environment)
1. Upload `main.ipynb` to Kaggle
2. Enable GPU accelerator (Settings → Accelerator → GPU T4 x2)
3. Add datasets:
   - Recipe CSV: Search "recipes 64k" on Kaggle Datasets
   - Cuisine CSV: Search "indian cuisines" on Kaggle Datasets
4. Run all cells

## 📊 Project Structure

```
ML_Project/
│
├── main.ipynb              # Main notebook with all stages
├── README.md               # This file
├── requirements.txt        # Python dependencies
├── AGENTS.md              # Project guidelines and instructions
│
└── (Auto-generated during execution)
    ├── glove/             # GloVe embeddings (downloaded)
    └── outputs/           # Generated visualizations
```

## 📖 Notebook Structure

The notebook is organized into 7 stages:

### **Stage 1: Data Preparation & EDA**
- Load and explore datasets
- Filter top 10 classes
- Visualize class distributions, text lengths, word frequencies
- Create train/val/test splits (70/15/15)

### **Stage 2: Text Preprocessing**
- Implement TextPreprocessor class
- Clean and tokenize text
- Create TF-IDF features (max 5000 features, unigrams + bigrams)

### **Stage 3: Baseline Model (Logistic Regression)**
- Train with GridSearchCV (5-fold CV)
- Hyperparameter tuning (C, penalty, solver)
- Generate confusion matrices and classification reports

### **Stage 4: Classical Model (Linear SVM)**
- Train LinearSVC with GridSearchCV
- Compare with Logistic Regression
- Performance vs speed trade-off analysis

### **Stage 5: Deep Learning (BiLSTM + GloVe)**
- Download GloVe 100d embeddings (400K words)
- Build BiLSTM architecture
- Train with early stopping
- Compare classical vs deep learning

### **Stage 6: Error Analysis**
- Confusion matrices for all models
- Per-class F1-score comparison
- Identify difficult classes
- Analyze failure modes
- **Additional visualizations:**
  - Performance radar charts
  - Efficiency scatter plots
  - Performance heatmaps
  - Class-wise F1 comparisons
  - BiLSTM training curves
  - Visual summary tables
  - Class difficulty rankings
  - Model agreement analysis

### **Stage 7: Final Conclusions**
- Comprehensive performance summary
- Practical recommendations
- Lessons learned
- Future improvements

## 🔍 Key Findings

### 1. Classical Models Win
- **Logistic Regression** achieved best F1-scores (0.70 and 0.69)
- 280x faster than BiLSTM
- More robust to class imbalance
- Works well with limited data

### 2. Deep Learning Struggled
- BiLSTM failed catastrophically on small dataset (F1=0.32)
- Required much more data than available
- 60 minutes training time vs 13 seconds for SVM
- No accuracy gains to justify complexity

### 3. Data Size Matters
- **Small data (<5K samples):** Use classical ML
- **Medium data (5-50K):** Classical ML still competitive
- **Large data (>50K per class):** Deep learning shines

### 4. Feature Engineering > Model Complexity
- TF-IDF captured task-relevant features effectively
- Domain-specific vocabulary more important than general embeddings

### 5. Visualizations Reveal Key Insights
- Radar charts show BiLSTM's poor speed-performance trade-off
- Scatter plots prove classical models are 100-300x faster with similar accuracy
- Class difficulty rankings identify "Healthy Recipes" and "Tamil Nadu" as hardest
- Model agreement analysis (88% LR-SVM) suggests strong ensemble potential

## 📈 Visualizations

The notebook generates **23+ comprehensive visualizations** including:

### Core Analysis Visualizations
- Class distribution bar charts
- Text length histograms and boxplots
- Word frequency distributions
- Word clouds per class
- Top N-grams analysis

### Model Performance Visualizations
- **Confusion matrices** (all 3 models × 2 datasets = 6 heatmaps)
- **Training/validation curves** (BiLSTM loss & accuracy over epochs)
- **Model comparison bar charts** (side-by-side metric comparisons)
- **Per-class F1-score comparisons** (grouped bar charts)

### Advanced Error Analysis Visualizations
1. **Performance Radar Charts** - Multi-dimensional comparison of all models across 5 metrics (accuracy, precision, recall, F1, speed)
2. **Efficiency Scatter Plot** - Accuracy vs training time on log scale, revealing speed-performance trade-offs
3. **Performance Heatmaps** - Color-coded metric matrices showing BiLSTM's dramatic failure on small dataset
4. **Class-wise F1 Comparison** - Grouped bar charts showing all 3 models' performance on each of the 10 classes
5. **BiLSTM Training Curves** - 4-panel visualization of accuracy/loss evolution for both datasets
6. **Visual Summary Table** - Color-coded comprehensive performance table (green=best, yellow=good, red=poor)
7. **Class Difficulty Rankings** - Horizontal bar charts identifying hardest and easiest classes to classify
8. **Model Agreement Analysis** - Prediction agreement percentages between model pairs + correct/incorrect pie charts

## 🛠️ Technical Details

### Preprocessing
- Lowercasing
- Stopword removal (NLTK)
- Lemmatization (WordNet)
- TF-IDF vectorization (5000 features)

### Hyperparameters (Best)
**Logistic Regression:**
- C=1.0, penalty='l2', solver='lbfgs'

**Linear SVM:**
- C=0.1 (Dataset 1), C=1.0 (Dataset 2)
- max_iter=2000

**BiLSTM:**
- Embedding: GloVe 100d (frozen)
- LSTM units: 128 (bidirectional)
- Dropout: 0.5
- Learning rate: 0.001
- Batch size: 64

### Evaluation Metrics
- Accuracy
- Precision (macro)
- Recall (macro)
- F1-Score (macro)
- Confusion matrices
- Training time

## 💻 Hardware Requirements

### Minimum
- CPU: 4 cores
- RAM: 8 GB
- Storage: 5 GB
- Time: ~1 hour (without BiLSTM)

### Recommended
- GPU: Tesla T4 or better
- RAM: 16 GB
- Storage: 10 GB
- Time: ~2 hours (with BiLSTM)

### Kaggle (Used for this project)
- 2x Tesla T4 GPUs
- 30 GB RAM
- 73 GB Disk

## 📚 Dependencies

Main libraries:
- **Data:** pandas, numpy
- **ML:** scikit-learn
- **DL:** tensorflow, keras
- **NLP:** nltk
- **Viz:** matplotlib, seaborn

See `requirements.txt` for complete list.

## 🎓 Learning Outcomes

This project demonstrates:
1. Complete NLP pipeline implementation
2. Multiple model comparison methodology
3. Hyperparameter tuning strategies
4. Proper train/val/test splitting
5. Handling class imbalance
6. Model evaluation and error analysis
7. When to use (and avoid) deep learning

## 🤝 Contributing

Suggestions for improvements:
1. Add more datasets
2. Try ensemble methods
3. Implement BERT/DistilBERT
4. Add feature importance analysis
5. Create Streamlit demo app

## 📝 License

This project is for educational purposes.

## 👤 Author

**Himanshu**
- Project completed: November 2025
- Environment: Kaggle Notebooks

## 🙏 Acknowledgments

- Kaggle for datasets and compute resources
- Stanford NLP for GloVe embeddings
- scikit-learn and TensorFlow teams

---

**For detailed results and analysis, please refer to the Jupyter notebook: `main.ipynb`**

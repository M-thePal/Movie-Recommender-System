# 🎬 Movie Recommender System

This project implements several recommender system methods on [Kaggle’s "The Movies Dataset"](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset).  
The goal is to explore, implement, and evaluate **Content-Based Filtering (CB)**, **Collaborative Filtering (CF)**, and a **Hybrid Recommender** that combines both approaches.  

**NOTE: The dataset and pre-trained models are not included. Please follow the instructions below to train the models.**
---

## 📌 Features
- **Data Understanding**
- **Data Preprocessing**
- **Exploratory Data Analysis**
- **Content-Based Recommender**
- **Collaborative Filtering Recommender**
- **Hybrid Recommender**
- **Evaluation & Visualization**
- **Deployment**

---
## 📂 Project Structure
```bash
movies-recommender/
├── app/
│   ├── app.py                     # Streamlit application
│   └── light_cb_recommender.py    # Deployed recommender
│
├── data/
│   ├── raw/                       # Original Kaggle dataset
│   ├── processed/                 # Clean data for CB modeling
│   └── splits/                    # Time-aware train-test splits
│
├── models/
│   ├── cb-recommender/            # Content-based model artifacts
│   ├── cf-recommender/            # Collaborative filtering artifacts
│   └── light-cb-recommender/      # Lighter CB model artifacts
│
├── report/
│   ├── Report.pdf                 # Final report
│   ├── baselines/                 # Global popularity baseline results
│   ├── eda/                       # EDA figures
│   ├── figures/                   # Evaluation & comparison figures
│   └── metrics/                   # Evaluation metrics
│
├── src/
│   ├── notebooks/
│   │   └── Data Understanding and Insights.ipynb
│   ├── prepare_cb_data.py
│   ├── eda.py
│   ├── baselines.py
│   ├── cb_recommender.py
│   ├── light_cb_recommender.py
│   ├── cf_recommender.py
│   ├── hybrid_recommender.py
│   ├── split_timeaware.py
│   ├── evaluator.py
│   └── runner_eval.py
│
├── requirements.txt
│
└── README.md
```

---

## ⚙️ Setup

1. **Clone the repository**
2. **Install dependencies**
    ```bash
    pip install -r requirements.txt
   ```
3. **Download the dataset**

   Get the dataset from Kaggle: [The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset)

   Place the CSV files inside the `data/raw` folder.

---
## 🚀 Usage

1. **Data Understanding**

   Run the `Data Understanding and Insights.ipynb` notebook to become aware of the datasets used in this task, the associate problems with them and several methods to handle issues and clean and prepare the data.


2. **Data Preprocessing**

   Run the preprocessing pipeline to clean and prepare the data:
   ```bash
   python src/prepare_cb_data.py
   ```
   
   This will:
   * Parse JSON-like fields 
   * Extract year from `release_date`
   * Merge `credits` and `keywords` datasets with `movies_metadata`
   
   Then, run the time-aware data splitting script to create datasets for train and test:
   ```bash
   python src/split_timeaware.py
   ```

3. **Exploratory Data Analysis (EDA)**

   Run the `eda.py` script to better understand the dataset, trends and distributions:
   ```bash
   python src/eda.py
   ```
   This generates figures that will be stored in `report/eda/`.


4. **Train Models**
   
   The following models were implemented and then saved.

   **Content-Based Recommender**
      ```bash
      python src/light_cb_recommender.py
      ```
   
   This will:
   * Build a TF-IDF representation of movies
   * Save the model and indices to `models/light-cb-recommender`

   **Collaborative Filtering Recommender**
   ```bash
   python src/cf_recommender.py
   ```
   This will:
   * Construct an item-item similarity matrix from ratings
   * Save the results to `models/cf-recommender`

   **Hybrid Recommender**
   ```bash
   python src/hybrid_recommender.py
   ```
   
   This will:
   * Combine CB and CF with a weighted score
   * Default weight: α = 0.6 (tuned experimentally)


5. **Evaluation**
   
   For evaluating models, several metrics and visualizations were used. To get the results, run:
   ```bash
   python src/runner_eval.py
   ```
   
   The results and conclusions along with the figures and comparisons are available in the `Report.pdf` file.

6. **Deployment**

   The final Content-Based recommender was deployed using the **Streamlit** library. To run the app locally:
   ```bash
   cd app
   sreamlit run app.py
   ```
   
   This will run the streamlit application locally. This application was also deployed on the [Hugging Face](https://huggingface.co/spaces/mthepal/Movie-Recommender-System).
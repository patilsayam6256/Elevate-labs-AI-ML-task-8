# K-Means Clustering - Mall Customer Segmentation

## 📋 Project Overview

This project implements **K-Means clustering** for customer segmentation using the Mall Customers dataset. The goal is to identify distinct customer groups based on their age, annual income, and spending patterns.

**Course:** AI & ML Internship - Task 8  
**Objective:** Perform unsupervised learning with K-Means clustering

---

## 📊 Dataset

**Source:** Mall Customer Segmentation Dataset  
**Size:** 200 customers × 5 features  
**Features Used:**
- Age (years)
- Annual Income (k$)
- Spending Score (1-100)

---

## 🔍 Methodology

### 1. Data Preparation
- Loaded the CSV dataset
- Selected 3 numerical features for clustering
- Applied StandardScaler normalization (essential for K-Means)

### 2. Optimal K Selection
- **Elbow Method:** Tested K values from 2 to 10
- **Silhouette Score Analysis:** Evaluated cluster quality
- **Result:** K=5 selected as optimal

### 3. K-Means Clustering
- Algorithm: K-Means with k-means++ initialization
- Fitted the model on scaled data
- Assigned cluster labels to all customers

### 4. Evaluation & Visualization
- Silhouette Score: 0.4166 (moderate quality)
- PCA dimensionality reduction for 2D visualization
- Captured 77.57% of variance with 2 components

---

## 📈 Results

### Cluster Distribution
| Cluster | Count | Percentage | Profile |
|---------|-------|------------|---------|
| 0 | 20 | 10% | Senior Low Spenders |
| 1 | 54 | 27% | Young High Spenders |
| 2 | 40 | 20% | Rich High Spenders |
| 3 | 39 | 19.5% | Rich Low Spenders |
| 4 | 47 | 23.5% | Middle-aged Moderate Spenders |

### Key Findings

**Cluster 0: Senior Low Spenders**
- Age: 46.25 ± 11.58 years
- Income: 26.75 ± 7.31 k$
- Spending: 18.35 ± 11.94
- Silhouette Score: 0.3321

**Cluster 1: Young High Spenders**
- Age: 25.19 ± 5.51 years
- Income: 41.09 ± 16.82 k$
- Spending: 62.24 ± 16.60
- Silhouette Score: 0.3818

**Cluster 2: Rich High Spenders** ⭐
- Age: 32.88 ± 3.86 years
- Income: 86.10 ± 16.34 k$
- Spending: 81.53 ± 10.00
- Silhouette Score: 0.5362 (Best cluster)

**Cluster 3: Rich Low Spenders**
- Age: 39.87 ± 10.94 years
- Income: 86.10 ± 16.73 k$
- Spending: 19.36 ± 11.61
- Silhouette Score: 0.3048

**Cluster 4: Middle-aged Moderate Spenders**
- Age: 55.64 ± 8.91 years
- Income: 54.38 ± 8.82 k$
- Spending: 48.85 ± 6.30
- Silhouette Score: 0.4838

---

## 🛠️ Tools & Libraries

- **Python 3.x**
- **Pandas:** Data manipulation and analysis
- **NumPy:** Numerical computations
- **Scikit-learn:** Machine learning algorithms
- **Matplotlib & Seaborn:** Data visualization
- **Jupyter Notebook:** Interactive development

---

## 📁 Project Structure

```
k-means-clustering/
│
├── Mall_Customers.csv              # Original dataset
├── kmeans_clustering.py            # Main Python script
├── clustering_report.txt           # Detailed analysis report
├── clustered_customers.csv         # Results with cluster labels
├── elbow_method_chart.png          # Elbow method visualization
├── silhouette_score_chart.png      # Silhouette analysis
├── clusters_pca_visualization.png  # Cluster visualization
├── README.md                       # This file
└── interview_questions.md          # Answer to interview questions

```

---

## 🚀 How to Run

### Option 1: Using Python Script
```bash
python kmeans_clustering.py
```

### Option 2: Using Jupyter Notebook
```bash
jupyter notebook
# Then open and run the notebook cells
```

---

## 📊 Visualizations Generated

### 1. Elbow Method Chart
- Shows inertia vs. number of clusters
- Elbow point visible around K=5-6
- Helps determine optimal K

### 2. Silhouette Score Chart
- Silhouette score for each K value
- Highest at K=6 (0.4284)
- Selected K=5 for balance

### 3. Cluster Visualization (PCA 2D)
- Customers projected onto 2 principal components
- 5 distinct clusters color-coded
- Explains 77.57% of total variance

---

## 💡 Key Insights for Business

### Marketing Strategy
1. **Cluster 1 (Young High Spenders):** Target with trendy products
2. **Cluster 2 (Rich High Spenders):** Premium offerings (highest ROI)
3. **Cluster 3 (Rich Low Spenders):** Untapped market potential

### Customer Value
- Cluster 2 has highest revenue potential
- Cluster 1 shows strong growth potential
- Clusters 0, 3, 4 require targeted campaigns

### Segmentation Benefits
- Personalized marketing campaigns
- Optimized pricing strategies
- Improved customer retention
- Better resource allocation

---

## ❓ Interview Questions & Answers

### 1. How does K-Means clustering work?
K-Means iteratively:
- Assigns each point to nearest cluster center
- Updates cluster centers based on point assignments
- Repeats until convergence

### 2. What is the Elbow method?
- Plots inertia (sum of squared distances) vs. K
- Looks for "elbow point" where inertia decrease slows
- Helps select optimal number of clusters

### 3. What are the limitations of K-Means?
- Assumes spherical clusters
- Sensitive to initialization
- Requires predetermined K
- Struggles with varying cluster sizes
- Sensitive to outliers

### 4. How does initialization affect results?
- Different random initializations can lead to suboptimal solutions
- k-means++ initialization mitigates this
- Using n_init=10 helps find better solutions

### 5. What is inertia in K-Means?
- Sum of squared Euclidean distances from points to nearest cluster center
- Lower inertia = tighter, more compact clusters
- Always decreases with more clusters

### 6. What is Silhouette Score?
- Measures how similar points are to their own cluster vs. other clusters
- Range: -1 to 1 (higher is better)
- Good silhouette: points well-matched to their cluster
- Poor silhouette: points close to other clusters

### 7. How do you choose the right number of clusters?
Methods:
- Elbow Method (visual inspection)
- Silhouette Score (quantitative)
- Domain knowledge
- Business requirements
- Gap statistic

### 8. What's the difference between clustering and classification?
| Aspect | Clustering | Classification |
|--------|-----------|-----------------|
| Type | Unsupervised | Supervised |
| Labels | No labels needed | Labels required |
| Purpose | Discover patterns | Predict categories |
| Training | No training phase | Requires training |
| Examples | K-Means, DBSCAN | Logistic Regression, SVM |

---

## 📚 Learning Outcomes

Through this project, you'll learn:
- ✅ Unsupervised learning concepts
- ✅ K-Means algorithm implementation
- ✅ Elbow method for parameter selection
- ✅ Silhouette score evaluation
- ✅ Feature scaling importance
- ✅ Cluster interpretation
- ✅ Real-world segmentation applications

---

## 🔗 References

- [Scikit-learn K-Means Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)
- [Elbow Method Explanation](https://en.wikipedia.org/wiki/Elbow_method_(clustering))
- [Silhouette Analysis](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html)
- [K-Means Algorithm](https://en.wikipedia.org/wiki/K-means_clustering)

---

## 👤 Author
Data Science Lab - AI & ML Internship Program

## 📅 Date
November 2025

## 📝 License
MIT License

---

## ✅ Submission Checklist

- [x] K-Means clustering implemented
- [x] Elbow method analysis completed
- [x] Silhouette score evaluation done
- [x] Cluster visualization created
- [x] Results saved to CSV
- [x] Analysis report generated
- [x] Python code documented
- [x] README with explanations provided
- [x] Interview questions answered

---

## 📞 Support & Questions

For questions or issues:
1. Check the detailed report in `clustering_report.txt`
2. Review interview questions in `interview_questions.md`
3. Examine the Python script for implementation details

**Happy Learning! 🎓**

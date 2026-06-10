import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# 1. Load Data
df = pd.read_csv('Mall_Customers.csv')

# 2. Persiapan Data 
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# 3. ELBOW METHOD 
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

# Visualisasi Elbow Method
plt.plot(range(1, 11), wcss)
plt.title('The Elbow Method')
plt.xlabel('Number of clusters')
plt.ylabel('WCSS')
plt.show()

# 4. K-MEANS CLUSTERING 
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
df['Cluster'] = kmeans.fit_predict(X)

# 5. Visualisasi Hasil Segmen dengan Plotly
fig = px.scatter(df, x='Annual Income (k$)', y='Spending Score (1-100)', 
                 color='Cluster', title='Segmentasi Pelanggan (Mall Customers)',
                 hover_data=['Age', 'CustomerID'])
fig.show()

# 6. Analisis Ringkasan Tiap Cluster (Untuk Insight Laporan)
summary = df.groupby('Cluster')[['Annual Income (k$)', 'Spending Score (1-100)']].mean()
print(summary)
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors

# 1. Load dataset
df = pd.read_csv("D:\\Projects\\Myntra-fashion_recommender\\data\\your_new_file_60_percent.csv")

# Inspect columns
print(df.columns)

# 2. Choose feature for recommendation
df['text_features'] = df['name'].fillna('') + " " + df['seller'].fillna('')

# 3. TF-IDF Vectorization
# limit vocabulary if dataset is large to reduce memory
tfidf = TfidfVectorizer(stop_words="english", max_features=50000, min_df=2)
tfidf_matrix = tfidf.fit_transform(df['text_features'])

# 4. Build nearest-neighbor index (avoids building full NxN similarity)
nn = NearestNeighbors(metric='cosine', algorithm='brute', n_jobs=-1)
nn.fit(tfidf_matrix)

# 5. Function to recommend (using kneighbors)
def recommend(product_title, num_recommendations=5):
    # return empty list when not found (keep return type consistent)
    if product_title not in df['name'].values:
        return []
    
    idx = df[df['name'] == product_title].index[0]
    query_vec = tfidf_matrix[idx]
    # n_neighbors = num_recommendations + 1 to skip the item itself
    distances, indices = nn.kneighbors(query_vec, n_neighbors=num_recommendations + 1)
    distances = distances.flatten()
    indices = indices.flatten()

    recommended = []
    for dist, i in zip(distances[1:], indices[1:]):  # skip first (self)
        sim = 1.0 - float(dist)   # convert cosine distance -> similarity
        recommended.append((df.iloc[i]['name'], df.iloc[i]['purl'], sim))
    return recommended

# Example usage
if __name__ == "__main__":
    try:
        while True:
            query = input("What You Want (or type 'exit' to quit): ").strip()
            if not query or query.lower() in ('exit', 'quit', 'q'):
                print("Exiting.")
                break

            recs = recommend(query, 5)

            if not recs:
                print("Product not found in dataset!")
                continue

            print(f"\nRecommendations for: {query}\n")
            for name, purl, sim in recs:
                print(f"- {name} -> {purl} (sim={sim:.3f})")
            print()
    except KeyboardInterrupt:
        print("\nInterrupted. Exiting.")

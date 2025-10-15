# Myntra Fashion Recommender System

A content-based clothing recommendation system using the Myntra Products Dataset that suggests similar fashion items based on product name and seller information.

## Overview

This project creates a recommendation system that:
- Processes a dataset of Myntra fashion products
- Uses TF-IDF vectorization to represent text features
- Implements nearest neighbor search to find similar products
- Provides an interactive command-line interface for getting fashion recommendations

## Dataset

The system uses the ["Myntra Products Dataset"](https://www.kaggle.com/datasets/ronakbokaria/myntra-products-dataset) from Kaggle, which contains information about various fashion products available on Myntra. The dataset includes the following features:

```
Index(['id', 'name', 'img', 'asin', 'price', 'mrp', 'rating', 'ratingTotal',
       'discount', 'seller', 'purl'], dtype='object')
```

Key fields used:
- `name`: Product title/description
- `seller`: Brand/seller information
- `purl`: URL to the product page

## How It Works

1. **Text Feature Engineering**: Combines product name and seller information
2. **TF-IDF Vectorization**: Converts text into numerical vectors
3. **Nearest Neighbors**: Finds similar products using cosine similarity
4. **Interactive Interface**: Allows users to query for recommendations

## Examples

### Example 1: Successful Recommendation

```
What You Want (or type 'exit' to quit): Men Pure Cotton T-shirt 

Recommendations for: Men Pure Cotton T-shirt

- Men Pure Cotton T-shirt -> https://www.myntra.com/tshirts/nautica/nautica-men-pure-cotton-polo-collar-t-shirt/20307580/buy (sim=1.000)        
- Men Pure Cotton T-shirt -> https://www.myntra.com/tshirts/nautica/nautica-men-pink-pure-cotton-brand-logo-polo-collar-slim-fit-t-shirt/19847504/buy (sim=1.000)
- Men Pure Cotton T-shirt -> https://www.myntra.com/tshirts/nautica/nautica-men-pure-cotton-striped-polo-collar-t-shirt/21264374/buy (sim=1.000)
- Men Pure Cotton T-shirt -> https://www.myntra.com/tshirts/nautica/nautica-men-striped-polo-collar-pure-cotton-t-shirt-/18221808/buy (sim=1.000)
- Men Pure Cotton T-shirt -> https://www.myntra.com/tshirts/nautica/nautica-men-polo-collar-textured-pure-cotton-t-shirt-with-stripes-on-sleeves/20602612/buy (sim=1.000)
```

### Example 2: Item Not Found

```
What You Want (or type 'exit' to quit): red shirt
Product not found in dataset!
```

## Features

- **Memory Efficient**: Uses NearestNeighbors to avoid computing full similarity matrices
- **Interactive UI**: Simple command-line interface to query products
- **Flexible Search**: Find similar products based on textual features
- **Direct Links**: Returns product URLs for easy browsing

## Installation & Usage

1. Clone the repository:
   ```
   git clone https://github.com/RAPTOR-sr/Myntra-fashion_recommender.git
   cd Myntra-fashion_recommender
   ```

2. Install dependencies:
   ```
   pip install pandas scikit-learn numpy
   ```

3. Run the recommendation system:
   ```
   python main.py
   ```

4. Enter product names to get recommendations, type 'exit' to quit.

## Technical Implementation

- **TF-IDF Parameters**: Uses max_features=50000 and min_df=2 for efficient vectorization
- **Algorithm**: Uses brute-force nearest neighbors with cosine similarity metric
- **Error Handling**: Handles cases where products are not found

## Future Improvements

- Add image-based recommendation features
- Implement hybrid recommendation (content + collaborative filtering)
- Create web UI for better visualization
- Add price-based filtering options
- Improve search to handle partial matches and typos


## Acknowledgments

- [Myntra Products Dataset](https://www.kaggle.com/datasets/joebeachcapital/myntra-products-2020) from Kaggle
- Built with scikit-learn and pandas
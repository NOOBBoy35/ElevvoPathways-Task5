# Movie Recommendation System

A comprehensive implementation of collaborative filtering recommendation systems using the MovieLens 100k dataset. This project demonstrates multiple approaches to building recommendation engines, from basic user-based collaborative filtering to advanced matrix factorization techniques.

## 📊 Dataset

This project uses the **MovieLens 100k** dataset, which contains:
- **100,000 ratings** from 943 users on 1,682 movies
- Ratings on a scale of 1-5 stars
- Movie metadata including titles, genres, and release dates
- User demographic information

### Dataset Structure
```
ml-100k/
├── u.data          # User ratings (user_id, movie_id, rating, timestamp)
├── u.item          # Movie information (movie_id, title, genres, etc.)
├── u.user          # User demographic information
└── [various test/train split files]
```

## 🚀 Features

### 1. User-Based Collaborative Filtering
- **Similarity Computation**: Uses cosine similarity to find similar users
- **Recommendation Generation**: Predicts ratings for unseen movies based on similar users' preferences
- **Visualization**: Heat maps showing user-user similarity patterns

### 2. Item-Based Collaborative Filtering
- **Item Similarity**: Computes similarity between movies based on user ratings
- **Content-Agnostic**: Works purely on rating patterns, not movie content
- **Scalable**: More efficient for large user bases

### 3. Matrix Factorization (SVD)
- **Correlation Matrix**: Uses correlation coefficients for movie similarity
- **Similar Movie Recommendations**: Finds movies similar to a given movie
- **Advanced Algorithm**: Demonstrates more sophisticated recommendation techniques

### 4. Evaluation Metrics
- **Precision@K**: Measures recommendation quality using precision at top-K recommendations
- **Threshold-based Evaluation**: Considers ratings ≥ 4 as "relevant" recommendations

## 📋 Requirements

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Dependencies
- `pandas` >= 1.3.0 - Data manipulation and analysis
- `numpy` >= 1.21.0 - Numerical computations
- `scikit-learn` >= 1.0.0 - Machine learning algorithms
- `seaborn` >= 0.11.0 - Statistical data visualization
- `matplotlib` >= 3.5.0 - Plotting library
- `jupyter` >= 1.0.0 - Jupyter notebook environment

## 🎯 Usage

### Running the Notebook

1. **Start Jupyter Notebook**:
   ```bash
   jupyter notebook
   ```

2. **Open the notebook**: `Level2_Task5.ipynb`

3. **Run all cells** to execute the complete recommendation system

### Key Functions

#### User-Based Recommendations
```python
recommendations = recommend_movies_with_titles(
    user_id=10, 
    user_item_matrix=user_item_matrix, 
    user_similarity_df=user_similarity_df, 
    id_to_title=id_to_title, 
    top_k=5
)
```

#### Item-Based Recommendations
```python
recommendations = recommend_item_based(
    user_id=10, 
    user_item_matrix=user_item_matrix, 
    item_similarity_df=item_similarity_df
)
```

#### Similar Movie Recommendations
```python
recommendations = recommend(
    movie_id=50,  # Star Wars (1977)
    corr_matrix=corr_matrix, 
    id_to_title=id_to_title
)
```

#### Evaluation
```python
precision = precision_at_k(
    user_id=10, 
    user_item_matrix=user_item_matrix, 
    user_similarity_df=user_similarity_df, 
    k=5, 
    threshold=4
)
```

## 📈 Expected Output

### User-Based Recommendations (User 10)
```
1. Santa with Muscles (1996) — Predicted Rating: 5.0
2. Great Day in Harlem, A (1994) — Predicted Rating: 5.0
3. They Made Me a Criminal (1939) — Predicted Rating: 5.0
4. Prefontaine (1997) — Predicted Rating: 5.0
5. Marlene Dietrich: Shadow and Light (1996) — Predicted Rating: 5.0
```

### Similar Movies to "Star Wars (1977)"
```
Return of the Jedi (1983) (ID: 181) — Similarity Score: 0.75
Empire Strikes Back, The (1980) (ID: 172) — Similarity Score: 0.55
Raiders of the Lost Ark (1981) (ID: 174) — Similarity Score: 0.54
Indiana Jones and the Last Crusade (1989) (ID: 210) — Similarity Score: 0.47
Toy Story (1995) (ID: 1) — Similarity Score: 0.46
```

## 🔧 Technical Details

### Data Processing
- **User-Item Matrix**: Pivot table with users as rows, movies as columns, ratings as values
- **Missing Values**: Filled with 0 for similarity computations
- **Encoding**: Latin-1 encoding for movie titles with special characters

### Algorithms

#### Cosine Similarity
```python
user_similarity = cosine_similarity(user_item_filled)
```

#### Weighted Average Prediction
```python
predicted_rating = weighted_sum / similarity_sum
```

#### Correlation Matrix
```python
corr_matrix = np.corrcoef(user_movie_matrix_filled.T)
```

## 📊 Visualization

The notebook includes:
- **User Similarity Heat Map**: Shows similarity patterns between users
- **Recommendation Lists**: Formatted output of top recommendations
- **Evaluation Metrics**: Precision@K scores for recommendation quality

## 🎓 Learning Objectives

This project demonstrates:
1. **Collaborative Filtering**: Both user-based and item-based approaches
2. **Similarity Metrics**: Cosine similarity and correlation coefficients
3. **Matrix Operations**: Efficient computation of similarity matrices
4. **Evaluation Methods**: Precision@K for recommendation quality assessment
5. **Data Preprocessing**: Handling missing values and encoding issues
6. **Visualization**: Heat maps for similarity pattern analysis

## 🤝 Contributing

Feel free to extend this project by:
- Implementing additional recommendation algorithms
- Adding more evaluation metrics (Recall, NDCG, etc.)
- Exploring content-based filtering approaches
- Optimizing performance for larger datasets
- Adding interactive visualizations

## 📝 License

This project is for educational purposes and uses the MovieLens dataset, which is freely available for research and educational use.

---

**Note**: This implementation is optimized for the MovieLens 100k dataset and demonstrates fundamental concepts in recommendation systems. For production use, consider additional optimizations and larger datasets. 
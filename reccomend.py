import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = pd.DataFrame({
    'title': [
        'The Matrix', 'Avatar', 'Titanic', 
        'The Dark Knight', 'Interstellar', 
        'Inception', 'Fight Club'
    ],
    'description': [
        'sci-fi action reality hackers', 
        'epic science fiction alien planet', 
        'romantic drama sinking ship', 
        'dark superhero crime thriller', 
        'space travel time relativity', 
        'dream within dream sci-fi thriller', 
        'underground fight anti-establishment'
    ]
})

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(movies['description'])

similarity_matrix = cosine_similarity(tfidf_matrix)

def recommend(movie_title, num_recommendations=3):
    if movie_title not in movies['title'].values:
        return f"Movie '{movie_title}' not found in database."
    
    idx = movies.index[movies['title'] == movie_title][0]
    similarity_scores = list(enumerate(similarity_matrix[idx]))
    similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
    
    recommendations = []
    for i in similarity_scores[1:num_recommendations+1]:
        recommendations.append(movies.iloc[i[0]]['title'])
    return recommendations


movie_name = "The Matrix"
print(f"Recommendations for '{movie_name}':")
for rec in recommend(movie_name):
    print("-", rec)

"""
🎬 Simple Movie Search Engine
Easy to understand code for beginners!

What this does:
- Search for movies by title or actor name
- Find similar movies you might like
- Very simple and clean code

You need: pandas, scikit-learn
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import json

# Step 1: Load the movie data
print("🎬 Loading movies...")
movies = pd.read_csv('ExperimentalLearning/NLP_Search_Engine/tmdb_5000_credits.csv')
print(f"✅ Loaded {len(movies)} movies!")

# Step 2: Clean the data and extract names from JSON
def get_names_from_json(json_text):
    """Get names from JSON data (like cast or crew)"""
    try:
        if pd.isna(json_text):
            return ""
        data = json.loads(json_text)
        names = []
        for person in data[:5]:  # Only get first 5 names
            if 'name' in person:
                names.append(person['name'])
        return " ".join(names)
    except:
        return ""

print("🔧 Processing movie data...")

# Get cast and crew names
movies['cast_names'] = movies['cast'].apply(get_names_from_json)
movies['crew_names'] = movies['crew'].apply(get_names_from_json)

# Create search text (combine title, cast, crew)
movies['search_text'] = (
    movies['title'].fillna('') + ' ' + 
    movies['cast_names'] + ' ' + 
    movies['crew_names']
).str.lower()

# Step 3: Create the search system using TF-IDF
print("🤖 Setting up search system...")
vectorizer = TfidfVectorizer(
    stop_words='english',  # Remove common words like 'the', 'and'
    max_features=500       # Keep it simple with 500 features
)

# Convert all movie text to numbers
movie_vectors = vectorizer.fit_transform(movies['search_text'])
print("✅ Search system ready!")

# Step 4: Search functions
def search_movies(query, num_results=5):
    """Search for movies by any text"""
    print(f"\n🔍 Searching for: '{query}'")
    
    # Convert search query to numbers
    query_vector = vectorizer.transform([query.lower()])
    
    # Find similarity scores with all movies
    scores = cosine_similarity(query_vector, movie_vectors)[0]
    
    # Get best matches
    best_matches = scores.argsort()[-num_results:][::-1]
    
    print("🎬 Results:")
    print("-" * 50)
    
    found_results = False
    for i, movie_idx in enumerate(best_matches):
        if scores[movie_idx] > 0.01:  # Only show good matches
            title = movies.iloc[movie_idx]['title']
            cast = movies.iloc[movie_idx]['cast_names'][:50]
            if len(cast) > 50:
                cast += "..."
            score = scores[movie_idx]
            
            print(f"{i+1}. {title}")
            print(f"   Cast: {cast}")
            print(f"   Match: {score:.3f}")
            print()
            found_results = True
    
    if not found_results:
        print("❌ No good matches found. Try different keywords!")

def recommend_movies(movie_title, num_results=5):
    """Find movies similar to one you like"""
    print(f"\n🎯 Finding movies like: '{movie_title}'")
    
    # Find the movie in our database
    matching_movies = movies[movies['title'].str.contains(movie_title, case=False, na=False)]
    
    if len(matching_movies) == 0:
        print("❌ Movie not found! Try a different title.")
        return
    
    # Use the first match
    movie_idx = matching_movies.index[0]
    movie_vector = movie_vectors[movie_idx]
    
    # Find similar movies
    scores = cosine_similarity(movie_vector, movie_vectors)[0]
    
    # Get best matches (excluding the movie itself)
    similar_indices = scores.argsort()[-num_results-1:-1][::-1]
    
    print("🎬 Similar movies:")
    print("-" * 50)
    
    for i, idx in enumerate(similar_indices):
        title = movies.iloc[idx]['title']
        cast = movies.iloc[idx]['cast_names'][:50] + "..."
        score = scores[idx]
        
        print(f"{i+1}. {title}")
        print(f"   Cast: {cast}")
        print(f"   Similarity: {score:.3f}")
        print()

def find_actor_movies(actor_name, num_results=10):
    """Find all movies with a specific actor"""
    print(f"\n🎭 Movies with: '{actor_name}'")
    
    actor_movies = movies[movies['cast_names'].str.contains(actor_name, case=False, na=False)]
    
    if len(actor_movies) == 0:
        print("❌ No movies found with this actor!")
        return
    
    print("🎬 Movies:")
    print("-" * 50)
    
    for i, (idx, movie) in enumerate(actor_movies.head(num_results).iterrows()):
        print(f"{i+1}. {movie['title']}")
        cast = movie['cast_names'][:80] + "..."
        print(f"   Cast: {cast}")
        print()

# Step 5: Simple menu system
def main_menu():
    """Simple menu for the search engine"""
    print("\n🎭 Movie Search Engine")
    print("=" * 40)
    
    while True:
        print("\nWhat do you want to do?")
        print("1. Search movies")
        print("2. Get recommendations")
        print("3. Find actor's movies")
        print("4. Exit")
        
        choice = input("\nChoose (1-4): ").strip()
        
        if choice == '1':
            query = input("🔍 Search for: ").strip()
            if query:
                search_movies(query)
        
        elif choice == '2':
            movie = input("🎯 Movie you like: ").strip()
            if movie:
                recommend_movies(movie)
        
        elif choice == '3':
            actor = input("🎭 Actor name: ").strip()
            if actor:
                find_actor_movies(actor)
        
        elif choice == '4':
            print("👋 Goodbye!")
            break
        
        else:
            print("❌ Please choose 1, 2, 3, or 4")

# Start the program
if __name__ == "__main__":
    try:
        main_menu()
    except FileNotFoundError:
        print("❌ Error: tmdb_5000_credits.csv not found!")
        print("Make sure the CSV file is in the same folder as this script.")
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    except Exception as e:
        print(f"❌ Error: {e}")







# 🎬 Simple Movie Search Engine

**Easy-to-understand code for beginners!**

## What it does:
- ✅ Search movies by title, actor, or keywords
- ✅ Get movie recommendations based on what you like
- ✅ Find all movies by a specific actor
- ✅ Uses simple NLP concepts (TF-IDF and similarity)

## Files needed:
1. `movie_search_engine.py` - The main code
2. `tmdb_5000_credits.csv` - Movie data (4,803 movies)

## How to run:
```bash
# 1. Install required packages
pip install pandas scikit-learn

# 2. Run the program
python movie_search_engine.py
```

## How to use:
1. **Search movies**: Type "batman", "comedy", "action"
2. **Get recommendations**: Enter a movie you like (e.g. "Avatar")
3. **Find actor's movies**: Type "Tom Hanks", "Leonardo DiCaprio"

## Example searches:
- "superhero" → finds Batman, Spider-Man movies
- "comedy" → finds funny movies  
- "Leonardo DiCaprio" → finds all his movies
- "Titanic" → get similar romance movies

## How it works (NLP concepts):
1. **Text Processing**: Combines movie title + cast + crew into searchable text
2. **TF-IDF**: Converts text into numbers that computers can understand
3. **Cosine Similarity**: Finds how similar movies are to each other
4. **Recommendations**: Uses similarity to suggest movies you might like

**Perfect for learning NLP and building your first search engine!** 🚀
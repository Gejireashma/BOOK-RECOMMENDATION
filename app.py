from flask import Flask, render_template, request
from model import BookRecommender
import os
import logging

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

# Initialize recommender
recommender = BookRecommender(data_dir='data')

@app.route('/')
def welcome():
    return render_template('welcome.html')

@app.route('/input')
def input_page():
    # Get top books, curated genres, and author types
    top_books = recommender.books.nlargest(50, 'average_rating')[['title', 'author', 'average_rating', 'image_url']].to_dict('records')
    genres = recommender.get_unique_genres()
    author_types = recommender.get_author_types()
    book_types = ['Novel', 'Short Story', 'Novella', 'Graphic Novel', 'Poetry', 'Nonfiction', 'Self-Help', 'Biography', 'Autobiography']
    pace_styles = ['Fast-Paced', 'Slow-Paced', 'Lyrical', 'Plot-Driven', 'Character-Driven']
    book_lengths = ['Short (e.g., short stories, novellas)', 'Medium (e.g., standard novels)', 'Long (e.g., epic novels)']
    return render_template('input.html', books=top_books, genres=genres, author_types=author_types, 
                         book_types=book_types, pace_styles=pace_styles, book_lengths=book_lengths)

@app.route('/recommend', methods=['POST'])
def recommend():
    # Collect form inputs
    genres = request.form.getlist('genres')  # Multi-select
    avoid_genres = request.form.getlist('avoid_genres')  # Multi-select
    books_enjoyed = request.form.get('books_enjoyed', '').strip().split(',')
    books_enjoyed = [b.strip() for b in books_enjoyed if b.strip()]
    author_types = request.form.getlist('author_types')  # Multi-select
    book_type = request.form.get('book_type', '')
    pace_style = request.form.get('pace_style', '')
    book_length = request.form.get('book_length', '')
    
    # Map author types to actual authors
    author_map = recommender.get_author_types()
    authors = []
    for atype in author_types:
        authors.extend(author_map.get(atype, []))
    
    if not any([genres, avoid_genres, books_enjoyed, authors, book_type, pace_style, book_length]):
        # Fallback: Recommend top-rated books
        recommendations = recommender.books.nlargest(6, 'average_rating')[['title', 'author', 'average_rating', 'image_url']].to_dict('records')
    else:
        # Get recommendations
        result = recommender.recommend_by_inputs(
            genres=genres,
            avoid_genres=avoid_genres,
            books_enjoyed=books_enjoyed,
            authors=authors,
            book_type=book_type,
            pace_style=pace_style,
            book_length=book_length,
            n_recommendations=6
        )
        recommendations = result['recommendations']
    
    # Get details for books enjoyed (if provided)
    books_enjoyed_details = [recommender.get_book_details(book) for book in books_enjoyed]
    books_in_db = [book for book in books_enjoyed_details if book['author'] != 'Unknown Author']
    
    return render_template('output.html',
                         books_enjoyed=books_enjoyed_details,
                         recommendations=recommendations,
                         books_not_in_db=len(books_enjoyed) > len(books_in_db),
                         input_genres=genres,
                         input_avoid_genres=avoid_genres,
                         input_authors=author_types,
                         input_book_type=book_type,
                         input_pace_style=pace_style,
                         input_book_length=book_length)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from scipy.sparse import csr_matrix
import os
from fuzzywuzzy import process
import re





#check
class BookRecommender:
    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        self.books = None
        self.ratings = None
        self.tags = None
        self.book_tags = None
        self.cf_model = None
        self.tfidf_matrix = None
        self.tfidf_vectorizer = None
        self.book_features_cf = None
        self.load_data()
        self.prepare_hybrid_model()

    def load_data(self):
        """Load and preprocess Goodbooks-10k data"""
        self.books = pd.read_csv(os.path.join(self.data_dir, 'books.csv'))
        
        self.books = self.books[[
            'book_id', 
            'original_title',
            'authors',
            'average_rating',
            'image_url'
        ]].rename(columns={
            'original_title': 'title',
            'authors': 'author'
        })
        
        self.ratings = pd.read_csv(os.path.join(self.data_dir, 'ratings.csv'))
        
        tags_path = os.path.join(self.data_dir, 'tags.csv')
        book_tags_path = os.path.join(self.data_dir, 'book_tags.csv')
        
        if os.path.exists(tags_path) and os.path.exists(book_tags_path):
            self.tags = pd.read_csv(tags_path)
            self.book_tags = pd.read_csv(book_tags_path)
            
            self.tags['tag_name'] = self.tags['tag_name'].astype(str)
            
            book_tag_mapping = self.book_tags.merge(self.tags, on='tag_id', how='left')
            book_tags = book_tag_mapping.groupby('goodreads_book_id')['tag_name'].apply(lambda x: ' '.join(x.dropna())).reset_index()
            self.books['tags'] = self.books['book_id'].map(
                book_tags.set_index('goodreads_book_id')['tag_name']
            ).fillna('')
        else:
            print("Warning: tags.csv or book_tags.csv not found. Tags will be empty.")
            self.books['tags'] = ''
        
        self.books['title'] = self.books['title'].fillna('')
        self.books['author'] = self.books['author'].fillna('Unknown')
        self.books['tags'] = self.books['tags'].fillna('')

    def prepare_hybrid_model(self):
        """Train both recommendation models"""
        self._train_collaborative_filtering()
        self._train_content_based()

    def _train_collaborative_filtering(self):
        """Train collaborative filtering model"""
        book_ratings_pivot = self.ratings.pivot_table(
            index='book_id',
            columns='user_id',
            values='rating',
            aggfunc='mean'
        ).fillna(0)
        
        self.book_features_cf = csr_matrix(book_ratings_pivot.values)
        self.cf_model = NearestNeighbors(metric='cosine', algorithm='brute', n_neighbors=20)
        self.cf_model.fit(self.book_features_cf)

    def _train_content_based(self):
        """Train content-based model"""
        self.books['metadata'] = (
            self.books['title'] + ' ' +
            self.books['author'] + ' ' +
            self.books['tags']
        )
        
        self.tfidf_vectorizer = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(self.books['metadata'])

    def get_unique_genres(self):
        """Return curated genres mapped to Goodbooks-10k tags"""
        return [
            'Action & Adventure', 'Crime & Mystery', 'Fantasy', 'Historical Fiction',
            'Horror', 'Literary Fiction', 'Romance', 'Science Fiction', 'Thrillers',
            'Westerns', 'Young Adult', 'Dystopian', 'Magical Realism',
            'Nonfiction', 'Biography', 'Autobiography', 'Creative Nonfiction',
            'Essays', 'True Crime', 'Poetry', 'Drama', 'Graphic Novels',
            'Novel', 'Narrative', 'Self-Help'
        ]

    def get_author_types(self):
        """Return dictionary of author types mapped to representative authors"""
        author_types = {
            'Romance Author': [],
            'Fantasy Author': [],
            'Science Fiction Author': [],
            'Mystery/Thriller Author': [],
            'Young Adult Author': [],
            'Nonfiction Author': []
        }
        for author in self.books['author'].unique():
            author_books = self.books[self.books['author'] == author]
            tags = ' '.join(author_books['tags'].values).lower()
            if any(g in tags for g in ['romance', 'love', 'contemporary']):
                author_types['Romance Author'].append(author)
            if any(g in tags for g in ['fantasy', 'magic', 'epic']):
                author_types['Fantasy Author'].append(author)
            if any(g in tags for g in ['sci-fi', 'science-fiction', 'dystopian']):
                author_types['Science Fiction Author'].append(author)
            if any(g in tags for g in ['mystery', 'thriller', 'crime']):
                author_types['Mystery/Thriller Author'].append(author)
            if any(g in tags for g in ['young-adult', 'ya', 'teen']):
                author_types['Young Adult Author'].append(author)
            if any(g in tags for g in ['nonfiction', 'biography', 'memoir']):
                author_types['Nonfiction Author'].append(author)
        return {k: v[:3] for k, v in author_types.items() if v}

    def find_book_matches(self, book_title, min_score=80):
        """Find close matches for a book title using fuzzywuzzy"""
        titles = self.books['title'].str.lower().tolist()
        matches = process.extract(book_title.lower(), titles, limit=5)
        return [(match[0], match[1]) for match in matches if match[1] >= min_score]

    def find_author_matches(self, author_name, min_score=80):
        """Find close matches for an author name using fuzzywuzzy"""
        authors = self.books['author'].str.lower().tolist()
        matches = process.extract(author_name.lower(), authors, limit=5)
        return [(match[0], match[1]) for match in matches if match[1] >= min_score]

    def recommend_by_inputs(self, genres=None, avoid_genres=None, books_enjoyed=None, authors=None, book_type=None, pace_style=None, book_length=None, n_recommendations=6):
        """Generate recommendations based on user inputs with fallback"""
        genres = genres or []
        avoid_genres = avoid_genres or []
        books_enjoyed = books_enjoyed or []
        authors = authors or []
        book_type = book_type or ''
        pace_style = pace_style or ''
        book_length = book_length or ''
        
        self.books['score'] = 0
        
        # Score based on genres
        for genre in genres:
            if genre:
                self.books['score'] += self.books['tags'].str.lower().str.contains(genre.lower()).astype(int) * 2
        
        # Penalize avoided genres
        for genre in avoid_genres:
            if genre:
                self.books['score'] -= self.books['tags'].str.lower().str.contains(genre.lower()).astype(int) * 2
        
        # Score based on authors
        matched_authors = []
        for author in authors:
            if author:
                author_matches = self.find_author_matches(author, min_score=80)
                if author_matches:
                    matched_author = author_matches[0][0]
                    matched_authors.append(matched_author)
                    self.books['score'] += (self.books['author'].str.lower() == matched_author.lower()).astype(int) * 2
        
        # Score based on books enjoyed
        for book in books_enjoyed:
            if book:
                book_matches = self.find_book_matches(book, min_score=80)
                if book_matches:
                    matched_book = book_matches[0][0]
                    try:
                        book_idx = self.books[self.books['title'].str.lower() == matched_book.lower()].index[0]
                        cosine_sim = linear_kernel(self.tfidf_matrix[book_idx], self.tfidf_matrix).flatten()
                        sim_indices = cosine_sim.argsort()[-(n_recommendations + 1):-1][::-1]
                        self.books['score'] += self.books.index.isin(sim_indices).astype(int) * 3
                    except (IndexError, KeyError):
                        pass
        
        # Score based on book type (map to tags)
        if book_type:
            self.books['score'] += self.books['tags'].str.lower().str.contains(book_type.lower()).astype(int) * 1
        
        # Score based on pace/style (approximate with tags)
        if pace_style:
            pace_tags = {
                'fast-paced': ['thriller', 'action', 'adventure'],
                'slow-paced': ['literary', 'historical', 'drama'],
                'lyrical': ['poetry', 'literary', 'magical-realism'],
                'plot-driven': ['mystery', 'thriller', 'action'],
                'character-driven': ['literary', 'drama', 'romance']
            }
            for tag in pace_tags.get(pace_style.lower(), []):
                self.books['score'] += self.books['tags'].str.lower().str.contains(tag).astype(int) * 1
        
        # Score based on book length (approximate with page count if available, or tags)
        if book_length:
            length_tags = {
                'short (e.g., short stories, novellas)': ['short-story', 'novella'],
                'medium (e.g., standard novels)': ['novel'],
                'long (e.g., epic novels)': ['epic', 'saga']
            }
            for tag in length_tags.get(book_length.lower(), []):
                self.books['score'] += self.books['tags'].str.lower().str.contains(tag).astype(int) * 1
        
        # Fallback: If no matches or insufficient results, boost popular books
        recommendations = self.books.nlargest(n_recommendations, 'score')
        if recommendations['score'].sum() == 0 or len(recommendations) < n_recommendations:
            top_rated = self.books.nlargest(n_recommendations, 'average_rating')
            recommendations = pd.concat([recommendations, top_rated]).drop_duplicates().head(n_recommendations)
        
        # Include book details with cover photos
        rec_details = []
        for title in recommendations['title']:
            details = self.get_book_details(title)
            if details:
                rec_details.append(details)
        
        return {
            'status': 'success',
            'matches': [],
            'recommendations': rec_details
        }

    def recommend_hybrid(self, book_title, n_recommendations=6):
        """Generate hybrid recommendations with fuzzy matching"""
        try:
            book_idx = self.books[self.books['title'].str.lower() == book_title.lower()].index[0]
            
            distances, indices = self.cf_model.kneighbors(
                self.book_features_cf[book_idx],
                n_neighbors=n_recommendations + 1
            )
            cf_recs = self.books.iloc[indices[0][1:]][['title', 'author', 'average_rating', 'image_url']].to_dict('records')

            cosine_sim = linear_kernel(self.tfidf_matrix[book_idx], self.tfidf_matrix).flatten()
            sim_indices = cosine_sim.argsort()[-(n_recommendations + 1):-1][::-1]
            cb_recs = self.books.iloc[sim_indices][['title', 'author', 'average_rating', 'image_url']].to_dict('records')

            combined = list(dict.fromkeys([rec['title'] for rec in cf_recs + cb_recs]))
            return [rec for rec in cf_recs + cb_recs if rec['title'] in combined][:n_recommendations]
        except (IndexError, KeyError):
            return self.recommend_by_keywords(book_title, n_recommendations)

    def recommend_by_keywords(self, search_terms, n_recommendations=6):
        """Fallback recommendation based on title/keyword matching"""
        keywords = re.findall(r'\w+', search_terms.lower())
        
        self.books['score'] = 0
        for word in keywords:
            if len(word) > 3:
                self.books['score'] += (
                    self.books['title'].str.lower().str.contains(word).astype(int) +
                    self.books['tags'].str.lower().str.contains(word).astype(int)
                )
        recommendations = self.books.nlargest(n_recommendations, 'score')
        if recommendations['score'].sum() == 0:
            recommendations = self.books.nlargest(n_recommendations, 'average_rating')
        return recommendations[['title', 'author', 'average_rating', 'image_url']].to_dict('records')

    def get_book_details(self, book_title):
        try:
            book_data = self.books[
                self.books['title'].str.lower() == book_title.lower()
            ].iloc[0]
            return {
                'title': book_data['title'],
                'author': book_data['author'],
                'year': '',
                'rating': book_data['average_rating'],
                'image_url': book_data['image_url'] if pd.notna(book_data['image_url']) else '/static/placeholder.jpg'
            }
        except (IndexError, KeyError):
            return {
                'title': book_title,
                'author': 'Unknown Author',
                'year': '',
                'rating': '',
                'image_url': '/static/placeholder.jpg'
            }
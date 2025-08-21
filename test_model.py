from model import BookRecommender

# Initialize with your data path
recommender = BookRecommender(data_dir='data')

# Test with a known book
test_book = "The Hobbit"
recommendations = recommender.recommend_hybrid(test_book)
book_details = recommender.get_book_details(test_book)

print(f"Testing with: {test_book}")
print("Book details:", book_details)
print("Recommendations:", recommendations)
import pandas as pd

print("Books columns:", pd.read_csv('data/books.csv').columns.tolist())
print("Ratings columns:", pd.read_csv('data/ratings.csv').columns.tolist())
print("Tags columns:", pd.read_csv('data/tags.csv').columns.tolist())
### EX6 Information Retrieval Using Vector Space Model in Python
### DATE: 
### AIM: To implement Information Retrieval Using Vector Space Model in Python.
### Description: 
<div align = "justify">
Implementing Information Retrieval using the Vector Space Model in Python involves several steps, including preprocessing text data, constructing a term-document matrix, 
calculating TF-IDF scores, and performing similarity calculations between queries and documents. Below is a basic example using Python and libraries like nltk and 
sklearn to demonstrate Information Retrieval using the Vector Space Model.

### Procedure:
1. Define sample documents.
2. Preprocess text data by tokenizing, removing stopwords, and punctuation.
3. Construct a TF-IDF matrix using TfidfVectorizer from sklearn.
4. Define a search function that calculates cosine similarity between a query and documents based on the TF-IDF matrix.
5. Execute a sample query and display the search results along with similarity scores.

### Program:
```

# Information Retrieval Using Vector Space Model

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Step 1: Create document collection
documents = [
    "Python is a programming language",
    "Python is used for data science",
    "Information retrieval is used in search engines",
    "Data science uses machine learning",
    "Search engines retrieve information"
]

# Step 2: Create TF-IDF vectors
vectorizer = TfidfVectorizer()
document_vectors = vectorizer.fit_transform(documents)

# Step 3: Display document vectors
print("TF-IDF Document Vectors:")
print(document_vectors.toarray())

# Step 4: Accept user query
query = input("\nEnter your search query: ")

# Step 5: Convert query into vector
query_vector = vectorizer.transform([query])

# Step 6: Calculate cosine similarity
similarity_scores = cosine_similarity(
    query_vector,
    document_vectors
)

# Step 7: Rank documents
ranked_documents = similarity_scores[0].argsort()[::-1]

# Step 8: Display search results
print("\nSearch Results:")

for index in ranked_documents:
    score = similarity_scores[0][index]

    if score > 0:
        print("Document", index + 1)
        print("Content:", documents[index])
        print("Similarity Score:", round(score, 4))
        print()
```
### Output:
<img width="520" height="252" alt="Screenshot 2026-12-02 210634" src="https://github.com/user-attachments/assets/5ea37742-6948-4234-80f6-0a05031dea00" />


### Result:
Thus Information Retrieval Using Vector Space Model in Python is implemented.


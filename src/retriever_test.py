# # src/retriever_test.py

# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_community.vectorstores import FAISS
# # If you used Chroma instead of FAISS:
# # from langchain_community.vectorstores import Chroma


# def main():
#     # 1️⃣ Load your embedding model
#     embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

#     # 2️⃣ Load your saved vector store
#     index_path = "../indexes/pdf_faiss"
#     vectorstore = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)

#     # 3️⃣ Create a retriever interface
#     retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

#     print("Ask something about your PDFs (or Ctrl+C to quit):")
#     while True:
#         try:
#             query = input("\nYour question: ").strip()
#             if not query:
#                 continue

#             # ✅ FIXED: use .invoke() instead of .get_relevant_documents()
#             results = retriever.invoke(query)

#             if not results:
#                 print("No results. Try another question.")
#                 continue

#             for i, d in enumerate(results, start=1):
#                 source = d.metadata.get("source")
#                 page = d.metadata.get("page")
#                 print(f"\n--- Result {i} ---")
#                 print(f"Source: {source} | Page: {page}")
#                 print(d.page_content[:600], "...")
#         except (EOFError, KeyboardInterrupt):
#             print("\nBye!")
#             break


# if __name__ == "__main__":
#     main()

# src/retriever_test.py

# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_community.vectorstores import FAISS
# # If you used Chroma instead of FAISS:
# # from langchain_community.vectorstores import Chroma


# def main():
#     # 1️⃣ Load your embedding model
#     embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

#     # 2️⃣ Load your saved FAISS vector store
#     index_path = "../indexes/pdf_faiss"
#     vectorstore = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)

#     print("Ask something about your PDFs (or Ctrl+C to quit):")
#     while True:
#         try:
#             # 3️⃣ Take user input
#             query = input("\nYour question: ").strip()
#             if not query:
#                 continue

#             # 4️⃣ Retrieve top 4 documents with similarity scores
#             docs_and_scores = vectorstore.similarity_search_with_score(query, k=4)

#             # 5️⃣ Filter out low-similarity results (threshold = 0.4)
#             threshold = 0.4
#             filtered_results = [(doc, score) for doc, score in docs_and_scores if score > threshold]

#             # 6️⃣ Handle case when no relevant results are found
#             if not filtered_results:
#                 print("❌ Sorry, no relevant information found for this query.")
#                 continue

#             # 7️⃣ Display retrieved chunks with scores
#             for i, (doc, score) in enumerate(filtered_results, start=1):
#                 source = doc.metadata.get("source")
#                 page = doc.metadata.get("page")
#                 print(f"\n--- Result {i} --- (similarity score: {score:.4f})")
#                 print(f"Source: {source} | Page: {page}")
#                 print(doc.page_content[:600], "...")
            
#             print("\n✅ Done! These are the most relevant text chunks for your query.")

#         except (EOFError, KeyboardInterrupt):
#             print("\n👋 Exiting retriever. Bye!")
#             break


# if __name__ == "__main__":
#     main()

# src/retriever_test.py

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
# If you used Chroma instead of FAISS:
# from langchain_community.vectorstores import Chroma


def main():
    # 1️⃣ Load your embedding model
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # 2️⃣ Load your saved FAISS vector store
    index_path = "../indexes/pdf_faiss"
    vectorstore = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)

    print("Ask something about your PDFs (or Ctrl+C to quit):")
    while True:
        try:
            # 3️⃣ Take user input
            query = input("\nYour question: ").strip()
            if not query:
                continue

            # 4️⃣ Retrieve top 4 documents (with FAISS distance)
            docs_and_scores = vectorstore.similarity_search_with_score(query, k=4)

            # 5️⃣ Convert FAISS distance to cosine similarity
            # Formula: similarity = 1 / (1 + distance)
            results_with_similarity = [
                (doc, 1 / (1 + score)) for doc, score in docs_and_scores
            ]

            # 6️⃣ Filter out low-similarity results (threshold = 0.5 → 50% similarity)
            threshold = 0.5
            filtered_results = [
                (doc, sim) for doc, sim in results_with_similarity if sim >= threshold
            ]

            # 7️⃣ Handle "no relevant info" case
            if not filtered_results:
                print("❌ Sorry, no relevant information found for this query.")
                continue

            # 8️⃣ Display filtered results with readable similarity %
            for i, (doc, sim) in enumerate(filtered_results, start=1):
                source = doc.metadata.get("source")
                page = doc.metadata.get("page")
                similarity_percent = sim * 100
                print(f"\n--- Result {i} --- (Cosine Similarity: {similarity_percent:.2f}%)")
                print(f"Source: {source} | Page: {page}")
                print(doc.page_content[:600], "...")
            
            print("\n✅ Done! These are the most relevant text chunks for your query.")

        except (EOFError, KeyboardInterrupt):
            print("\n👋 Exiting retriever. Bye!")
            break


if __name__ == "__main__":
    main()

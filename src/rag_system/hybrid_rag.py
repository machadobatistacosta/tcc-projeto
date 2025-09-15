"""Hybrid retrieval system combining vector and lexical search.

This module defines the `HybridRAGSystem` class, which is responsible
for indexing documents and performing hybrid searches by combining
vector similarity (via a dense embedding model) and lexical
similarity (via a BM25 model). The hybrid retrieval strategy
balances the strengths of both approaches to achieve high recall and
relevance, which are crucial for Retrieval-Augmented Generation
applications.
"""

from __future__ import annotations

from typing import List, Dict, Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import chromadb


class HybridRAGSystem:
    """Provides hybrid retrieval capabilities for documents.

    This class encapsulates functionality for indexing documents in a
    vector store (ChromaDB) and a lexical BM25 model. It allows
    querying across both retrieval systems and produces a combined
    ranking based on a weighted sum of the normalised scores from
    each system. The parameter `alpha` controls the contribution of
    the vector score relative to the BM25 score.
    """

    def __init__(self,
                 embedding_model: str = 'sentence-transformers/paraphrase-multilingual-mpnet-base-v2') -> None:
        """Initialises the retrieval system.

        Parameters
        ----------
        embedding_model: str
            The Hugging Face model name used to compute dense
            embeddings for documents and queries.
        """
        # Initialise the embedding model
        self.embedder = SentenceTransformer(embedding_model)
        # Initialise the Chroma client and placeholder for the collection
        self.chroma_client = chromadb.Client()
        self.collection: Optional[chromadb.api.models.Collection] = None
        # Placeholder for BM25
        self.bm25: Optional[BM25Okapi] = None
        # Store original documents for lexical lookup
        self.documents: List[Dict[str, str]] = []

    def create_collection(self, collection_name: str = "corporate_docs") -> None:
        """Creates a ChromaDB collection for vector retrieval.

        Parameters
        ----------
        collection_name: str
            Name of the collection in ChromaDB.
        """
        self.collection = self.chroma_client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def index_documents(self, documents: List[Dict[str, str]]) -> None:
        """Indexes a list of documents for hybrid retrieval.

        Parameters
        ----------
        documents: List[Dict[str, str]]
            Each dictionary must have a 'text' field containing the
            document content. Additional metadata may be included.
        """
        # Store documents locally for BM25 retrieval
        self.documents = documents
        # Prepare data for BM25 (tokenise documents)
        tokenised_docs = [doc['text'].lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenised_docs)
        # Prepare data for vector store
        texts = [doc['text'] for doc in documents]
        embeddings = self.embedder.encode(texts, show_progress_bar=True)
        ids = [str(i) for i in range(len(documents))]
        metadatas = [{
            'source': doc.get('source', 'unknown'),
            'length': len(doc.get('text', ''))
        } for doc in documents]
        if self.collection is None:
            # Auto-create a collection if none exists
            self.create_collection()
        # Add to Chroma collection
        self.collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas
        )

    def vector_search(self, query: str, k: int = 10) -> List[Dict[str, any]]:
        """Performs a vector search using ChromaDB.

        Parameters
        ----------
        query: str
            The query text.
        k: int
            Number of top results to return.

        Returns
        -------
        List[Dict[str, any]]
            A list of documents with associated distances and metadata.
        """
        if self.collection is None:
            raise RuntimeError("Vector store has not been initialised. Call create_collection() and index_documents().")
        query_embedding = self.embedder.encode([query])
        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=k
        )
        return [{
            'id': results['ids'][0][i],
            'text': results['documents'][0][i],
            'distance': results['distances'][0][i],
            'metadata': results['metadatas'][0][i],
            'method': 'vector'
        } for i in range(len(results['ids'][0]))]

    def bm25_search(self, query: str, k: int = 10) -> List[Dict[str, any]]:
        """Performs a lexical search using BM25.

        Parameters
        ----------
        query: str
            The query text.
        k: int
            Number of top results to return.

        Returns
        -------
        List[Dict[str, any]]
            A list of documents with associated scores and metadata.
        """
        if self.bm25 is None:
            raise RuntimeError("BM25 model has not been initialised. Call index_documents().")
        tokenised_query = query.lower().split()
        scores = self.bm25.get_scores(tokenised_query)
        # Get indices of top scores in descending order
        top_indices = np.argsort(scores)[::-1][:k]
        return [{
            'id': str(idx),
            'text': self.documents[idx]['text'],
            'score': scores[idx],
            'metadata': {
                'source': self.documents[idx].get('source', 'unknown'),
                'length': len(self.documents[idx].get('text', ''))
            },
            'method': 'bm25'
        } for idx in top_indices if scores[idx] > 0]

    def hybrid_search(self, query: str, k: int = 5, alpha: float = 0.7) -> List[Dict[str, any]]:
        """Performs a hybrid search combining vector and BM25 results.

        The hybrid score for each document is computed as:

        `hybrid_score = alpha * normalised_vector_score + (1 - alpha) * normalised_bm25_score`

        where the scores are normalised to [0, 1] prior to combination.

        Parameters
        ----------
        query: str
            The query text.
        k: int
            Number of results to return.
        alpha: float
            Weight given to the vector score (between 0 and 1).

        Returns
        -------
        List[Dict[str, any]]
            A list of documents with combined hybrid scores and metadata.
        """
        vector_results = self.vector_search(query, k * 2)
        bm25_results = self.bm25_search(query, k * 2)
        # Normalise vector scores (smaller distance -> higher score)
        if vector_results:
            # distance is in [0, 2] for cosine distance; convert to similarity
            similarities = [1 - r['distance'] for r in vector_results]
            max_sim = max(similarities) if similarities else 1.0
            for r, sim in zip(vector_results, similarities):
                r['normalised_vector'] = sim / max_sim if max_sim > 0 else 0
        # Normalise BM25 scores
        if bm25_results:
            scores = [r['score'] for r in bm25_results]
            max_bm25 = max(scores) if scores else 1.0
            for r, score in zip(bm25_results, scores):
                r['normalised_bm25'] = score / max_bm25 if max_bm25 > 0 else 0
        # Combine results
        combined: Dict[str, Dict[str, any]] = {}
        for r in vector_results:
            combined[r['id']] = {
                'text': r['text'],
                'vector_score': r.get('normalised_vector', 0.0),
                'bm25_score': 0.0,
                'metadata': r['metadata'],
            }
        for r in bm25_results:
            if r['id'] in combined:
                combined[r['id']]['bm25_score'] = r.get('normalised_bm25', 0.0)
            else:
                combined[r['id']] = {
                    'text': r['text'],
                    'vector_score': 0.0,
                    'bm25_score': r.get('normalised_bm25', 0.0),
                    'metadata': r['metadata'],
                }
        # Compute hybrid scores
        results = []
        for doc_id, info in combined.items():
            hybrid_score = alpha * info['vector_score'] + (1 - alpha) * info['bm25_score']
            results.append({
                'id': doc_id,
                'text': info['text'],
                'hybrid_score': hybrid_score,
                'vector_score': info['vector_score'],
                'bm25_score': info['bm25_score'],
                'metadata': info['metadata'],
            })
        # Sort by hybrid score descending and return top k
        results.sort(key=lambda x: x['hybrid_score'], reverse=True)
        return results[:k]


if __name__ == "__main__":
    # Demonstration of indexing and search
    docs = [
        {'text': 'A LGPD impõe medidas de proteção de dados para empresas.'},
        {'text': 'O Banco Central regula as fintechs e startups financeiras.'},
        {'text': 'Normas ABNT estabelecem padrões técnicos para diversos setores.'}
    ]
    rag = HybridRAGSystem()
    rag.create_collection()
    rag.index_documents(docs)
    query = "regulação de dados"
    print("\nVECTOR RESULTS\n", rag.vector_search(query))
    print("\nBM25 RESULTS\n", rag.bm25_search(query))
    print("\nHYBRID RESULTS\n", rag.hybrid_search(query))
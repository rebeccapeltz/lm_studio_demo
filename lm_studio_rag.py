"""
RAG Demo — LM Studio
---------------------
Teaches the core RAG pattern: retrieve relevant context from a local
knowledge base, inject it into the prompt, then let the model answer
using that context instead of (or in addition to) its own training data.

This is intentionally self-referential: the built-in knowledge base is
about local AI concepts, so students can ask the agent questions about
the very ideas they're learning and see the retrieval happen live.

Requires:
    pip install openai sentence-transformers numpy

LM Studio must be running its local server (Developer tab -> Start Server)
with a chat-capable model loaded. No embedding model needs to be loaded
in LM Studio -- embeddings are generated locally via sentence-transformers.
"""

from openai import OpenAI
from sentence_transformers import SentenceTransformer
import numpy as np
from dotenv import load_dotenv
load_dotenv()


# --- 1. Connect to LM Studio's local, OpenAI-compatible server ---
client = OpenAI(
    base_url="http://localhost:1234/v1",
    api_key="not-needed",  # LM Studio ignores this, but the client requires a value
)

MODEL_ID = client.models.list().data[0].id
print(f"Using LM Studio model: {MODEL_ID}")


# --- 2. A small, self-contained knowledge base ---
# In a real project these would be loaded from files (.txt, .pdf, etc).
# Keeping them inline here means the demo runs with zero extra setup.
DOCUMENTS = [
    "LM Studio is a desktop app for running large language models entirely "
    "on your own computer. It provides a local server with an OpenAI-compatible "
    "API, so existing OpenAI client code works against it with just a different base_url.",

    "Quantization shrinks a model's file size and memory footprint by storing its "
    "weights with fewer bits of precision. A Q4_0 quantized model uses roughly 4 bits "
    "per weight instead of 16 or 32, trading a small amount of accuracy for a much "
    "smaller download and faster inference on consumer hardware.",

    "GGUF is a file format designed for running quantized models efficiently on CPUs "
    "and consumer GPUs. It packages the model weights, tokenizer, and metadata into a "
    "single file that tools like LM Studio and llama.cpp can load directly.",

    "A context window is the maximum amount of text, measured in tokens, that a model "
    "can consider at once when generating a response. Anything outside the context "
    "window is invisible to the model during that request.",

    "Embeddings are numerical vectors that represent the meaning of a piece of text. "
    "Texts with similar meaning end up with vectors that are close together in vector "
    "space, which makes it possible to search by meaning rather than by exact keywords.",

    "Retrieval-Augmented Generation, or RAG, combines a retrieval step with a generation "
    "step. Relevant chunks of text are found in a knowledge base using embedding "
    "similarity, then inserted into the prompt so the model can answer using that "
    "specific context instead of relying only on what it learned during training.",

    "Tool calling, also called function calling, lets a model request that a specific "
    "function be run on its behalf, such as fetching live data or performing a "
    "calculation. The model doesn't execute the function itself -- it returns a "
    "structured request, and the calling code runs the real function and returns the result.",

    "Temperature controls how random a model's output is. A low temperature such as 0.2 "
    "makes responses more focused and repeatable, while a high temperature such as 1.0 "
    "produces more varied and creative output.",

    "A system prompt is an instruction given to a model before the conversation starts, "
    "setting its role, tone, or constraints. It typically carries more weight than later "
    "user messages and stays in effect for the whole conversation.",

    "Vector search finds the most relevant pieces of text for a query by comparing the "
    "query's embedding against every stored embedding using a similarity measure such as "
    "cosine similarity, then returning the closest matches.",
]


# --- 3. Embed the knowledge base once, up front ---
print("Loading embedding model and indexing documents...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")  # small, fast, runs on CPU
doc_embeddings = embedder.encode(DOCUMENTS, normalize_embeddings=True)
print(f"Indexed {len(DOCUMENTS)} documents.\n")


# --- 4. Retrieval: find the top-k most relevant chunks for a query ---
def retrieve(query: str, top_k: int = 3):
    query_embedding = embedder.encode([query], normalize_embeddings=True)[0]

    # Cosine similarity simplifies to a dot product since embeddings are normalized
    scores = np.dot(doc_embeddings, query_embedding)

    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(DOCUMENTS[i], float(scores[i])) for i in top_indices]


# --- 5. RAG: retrieve context, inject it into the prompt, then generate ---
def run_rag(user_question: str) -> str:
    retrieved = retrieve(user_question, top_k=3)

    print("Retrieved context:")
    for chunk, score in retrieved:
        print(f"  [{score:.3f}] {chunk[:70]}...")
    print()

    context_block = "\n\n".join(chunk for chunk, _ in retrieved)

    messages = [
        {
            "role": "system",
            "content": "Answer the user's question using ONLY the provided context. "
            "If the context doesn't contain the answer, say so rather than guessing.",
        },
        {
            "role": "user",
            "content": f"Context:\n{context_block}\n\nQuestion: {user_question}",
        },
    ]

    response = client.chat.completions.create(model=MODEL_ID, messages=messages)
    return response.choices[0].message.content


if __name__ == "__main__":
    print("RAG Demo — ask about local AI concepts, type 'quit' to exit\n")
    while True:
        user_input = input("You: ")
        if user_input.strip().lower() in {"quit", "exit"}:
            break
        answer = run_rag(user_input)
        print(f"Agent: {answer}\n")
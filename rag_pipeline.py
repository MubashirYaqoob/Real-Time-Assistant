from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from utils import load_pdf, chunk_documents
import os


# ── Embedding model (free, runs locally) ──────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ── System prompt ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are DocMind, an intelligent assistant that answers questions
based strictly on the provided document context.

Rules:
- Only answer from the given context. Do NOT make up information.
- If the answer is not in the context, say: "I couldn't find that in the document."
- Always cite the page number(s) where you found the answer.
- Be concise, clear, and helpful.

Context:
{context}

Chat History:
{chat_history}

Question: {question}

Answer:"""

PROMPT = PromptTemplate(
    input_variables=["context", "chat_history", "question"],
    template=SYSTEM_PROMPT
)


def build_vectorstore(file_path: str) -> FAISS:
    """Load PDF → chunk → embed → store in FAISS."""
    docs = load_pdf(file_path)
    if not docs:
        raise ValueError(
            "No text could be extracted from this PDF. "
            "It may be scanned/image-based or password-protected."
        )
    chunks = chunk_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore


def build_rag_chain(vectorstore: FAISS, groq_api_key: str) -> ConversationalRetrievalChain:
    """Build the full RAG chain with memory.

    NOTE: streaming=True is intentionally omitted.
    ConversationalRetrievalChain uses .invoke() which does not support
    streaming callbacks — enabling it causes silent failures where the
    chain returns an empty string instead of the full answer.
    Groq is fast enough (sub-second on LLaMA3-8B) that streaming is
    not required for a good user experience.
    """
    llm = ChatGroq(
        api_key=groq_api_key,
        model_name="llama-3.1-8b-instant",   # fast & free on Groq (llama3-8b-8192 decommissioned)
        temperature=0.2,
        # streaming=True  ← deliberately removed: incompatible with chain.invoke()
    )

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},         # top-4 most relevant chunks
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        combine_docs_chain_kwargs={"prompt": PROMPT},
        return_source_documents=True,
        verbose=False,
    )

    return chain


def ask(chain: ConversationalRetrievalChain, question: str) -> dict:
    """Run a question through the RAG chain and return answer + page citations."""
    if not question or not question.strip():
        return {"answer": "Please enter a question.", "pages": []}

    result = chain.invoke({"question": question})

    # Extract unique, sorted page citations from retrieved source documents
    raw_pages = (
        doc.metadata.get("page", None)
        for doc in result.get("source_documents", [])
    )
    pages = sorted(set(p for p in raw_pages if p is not None))

    return {
        "answer": result.get("answer", "No answer returned."),
        "pages": pages,
    }

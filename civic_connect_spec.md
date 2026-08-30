# Final Year Project Specification: Civic-Connect
**Version:** 1.0 (End-to-End Comprehensive Draft)
**Project Title:** Civic-Connect: A Multilingual RAG-Based AI Assistant for Public Welfare Schemes
**Domain:** Artificial Intelligence, Machine Learning, Natural Language Processing (NLP)
**Infrastructure Cost:** $0.00 (Zero-Budget Architecture)
**Team Size:** 5 Members

---

## 1. Executive Summary & Problem Statement
**The Problem:** Millions of eligible citizens fail to access government schemes (agricultural subsidies, healthcare benefits, educational scholarships) due to complex bureaucratic language, English-dominant documentation, and the poor searchability of massive PDF directories.
**The Solution:** Civic-Connect is an AI-powered conversational agent that bridges this information gap. By utilizing a local Retrieval-Augmented Generation (RAG) pipeline, the system processes complex documents into simple, highly accurate responses. 

---

## 2. End-to-End System Architecture

To maintain zero operational costs while avoiding system crashes during your final presentation, the architecture decouples local vector processing from cloud generation.

### 2.1. Data Ingestion & Indexing Pipeline (Local)
*   **Data Sourcing:** Scraping and downloading public policy PDFs (e.g., PM-Kisan scheme, Ayushman Bharat).
*   **Document Parsing:** Using `PyPDFLoader` to extract text from unstructured documents.
*   **Chunking:** `RecursiveCharacterTextSplitter` (chunk size ~1000, overlap ~200) to maintain contextual boundaries of policy rules.
*   **Embedding:** `HuggingFaceEmbeddings` (`all-MiniLM-L6-v2`). *Why?* Runs entirely locally on CPU, ensuring zero API costs for embeddings and keeping sensitive data local.
*   **Vector Store:** FAISS (Facebook AI Similarity Search). *Why?* FAISS operates entirely in-memory and writes locally to disk, requiring no cloud database hosting unlike Pinecone or Weaviate.

### 2.2. Retrieval & Generation Pipeline (Cloud Hybrid via LCEL)
*   **Query Router (ML Classification):** A lightweight local classifier (e.g., Scikit-Learn Random Forest or a small local NLP model) categorizes the user intent before hitting the LLM. *Why?* Prevents wasting API calls on out-of-scope or irrelevant queries.
*   **Semantic Search:** FAISS retrieves the Top-K (K=4) most relevant document chunks based on the user's query.
*   **The "Bulletproof" Generation Chain:** 
    *   Constructed using LangChain Expression Language (LCEL).
    *   **Primary LLM:** Google Gemini 2.5 Flash (Free Tier).
    *   **Strict Constraint Application:** We exclusively implement `.with_fallbacks()` for rate-limit handling.
    *   **Fallback LLM:** Groq API / Llama-3 (Free Tier). If the Primary LLM throws a `429 Resource Exhausted` error due to free-tier quotas, `.with_fallbacks()` silently reroutes the generation to the Fallback LLM, guaranteeing zero downtime.

### 2.3. User Interface
*   **Frontend:** Streamlit. *Why?* Allows Python developers to build interactive chat UIs in hours without needing JavaScript/React expertise.

---

## 3. Project Plan & Execution Roadmap

To ensure successful delivery, the project is divided into a structured timeline.

### Phase 1: Foundation & Data (Weeks 1-3)
*   Finalize 5-10 core government PDFs for the initial prototype.
*   Develop the data ingestion Python script (chunking and embedding).
*   Save the initial FAISS index locally.

### Phase 2: Core RAG & Fallback Implementation (Weeks 4-6)
*   Develop the semantic search retrieval function.
*   Build the LCEL prompt chain.
*   **Critical Path:** Implement and rigorously test the `.with_fallbacks()` routing by artificially triggering API limit errors.

### Phase 3: Frontend & UI Integration (Weeks 7-8)
*   Build the Streamlit chat interface.
*   Integrate session state to remember conversational history.
*   Ensure the UI clearly displays the *source document citations* for transparency.

### Phase 4: Evaluation & Optimization (Weeks 9-11)
*   Generate a test set of 100 common civic questions.
*   Evaluate outputs using RAGAS (Faithfulness and Answer Relevance).
*   Tune chunk sizes and retrieval K-values based on evaluation metrics.

### Phase 5: Final Viva Preparation (Week 12)
*   Freeze code.
*   Develop architecture diagrams.
*   Prepare the final project report and presentation slides.

---

## 4. Team Roles & Responsibilities

1.  **Team Leader / RAG Architect (You):** 
    *   Design the core LCEL pipelines.
    *   Implement the `.with_fallbacks()` logic and oversee LLM integrations.
    *   Manage Git version control and resolve merge conflicts.
2.  **Machine Learning Engineer:**
    *   Implement and evaluate the embedding models.
    *   Develop the pre-generation Query Router.
    *   Tune retrieval parameters (chunk sizing, overlap).
3.  **Data Engineer:**
    *   Source, clean, and process the raw PDFs.
    *   Build the automated ingestion pipeline to update the FAISS vector store.
    *   Manage document metadata (e.g., tagging documents by state or sector).
4.  **Frontend Developer:**
    *   Build the Streamlit web application.
    *   Implement error handling UI (e.g., loading spinners, clear error messages).
5.  **Data Analyst / QA Lead:**
    *   Design the evaluation datasets.
    *   Measure RAG accuracy using automated frameworks.
    *   Build a dashboard (PowerBI or Streamlit) to track testing metrics and API latency.

---

## 5. Risk Analysis & Mitigation

| Risk | Impact | Mitigation Strategy |
| :--- | :--- | :--- |
| **API Rate Limits Exhausted** | High (System Crash) | **Solved.** The mandatory use of `.with_fallbacks()` daisy-chaining multiple free APIs guarantees uptime. |
| **LLM Hallucinations** | High (Misinformation) | Strict prompt engineering ("Answer ONLY using the provided context") and quantitative testing using RAGAS Faithfulness metrics. |
| **Vector DB Scalability** | Low (For Prototype) | FAISS is sufficient for ~1M chunks locally. If expanded to millions of documents, a transition to a self-hosted Qdrant/Milvus instance would be required. |
| **Poor Retrieval on Complex Hindi/Regional Queries** | Medium | Utilize multilingual embeddings or translate user queries to English *before* the vector search, then translate the answer back. |

---

## 6. Academic Defensibility (The Viva Strategy)
During the final review, do not just demonstrate that the app works. Defend *why* you built it this way:
1.  **Cost-Efficiency as an Engineering Feature:** Explain how decoupling local compute (embeddings) from cloud compute (LLM) creates a sustainable, free architecture.
2.  **Robustness:** Walk the examiners through the LCEL fallback logic. Show them the logs of a simulated 429 error seamlessly routing to the backup model. 
3.  **Measurable Accuracy:** Present your QA Lead's RAGAS metrics proving the system does not hallucinate policy details.

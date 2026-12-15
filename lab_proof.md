# Lab Proof: Native OpenAI RAG (`rag_openai_native.py`)

## 1. Lab Goal and Changed Artifact

- ## Goal:
   Build and verify a native Retrieval-Augmented Generation (RAG) pipeline without high-level orchestration frameworks, proving that generated answers are grounded in inspectable source evidence, including evaluation and failure/limitation analysis.
  
- ## Artifacts Created/Modified:
   [`rag_openai_native.py`](./rag_openai_native.py) — Loads and chunks `source.txt` into 170 chunks, generates `(170, 1536)` embeddings via `text-embedding-3-small`, ranks chunks with NumPy cosine similarity, and generates grounded answers via `gpt-4o-mini` constrained to retrieved context, disk caching, hybrid search (vector + BM25), reranking, multi-turn memory context, and evaluation metrics.
 
  
  [`source.txt`](./source.txt) — Source knowledge base containing the EU High-Level Expert Group *Ethics Guidelines for Trustworthy AI*

## 2. Input / Run and Retrieved Evidence
- Command Executed in powershell: python rag_openai_native.py

  ## core Pipeline Summary: 
   Total chunks: 170, Embeddings shape: (170, 1536)

  ## Sample Query Input:
   What are the three components of Trustworthy AI and how do they relate to each other?

  ## Retrieved Evidence (top_k = 3):
    [score=0.7184] f is necessary but not sufficient for the achievement of Trustworthy AI. Ideally, all three components work in harmony and overlap in their operation. If, in practice, tensions arise between these components, society should endeavour to align them. These Guidelines set out a framework for achieving

    [score=0.7133] EXECUTIVE SUMMARY The aim of the Guidelines is to promote Trustworthy AI. Trustworthy AI has three components, which should be met throughout the system's entire life cycle: (1) it should be lawful, complying with all applicable laws and regulations (2) it should be ethical, ensuring adherence to et

    [score=0.7070] ms can cause unintentional harm. Each of these three components is necessary but not sufficient in itself to achieve Trustworthy AI.10 Ideally, all three work in harmony and overlap in their operation. In practice, however, there may be tensions between these elements (e.g. at times the scope and co


## 3. Final Output
============================================================
  QUESTION: What are the three components of Trustworthy AI and how do they relate to each other?

  ANSWER:
  The three components of Trustworthy AI are: (1) it should be lawful, complying with all applicable laws and regulations; (2) it should be ethical, ensuring adherence to ethical standards; and (3) it should be robust, ensuring reliability and safety. These components are necessary but not sufficient in themselves to achieve Trustworthy AI. Ideally, all three work in harmony and overlap in their operation, but in practice, there may be tensions between these elements.


   RETRIEVED CHUNKS: 3
    - score=0.7184: f is necessary but not sufficient for the achievement of Trustworthy AI. Ideally, all three components work in harmony and overlap in their ...
    - score=0.7133: EXECUTIVE SUMMARY The aim of the Guidelines is to promote Trustworthy AI. Trustworthy AI has three components, which should be met throughou...
    - score=0.7070: ms can cause unintentional harm. Each of these three components is necessary but not sufficient in itself to achieve Trustworthy AI.10 Ideal...

### Extension & Evaluation Output:

Extension run: Chunks: 133 | Embeddings: (133, 1536) | Cache hit: False

Turn 2 follow-up ("Why do tensions arise between them?"): "Tensions may arise between the components because, in practice, the scope and content of existing law might be out of step with ethical norms."

Eval metrics: {'retrieval_hit_rate': '1/2', 'abstention_accuracy': '1/1'}
  

## 4. Failure, Limitation, or Unanswered Question
   Observed Limitation (Retrieval Miss Due to Chunk Boundaries & top_k=3): When asking "What are the four ethical principles in Chapter I?", the top chunk retrieved (score=0.5960) contained the lead-in sentence ("...lists four ethical principles..."), while the actual list of principles fell in a neighboring chunk outside the top-3 window. Because the prompt enforces answering strictly from retrieved context, gpt-4o-mini returned "I don't know."—preventing hallucination, but exposing a retrieval boundary limitation (increasing k or using larger/paragraph-aware chunks would help capture the full list).

   Even after increasing chunk size to 400 characters and adding hybrid search, reranking, and top_k=4, the evaluation hit rate was 1/2 because "What are the four ethical principles in Chapter I?" still returned "I don't know."—the exact list of four principles (respect for human autonomy, prevention of harm, fairness, explicability) was not surfaced into the selected context.


## 5. Reusable Rule for Next Lab
  Rule: When a grounded RAG system returns "I don't know." on an in-scope topic, inspect the retrieved chunks and similarity scores first to distinguish true missing information from chunk-boundary or top_k truncation.
  Track retrieval hit rate and abstention accuracy on a small test set after every chunking or retrieval change, and never assume added extensions fixed a retrieval miss without checking the metrics.


# other 2 questions and outputs:
============================================================
  QUESTION: What are the four ethical principles in Chapter I?
  RETRIEVED CHUNKS: 3
  - score=0.5960: collective wellbeing. This section lists four ethical principles, rooted in fundamental rights, which must be respected in order to ensure t...
  - score=0.5829: s the ethical principles and their correlated values that must be respected in the development, deployment and use of AI systems. Key guidan...
  - score=0.5821: es the ethical principles that must be adhered to in order to ensure ethical and robust AI.  Chapter II – Realising Trustworthy AI: transla...
  - 
  ANSWER:
  I don't know.

============================================================
  QUESTION: What does the document say about the EU AI Act penalty fines?
  RETRIEVED CHUNKS: 3
  - score=0.5334: f AI systems today. Legal sources include, but are not limited to: EU primary law (the Treaties of the European Union and its Charter of Fun...
  - score=0.5172: n Human Rights), and numerous EU Member State laws. Besides horizontally applicable rules, various domain-specific rules exist that apply to...
  - score=0.5157: ts law, the EU Treaties and the EU Charter, the below families of fundamental rights are particularly apt to cover AI systems. Many of these...
  - 
  ANSWER:
  I don't know.





  ## here is the full output after running all the optional extention activities


  Step 1 OK! Total chunks: 170
Chunk 0: EXECUTIVE SUMMARY The aim of the Guidelines is to promote Trustworthy AI. Trustworthy AI has three components, which should be met throughout the system's entire life cycle: (1) it should be lawful, complying with all applicable laws and regulations (2) it should be ethical, ensuring adherence to et
Step 2 OK! Embeddings shape: (170, 1536)
Step 3 OK! Top retrieved chunks:
  [score=0.7186] f is necessary but not sufficient for the achievement of Trustworthy AI. Ideally, all three components work in harmony and overlap in their operation. If, in practice, tensions arise between these components, society should endeavour to align them. These Guidelines set out a framework for achieving
  [score=0.7129] EXECUTIVE SUMMARY The aim of the Guidelines is to promote Trustworthy AI. Trustworthy AI has three components, which should be met throughout the system's entire life cycle: (1) it should be lawful, complying with all applicable laws and regulations (2) it should be ethical, ensuring adherence to et
  [score=0.7070] ms can cause unintentional harm. Each of these three components is necessary but not sufficient in itself to achieve Trustworthy AI.10 Ideally, all three work in harmony and overlap in their operation. In practice, however, there may be tensions between these elements (e.g. at times the scope and co
============================================================
QUESTION: What are the three components of Trustworthy AI and how do they relate to each other?
RETRIEVED CHUNKS: 3
  - score=0.7186: f is necessary but not sufficient for the achievement of Trustworthy AI. Ideally, all three components work in harmony and overlap in their ...
  - score=0.7129: EXECUTIVE SUMMARY The aim of the Guidelines is to promote Trustworthy AI. Trustworthy AI has three components, which should be met throughou...
  - score=0.7070: ms can cause unintentional harm. Each of these three components is necessary but not sufficient in itself to achieve Trustworthy AI.10 Ideal...
ANSWER:
 The three components of Trustworthy AI are: (1) it should be lawful, complying with all applicable laws and regulations; (2) it should be ethical, ensuring adherence to ethical standards; and (3) it should be robust, ensuring reliability and safety. These components are necessary but not sufficient in themselves to achieve Trustworthy AI. Ideally, all three work in harmony and overlap in their operation, but in practice, there may be tensions between these elements.
============================================================
QUESTION: What are the four ethical principles in Chapter I?
RETRIEVED CHUNKS: 3
  - score=0.5960: collective wellbeing. This section lists four ethical principles, rooted in fundamental rights, which must be respected in order to ensure t...
  - score=0.5829: s the ethical principles and their correlated values that must be respected in the development, deployment and use of AI systems. Key guidan...
  - score=0.5821: three chapters, from most abstract in Chapter I to most concrete in Chapter III:  Chapter I – Foundations of Trustworthy AI: sets out the f...
ANSWER:
 I don't know.
============================================================
QUESTION: What does the document say about the EU AI Act penalty fines?
RETRIEVED CHUNKS: 3
  - score=0.5335: f AI systems today. Legal sources include, but are not limited to: EU primary law (the Treaties of the European Union and its Charter of Fun...
  - score=0.5172: n Human Rights), and numerous EU Member State laws. Besides horizontally applicable rules, various domain-specific rules exist that apply to...
  - score=0.5158: ts law, the EU Treaties and the EU Charter, the below families of fundamental rights are particularly apt to cover AI systems. Many of these...
ANSWER:
 I don't know.
Chunks: 133 | Embeddings: (133, 1536) | Cache hit: False

--- Turn 1 ---
Q: What are the four ethical principles in Chapter I?
A: I don't know.

--- Turn 2 (Memory Test) ---
Q: Why do tensions arise between them? -> Rewritten: Why do tensions arise between them?
A: Tensions may arise between the components because, in practice, the scope and content of existing law might be out of step with ethical norms.

--- Eval Metrics ---
{'retrieval_hit_rate': '1/2', 'abstention_accuracy': '1/1'}
(base) (.venv) PS C:\Users\deuts\Documents\AI-AA\lab-8.3-rag-openai-native> 
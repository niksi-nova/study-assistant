# Study Assistant RAG Chatbot

This project is a Retrieval-Augmented Generation (RAG) chatbot designed to assist students with their studies by answering questions based solely on their own course materials (PDF notes, textbooks, etc.).

##  How It Works

This chatbot combines several powerful tools to function:

### 1\. **Core Components**

| Component | Tool Used | Purpose |
| :--- | :--- | :--- |
| **Orchestration** | **LangChain** | Manages the entire RAG pipeline: document loading, chunking, and chaining the retrieval process with the LLM conversation. |
| **Embeddings** | **OpenAI Embeddings** | Converts the text chunks from your study material into dense vectors (numerical representations) that capture their semantic meaning. |
| **Vector Store** | **ChromaDB** | Stores all the generated vector embeddings. This allows the system to quickly search for relevant material given a user's query. |
| **Large Language Model (LLM)** | **OpenAI GPT-4o-mini** | The conversational engine. It takes the user's question **PLUS** the relevant chunks retrieved from ChromaDB, and uses this combined context to generate an accurate, specific answer. |

### 2\. **The RAG Process**

1.  **Load & Chunk:** The script loads all PDFs from the `archive` folder and breaks them down into smaller, manageable chunks.
2.  **Embed:** Each text chunk is converted into an embedding (vector) and stored in **ChromaDB**.
3.  **Retrieve:** When a user asks a question, the question is also converted into a vector. ChromaDB is searched for the top 4-8 text chunks whose vectors are closest to the question's vector.
4.  **Augment:** These retrieved text chunks are packaged as "context" and sent to the LLM along with the original question.
5.  **Generate:** The LLM (`gpt-4o-mini`) uses the provided context to answer the question, ensuring the response is grounded in your study materials.

##  Setup and Run

Follow these steps to download the code, set up the environment, and run the chatbot with your own study materials.

### Prerequisites

  * **Python 3.9+**
  * An **OpenAI API Key**

### Step 1: Clone the Repository

Clone this repository into a new folder on your local machine.

```bash
git clone https://github.com/niksi-nova/study-assistant.git
cd study-assistant
```

### Step 2: Organize Your Study Materials

Create a folder named **`archive`** in the root of the project directory. Place all your PDF study notes and textbooks inside this folder. You can organize them into sub-folders (e.g., `archive/semester_3_math`, `archive/4th_sem_cs`).

### Step 3: Set up the API Key

1.  Create a file named **`.env`** in the root project directory (where `chatbot.py` is).

2.  Add your OpenAI API key to the file in the following format:

    ```text
    OPENAI_API_KEY="sk-***********************************"
    ```

### Step 4: Create and Activate the Virtual Environment (venv)

It's crucial to use a virtual environment to manage dependencies.

```bash
# Create the virtual environment
python -m venv .venv

# Activate the virtual environment
# Windows (Command Prompt):
# .venv\Scripts\activate

# Windows (PowerShell):
.venv\Scripts\Activate.ps1

# macOS/Linux:
# source .venv/bin/activate
```

### Step 5: Install Dependencies

With the virtual environment activated, install all required libraries.

```bash
pip install -r requirements.txt
```

### Step 6: Run the Chatbot

Run the Python script.

  * **First Run (Slow):** The first time you run the script, it will take several minutes to read your PDFs, generate embeddings for all chunks, and save them to the local `vector_db` folder.
  * **Subsequent Runs (Fast):** After the first run, the script will detect the saved `vector_db` and load it directly, starting the chatbot in just a few seconds.

<!-- end list -->

```bash
python chatbot.py
```

The Gradio interface will launch automatically in your web browser, ready for you to ask questions about your study materials\!

-----

### ⚠️ Note on Efficiency

The project uses **persistence** with ChromaDB. This means the time-consuming embedding process only happens once. The generated embeddings are saved to the local **`vector_db`** folder. If you want to force a re-index (e.g., after adding new files), you must manually **delete the `vector_db` folder** and then rerun the script.

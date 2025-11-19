# Medical AI Chatbot

A web-based medical AI chatbot that provides diagnostic suggestions and prescription information, leveraging a RAG (Retrieval-Augmented Generation) architecture. This project features a Python FastAPI backend, a React frontend, and Supabase for user authentication and data persistence.

---
## ✨ Features

- **Conversational AI:** Utilizes OpenRouter with the Dolphin 3.0 Mistral model for intelligent medical dialogue.
- **User Authentication:** Secure user signup and login system handled by Supabase Auth.
- **Persistent Patient Profiles:** User medical data (age, conditions, etc.) is collected at signup and stored in a Supabase PostgreSQL database.
- **RAG Architecture:** Integrates a Pinecone vector database as a knowledge base to provide contextually relevant information to the LLM.
- **Web-Based UI:** A clean and modern chat interface built with React.

---
## 🛠️ Tech Stack

### Backend
- **Python 3.11+**
- **FastAPI:** For the web server framework.
- **Uvicorn:** As the ASGI server.
- **Supabase:** For the PostgreSQL database and user authentication.
- **Pinecone:** For the vector database / knowledge base.
- **OpenRouter:** As the LLM inference provider.
- **LangChain:** For orchestrating the RAG components.
- **Pydantic:** For data validation.

### Frontend
- **React**
- **Supabase-js:** For client-side authentication.

---
## 🔐 Security

This project manages API keys and other secrets using `.env` files. This is a common practice to avoid hardcoding sensitive information into the source code.

- **Backend:** The backend uses a `.env` file in the `backend` directory to store API keys for Supabase, Pinecone, and OpenRouter.
- **Frontend:** The frontend uses a `.env` file in the `frontend` directory to store the Supabase URL and anonymous key.

**Important:** These `.env` files are included in the `.gitignore` file and should **never** be committed to version control.

---
## 🚀 Setup & Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/hisham3323/medical-chatbot-webui.git
    cd medical-chatbot-webui
    ```

2.  **Set up the backend:**
    - Create and activate a Python virtual environment:
      ```bash
      python -m venv venv
      source venv/bin/activate  # On Windows: venv\Scripts\activate
      ```
    - Install dependencies:
      ```bash
      pip install -r requirements.txt
      ```
    - Create a `.env` file inside the `backend` folder and add your API keys:
      ```env
      PINECONE_API_KEY="YOUR_KEY_HERE"
      SUPABASE_URL="YOUR_URL_HERE"
      SUPABASE_KEY="YOUR_SERVICE_ROLE_KEY_HERE"
      OPENROUTER_API_KEY="YOUR_KEY_HERE"
      ```

3.  **Set up the frontend:**
    - Navigate to the `frontend` directory:
      ```bash
      cd frontend
      ```
    - Install dependencies:
        ```bash
        npm install
        ```
    - Create a `.env` file in the `frontend` folder and add your Supabase credentials. The variable names **must** be prefixed with `REACT_APP_`:
        ```env
        REACT_APP_SUPABASE_URL="YOUR_URL_HERE"
        REACT_APP_SUPABASE_ANON_KEY="YOUR_PUBLIC_ANON_KEY_HERE"
        ```

4.  **Run the application:**
    - **In one terminal**, run the backend server:
      ```bash
      cd backend
      uvicorn chat_server:app --reload --host 0.0.0.0 --port 5000
      ```
    - **In another terminal**, run the frontend development server:
        ```bash
        cd frontend
        npm start
        ```

5.  Open your web browser and navigate to `http://localhost:3000` to use the application.

![conv](https://socialify.git.ci/mfmezger/conversational-agent-langchain/image?description=1&font=Inter&language=1&name=1&owner=1&pattern=Charlie%20Brown&stargazers=1&theme=Dark)

[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/charliermarsh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
<a href="https://github.com/psf/black"><img alt="Code style: black" src="https://img.shields.io/badge/code%20style-black-000000.svg"></a>
[![prek](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/j178/prek/master/docs/assets/badge-v0.json)](https://github.com/j178/prek)

# Conversational RAG Agent
This is a Rest-Backend for a Conversational Agent, that allows you to embed Documents, search for them using Semantic Search, to QA based on Documents and do document processing with Large Language Models.

![UI](resources/ui.png)


## Table of Contents
- [Conversational RAG Agent](#conversational-rag-agent)
  - [Table of Contents](#table-of-contents)
  - [LLMs and Backend Providers](#llms-and-backend-providers)
  - [Quickstart](#quickstart)
  - [Project Description](#project-description)
  - [OpenAI-compatible API subset](#openai-compatible-api-subset)
  - [What is RAG?](#what-is-rag)
  - [Tracing](#tracing)
  - [Semantic Search](#semantic-search)
    - [Hybrid Search](#hybrid-search)
  - [Architecture](#architecture)
  - [Installation \& Development Backend](#installation--development-backend)
    - [Load Demo Data](#load-demo-data)
  - [Development Frontend](#development-frontend)
  - [Qdrant API Key](#qdrant-api-key)
  - [Testing the API](#testing-the-api)
  - [Star History](#star-history)


## LLMs and Backend Providers

I have decided to stop creating different services for different provider and switching to LiteLLM which allows to use basically every provider you want.

Some providers i would recommend are:

- [Cohere](https://cohere.com/) Awesome models and great free tier.
- [Ollama](https://ollama.com/) If you want to keep your data your data.
- [Google AI Studio](https://aistudio.google.com) The Google Integration that is not really suited for enterprise but perfect for everybody else.

> [!NOTE]
> The `EmbeddingManagement` class in `src/agent/backend/services/embedding_management.py` contains placeholders for Google and OpenAI embedding providers. These are intended as extension points for you to implement if you wish to use these specific providers directly.


## Quickstart
To run the complete system with docker use this command:

```bash
git clone https://github.com/mfmezger/conversational-agent-langchain.git
cd conversational-agent-langchain
```


Create a .env file from the `template.env` and set the necessary API Keys.
Absolutely necessary are:
- GEMINI_API_KEY
- COHERE_API_KEY



Then start the system with
```bash
  docker compose up -d
```

| Service               | URL                               |
| --------------------- | --------------------------------- |
| **API Documentation** | `http://127.0.0.1:8001/docs`      |
| **Frontend**          | `http://localhost:8501`           |
| **Qdrant Dashboard**  | `http://localhost:6333/dashboard` |
| **Phoenix Dashboard** | `http://localhost:6006`           |




## Project Description
This project is a conversational rag agent that uses Google Gemini Large Language Models to generate responses to user queries. The agent also includes a vector database and a REST API built with FastAPI.

## OpenAI-compatible API subset

The backend exposes `POST /v1/chat/completions` and `POST /v1/responses` for clients that use the OpenAI HTTP contract. Both endpoints support non-streaming and SSE streaming and run the same LangGraph RAG pipeline as `/rag`.

Configure the public model alias and collection independently:

```bash
OPENAI_COMPATIBLE_MODEL=rag
QDRANT_COLLECTION_NAME=default
```

The request `model` must equal `OPENAI_COMPATIBLE_MODEL`. It never selects a Qdrant collection; retrieval always uses the server-controlled `QDRANT_COLLECTION_NAME`.

Supported subset:

- Chat Completions: `model`, `messages`, and `stream`; messages use string `content`, `user`/`assistant` roles, and end with a `user` message.
- Responses: `model`, `input`, and `stream`; input is either a string or the same text-message history subset.
- Text answers only. Successful Chat streams terminate with `[DONE]`; successful Responses streams terminate after `response.completed`. Mid-stream failures emit SDK-compatible error events without a success terminator.
- OpenAI-style error envelopes for invalid `/v1` requests. Because the RAG graph does not provide reliable token totals, Chat usage is omitted and Responses usage is `null`.

Unsupported fields are rejected rather than ignored. This includes system/developer/tool messages, `instructions`, tools and function calling, multimodal content, structured outputs, previous-response or conversation state, sampling/token controls, storage, and metadata. The compatibility responses contain the generated answer, not the RAG citation metadata available from `/rag`.

For the Python SDK, set `base_url` to the backend's `/v1` URL and use the configured alias as `model`.

## What is RAG?
Retrieval-Augmented Generation (RAG) is a technique that enhances Large Language Models (LLMs) by providing them with relevant information from an external knowledge base. Instead of relying solely on its pre-trained knowledge, the model retrieves specific documents related to the user's query and uses them as context to generate more accurate, up-to-date, and domain-specific responses. This approach reduces hallucinations and allows the model to answer questions about private or proprietary data.



Features
- Uses Large Language Models to generate responses to user queries.
- Includes a vector database to store and retrieve information.
- Provides a REST API built with FastAPI for easy integration with other applications.
- Has a basic GUI.
- Includes Phoenix Tracing for observability.
- **Reranking support** with Cohere and FlashRank providers.
- Fast, Rust-native git hooks using [prek](https://prek.j178.dev/) for code quality checks.

## Reranking Configuration

Reranking improves retrieval quality by re-scoring documents after initial retrieval. Two providers are supported:

| Provider    | Description                                   | Requires API Key       |
| ----------- | --------------------------------------------- | ---------------------- |
| `cohere`    | Cohere Rerank API (cloud-based, high quality) | Yes (`COHERE_API_KEY`) |
| `flashrank` | FlashRank (local, fast, privacy-friendly)     | No                     |
| `none`      | Disabled (default)                            | No                     |

Add these to your `.env` file:

```bash
# Reranking
RERANK_PROVIDER=cohere          # Options: "cohere", "flashrank", "none"
RERANK_TOP_K=5                  # Number of documents to keep after reranking

# Retrieval
RETRIEVAL_K=10                  # Documents to retrieve initially
RETRIEVAL_K_RETRY=20            # Documents to retrieve on retry
```

> [!TIP]
> For best results, set `RETRIEVAL_K` higher than `RERANK_TOP_K` so the reranker has more candidates to choose from.

## Tracing
This project uses [Phoenix](https://github.com/Arize-AI/phoenix) for tracing and observability. It allows you to monitor the execution of your RAG pipeline, inspect retrieved documents, and debug the generation process.

![Tracing](resources/tracing.png)



## Semantic Search
![Semantic Search Architecture](resources/search_flow.png)

Semantic search is an advanced search technique that aims to understand the meaning and context of a user's query, rather than matching keywords. It involves natural language processing (NLP) and machine learning algorithms to analyze and interpret user intent, synonyms, relationships between words, and the structure of content. By considering these factors, semantic search improves the accuracy and relevance of search results, providing a more intuitive and personalized user experience.

### Updating Documents

A document is identified by its file name within a collection. Uploading a file that is already there fails with `409` and changes nothing, unless you pass `replace=true`. The old version is then removed after the new one is stored, so it stays searchable if the upload fails.

The response says for each file what happened (`outcomes`): `added`, `replaced`, `kept_old_version` (the new file has no text, so the old version is **still searchable**) or `no_text`. To remove a document, delete it instead of uploading an empty one.

The API does not know who uploaded a document. Whoever can upload to a collection can replace everything in it, so give people who must not replace each other's documents separate collections and restrict access to them in front of the API.

### Hybrid Search

For Hybrid Search the BM25 FastEmbed from Qdrant is used.

## Architecture
![Semantic Search Architecture](resources/Architecture.png)

## Installation & Development Backend

On Linux or Mac you need to adjust your /etc/hosts file to include the following line:

```bash
127.0.0.1 qdrant
```

First install Python Dependencies:

You need to install uv if you want to use it for syncing the requirements.lock file. [UV Installation](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv sync
```

### Load Demo Data

In src/agent/scripts use the load dummy data script to load some example data in the rag.


Start the complete system with:

```bash
docker compose up -d
```

To run the Qdrant Database local just run:

```bash
docker compose up qdrant
```


To run the Backend use this command in the root directory:

```bash
make start_backend
```

To run the tests you can use this command:

```bash
uv run coverage run -m pytest -o log_cli=true -vvv tests
```

## Development Frontend

The SolidJS 2 UI is a reading room: the documents of a collection stand on a shelf, and answers link every sentence to the passages it cites. Sentences without a citation stay dark. The highlighted sentence inside a passage is a guess based on shared words. It needs Node.js 22.12+ and npm. From the repository root:

```bash
npm ci --prefix frontend
make start_frontend
```

Open `http://localhost:8501`. Start FastAPI in another terminal with `make start_backend` (port 8001), or set `BACKEND_URL` for Vite. Docker serves the built UI through nginx and proxies the upload, streaming and read-only collection endpoints to the agent. Conversations are kept in memory until the page reloads. Switching the collection starts a new one.

To verify the frontend without API keys: `cd frontend && npm run build && npx playwright install chromium && npm test`.


## Qdrant API Key
To use the Qdrant API you need to set the correct parameters in the .env file.
QDRANT_API_KEY is the API key for the Qdrant API.
And you need to change it in the qdrant.yaml file in the config folder.


## Testing the API
To Test the API i would recommend [Bruno](https://www.usebruno.com/). The API Requests are store in ConvAgentBruno folder.


## Star History

<a href="https://star-history.com/#mfmezger/conversational-agent-langchain&Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=mfmezger/conversational-agent-langchain&type=Date&theme=dark" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=mfmezger/conversational-agent-langchain&type=Date" />
    <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=mfmezger/conversational-agent-langchain&type=Date" />
  </picture>
</a>

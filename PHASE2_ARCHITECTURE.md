# FinRaG Phase 2 — Cloud Architecture, Containerization, FastAPI & CI/CD

## 1. Cloud Architecture Diagram (AWS + Docker Compose + GitHub Actions)

An upload-ready vector diagram is also saved at [finrag_aws_architecture.svg](file:///d:/Semester%2011/MLOPs/finrag_aws_architecture.svg).

```mermaid
flowchart LR
    subgraph Dev["Developer & Source Control"]
        DEV["Developer (Git + DVC Push)"]
        GH["GitHub Repository (Code, Dockerfile, dvc.lock)"]
    end

    subgraph ExternalStores["External Artifact & Model Stores"]
        DAGS["DagsHub S3 Remote (DVC Raw & Processed 10-K Chunks/Embeddings)"]
        HF["Hugging Face Hub (MiniLM-L6-v2 & Qwen2.5-0.5B-Instruct)"]
    end

    subgraph CICD["GitHub Actions CI/CD Pipeline"]
        CI["CI Job: Python 3.13 + pgvector Service (Unit Tests & Compose Check)"]
        CD["CD Job: Docker Build & Push + SSH Deploy"]
    end

    subgraph AWS["AWS Cloud Infrastructure (VPC)"]
        ECR["Amazon ECR (Container Registry: finrag-api:latest)"]

        subgraph EC2["Amazon EC2 Instance (Ubuntu + Docker Compose)"]
            API["FastAPI Inference Container (app.py on Port 8000)"]
            DB[("PostgreSQL 17 + pgvector Container (4,096 Indexed Chunks on Port 55432)")]
            MLF["MLflow Tracking & Registry Container (SQLite + Artifacts on Port 5000)"]
            VOL["Persistent Docker Volumes (pgdata, model_cache, mlflow_data)"]
        end
    end

    subgraph Clients["Live Service Consumers"]
        USER["End Users & Graders (Browser UI / & Swagger /docs)"]
        REST["API Clients (POST /search, /answer, /compare, /agent/compare)"]
    end

    DEV -->|"git push main"| GH
    DEV -->|"dvc push"| DAGS
    GH -->|"Triggers Workflow"| CI
    CI -->|"Passes Tests"| CD
    CD -->|"Push Docker Image"| ECR
    CD -->|"SSH: docker compose pull & up -d"| EC2
    ECR -->|"Pull finrag-api:latest"| EC2

    API <-->|"SQL + Vector Cosine & GIN Keyword Search"| DB
    API -->|"DVC Pull 10-K Artifacts"| DAGS
    API -->|"Download Model Checkpoints"| HF
    API -->|"Log Runs & Model Versions"| MLF
    DB --- VOL
    API --- VOL
    MLF --- VOL

    USER -->|"HTTP :8000 (/ & /docs)"| API
    REST -->|"JSON REST (:8000)"| API
```

### Component Interactions Summary
1. **Data & Model Stores**:
   - **DagsHub S3 (DVC Remote)** stores the versioned SEC Form 10-K filings (`data/raw/`) and precomputed 384-dimensional embeddings (`data/processed/filing_chunks.jsonl` and `filing_embeddings.npz`), pinned by MD5 hashes in `dvc.lock`.
   - **Hugging Face Hub** provides the pinned checkpoints for `sentence-transformers/all-MiniLM-L6-v2` (retriever encoder) and `Qwen/Qwen2.5-0.5B-Instruct` (RAG generator & LangGraph tool router), cached inside the persistent `model_cache` Docker volume.
2. **CI/CD Automation (GitHub Actions)**:
   - **Continuous Integration (`ci-test-and-validate`)**: On every push or pull request, spins up a `pgvector/pgvector:0.8.2-pg17` service container, installs dependencies, runs `python -m unittest discover -s tests -v`, validates `docker compose config`, and verifies the `Dockerfile` build.
   - **Continuous Deployment (`cd-deploy-aws`)**: On push to `main`, authenticates with AWS IAM, builds and pushes `finrag-api:<sha>` and `finrag-api:latest` to **Amazon ECR**, then connects to **Amazon EC2** over SSH to pull the latest image and run `docker compose up -d`, followed by a live `/health` verification loop.
3. **Multi-Container Runtime (Docker Compose on AWS EC2)**:
   - **`db` (`pgvector/pgvector:0.8.2-pg17`)**: Stores the 4,096 filing chunks with an HNSW cosine vector index (`finrag_chunks_cosine_idx`) and a PostgreSQL GIN full-text index (`finrag_chunks_text_idx`).
   - **`api` (`FastAPI + Uvicorn`)**: Waits for `db` healthcheck, auto-indexes the 4,096 chunks on startup (`FINRAG_AUTO_INDEX=1`), and serves the interactive Web UI (`/`), OpenAPI docs (`/docs`), and REST inference endpoints on port `8000`.
   - **`mlflow` (`MLflow Server`)**: Exposes experiment tracking and the `FinRaG-MiniLM` model registry on port `5000`.

---

## 2. FastAPI Inference Server Endpoints ([app.py](file:///d:/Semester%2011/MLOPs/FinRaG-main/FinRaG-main/app.py))

| Method & Path | Purpose | Example Payload / Notes |
| :--- | :--- | :--- |
| `GET /` | Interactive Web UI | Browser dashboard for RAG Q&A, passage search, and LangGraph agent comparison |
| `GET /docs` | Swagger OpenAPI UI | Interactive documentation to test all endpoints live |
| `GET /health` | System & DB Healthcheck | Reports `database_connected`, `indexed_chunks` (4,096), and model configuration |
| `POST /index` | Rebuild pgvector Index | Loads `data/processed/filing_chunks.jsonl` & `filing_embeddings.npz` into PostgreSQL |
| `POST /search` | Vector or Hybrid RRF Search | `{"question": "What was Microsoft's total revenue in fiscal 2024?", "ticker": "MSFT", "year": 2024, "top_k": 5, "mode": "hybrid"}` |
| `POST /answer` | Cited RAG Generation (Qwen2.5) | `{"question": "What was Microsoft's total revenue in fiscal 2024?", "ticker": "MSFT", "year": 2024, "top_k": 1, "mode": "vector"}` |
| `POST /compare` | Direct Revenue Comparison | `{"tickers": ["AAPL", "MSFT"], "from_year": 2023, "to_year": 2024}` |
| `POST /agent/compare` | LangGraph Researcher-Verifier | `{"tickers": ["AAPL", "MSFT"], "from_year": 2023, "to_year": 2024}` (returns pass-by-pass agent trace + verified citations) |

---

## 3. Running Locally (FastAPI Direct or Docker Compose)

### Option A: Run FastAPI directly in your `.venv` (with your existing `finrag-pgvector` container)
```powershell
Set-Location "D:\Semester 11\MLOPs\FinRaG-main\FinRaG-main"
$env:Path = "$PWD\.venv\Scripts;$env:Path"
$env:FINRAG_DATABASE_URL = 'postgresql://finrag:finrag@127.0.0.1:55432/finrag'
$env:FINRAG_AUTO_INDEX = '1'

python -m uvicorn app:app --host 127.0.0.1 --port 8000
```
Then open:
- **Interactive Web UI**: http://127.0.0.1:8000/
- **Swagger OpenAPI Docs**: http://127.0.0.1:8000/docs
- **Healthcheck**: http://127.0.0.1:8000/health

### Option B: Run the full multi-container stack with Docker Compose
*(If `finrag-pgvector` is already running as a standalone container from Phase 1, stop/remove it first with `docker rm -f finrag-pgvector` so port `55432` is free for Compose.)*
```powershell
Set-Location "D:\Semester 11\MLOPs\FinRaG-main\FinRaG-main"
docker compose up --build -d
```
- FastAPI UI & API: http://127.0.0.1:8000
- MLflow UI: http://127.0.0.1:5000

---

## 4. Deploying Live on AWS (ECR + EC2 + GitHub Actions)

1. **Launch an AWS EC2 Instance**:
   - **AMI**: Ubuntu 24.04 LTS (`t3.medium` or `t2.medium` recommended for CPU inference with PyTorch + MiniLM + Qwen2.5-0.5B; add 2–4 GB swap if using `t3.small`/`t2.micro`).
   - **Security Group Inbound Rules**:
     - `22` (SSH) from your IP / GitHub Actions
     - `8000` (Custom TCP) from `0.0.0.0/0` (Live FastAPI endpoint & Web UI)
     - `5000` (Custom TCP) from your IP (optional MLflow UI)
   - **Install Docker & AWS CLI on EC2**:
     ```bash
     sudo apt-get update && sudo apt-get install -y docker.io docker-compose-v2 awscli
     sudo usermod -aG docker ubuntu
     ```
2. **Add GitHub Repository Secrets** (**Settings → Secrets and variables → Actions**):
   - `AWS_ACCESS_KEY_ID`: Your AWS access key
   - `AWS_SECRET_ACCESS_KEY`: Your AWS secret key
   - `AWS_SESSION_TOKEN`: *(Optional, required only if using AWS Academy / Learner Lab temporary credentials)*
   - `EC2_HOST`: Public IPv4 or DNS of your EC2 instance (e.g., `ec2-xx-xx-xx-xx.compute-1.amazonaws.com`)
   - `EC2_USER`: `ubuntu`
   - `EC2_SSH_KEY`: Contents of your `.pem` private key
   - `DAGSHUB_TOKEN`: Your DagsHub token so DVC data pulls automatically
3. **Push to `main`**:
   - GitHub Actions runs [ci-cd.yml](file:///d:/Semester%2011/MLOPs/FinRaG-main/FinRaG-main/.github/workflows/ci-cd.yml), executes the test suite, builds and pushes the image to Amazon ECR, deploys the Docker Compose stack to EC2, and verifies `http://<EC2_HOST>:8000/health`.
   - Your **Live Service Endpoint** is publicly accessible at:
  - **Interactive Web UI:** http://3.27.26.65:8000/
  - **Swagger OpenAPI Docs:** http://3.27.26.65:8000/docs
  - **Live Healthcheck JSON:** http://3.27.26.65:8000/health


# OpsPilot AI

### AI-Powered Supply Chain Intelligence Platform

An end-to-end Data Engineering, Machine Learning,
Generative AI, and MLOps platform designed to transform
historical e-commerce data into actionable supply chain
intelligence.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![SQL](https://img.shields.io/badge/SQL-Database-blue)
![AWS](https://img.shields.io/badge/AWS-EC2-orange)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2)
![FastAPI](https://img.shields.io/badge/FastAPI-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B)
![Tests](https://img.shields.io/badge/Local_Tests-133_Passed-success)
![Status](https://img.shields.io/badge/AWS_Demo-Validated-success)

---

## 1. Project Overview

OpsPilot AI bridges the gap between raw operational data
and business decision-making.

The platform integrates data ingestion, analytical
processing, demand forecasting, inventory risk assessment,
retrieval-augmented generation (RAG), and model lifecycle
management into a unified engineering solution.

It demonstrates how organizations can use data and AI
to support supply chain decisions while maintaining
traceability, reliability, and human oversight.

## 2. Business Problem

Supply chain teams frequently face challenges such as:

- Fragmented operational data
- Limited visibility into future customer demand
- Unexpected inventory shortages
- Inefficient replenishment decisions
- Manual interpretation of business policies
- Difficulty monitoring machine learning performance

OpsPilot AI addresses these challenges by connecting
historical sales data, predictive models, inventory
analytics, and policy-grounded AI recommendations.

## 3. Key Results

| Metric | Result |
|---|---:|
| Historical delivered orders analyzed | 96,478 |
| Historical units analyzed | 110,197 |
| Forecast error reduction vs. baseline | 40.3% |
| Automated local Docker tests passed | 133/133 |
| Local AI evaluation cases passed | 12/12 |
| AWS dependency checks passed | 6/6 |
| AWS application services deployed | 4 |
| Forecast horizon | Up to 30 days |

The forecast improvement represents relative WAPE
reduction against a weekly naive baseline across two
historical 30-day backtesting windows.

These results are based on historical data and synthetic
inventory, not measured commercial outcomes.

## 4. System Architecture

```mermaid
flowchart TD
    A[Olist Historical Data] --> B[Python ETL]
    B --> C[DuckDB Analytical Database]
    C --> D[SQL Transformations]
    D --> E[Feature Engineering]
    E --> F[Model Training]
    F --> G[MLflow Experiment Tracking]
    G --> H[Model Registry and Quality Gates]
    H --> I[Champion Model]
    I --> J[Demand Forecasting]
    J --> K[Inventory Risk Engine]
    L[Synthetic Inventory] --> K

    M[Business Policy Documents] --> N[Document Processing]
    N --> O[Embedding Model]
    O --> P[ChromaDB Vector Database]

    C --> Q[AI Agent and Business Tools]
    K --> Q
    P --> Q
    R[Qwen 2.5 via Ollama] --> Q

    J --> S[FastAPI]
    K --> S
    Q --> S

    C --> T[Streamlit Dashboard]
    J --> T
    K --> T
    Q --> T

    I --> U[Drift Monitoring]
    U --> V[Challenger Model Evaluation]
    V --> H
```

The application was containerized with Docker and
demonstrated on AWS EC2 using persistent EBS storage.

## 5. Technology Stack

| Layer | Technologies |
|---|---|
| Programming | Python, SQL |
| Data Engineering | Pandas, DuckDB, ETL |
| Data Storage | DuckDB, CSV |
| Machine Learning | Scikit-learn, NumPy |
| Experiment Tracking | MLflow |
| Model Governance | Model Registry, Quality Gates |
| Generative AI | Qwen 2.5, Ollama |
| Embeddings | Nomic Embed Text |
| Vector Database | ChromaDB |
| AI Architecture | RAG, Tool Calling |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | Streamlit |
| Testing | Pytest |
| Containerization | Docker, Docker Compose |
| CI | GitHub Actions |
| Cloud | AWS EC2, EBS, SSH |

## 6. Data Engineering Pipeline

The data engineering layer transforms historical
e-commerce records into structured analytical datasets.

### Pipeline responsibilities

- Ingest historical Olist e-commerce datasets
- Validate and transform source records
- Integrate relational datasets using SQL
- Build analytical tables in DuckDB
- Aggregate daily product-category demand
- Generate machine learning features
- Prepare datasets for downstream analytics
- Generate synthetic inventory scenarios

Historical delivered sales are used as a proxy for demand.

## 7. Machine Learning and Demand Forecasting

The forecasting system predicts daily demand for the
Health and Beauty product category.

### Feature Engineering

- Lag features: 1, 7, 14, and 28 days
- Rolling averages: 7 and 28 days
- Day of week
- Month
- Weekend indicator

Lagged and shifted rolling features prevent the direct
use of future observations during prediction.

### Model Comparison

Models were evaluated using chronological training,
validation, and test splits.

| Model | Validation MAE | Validation WAPE |
|---|---:|---:|
| Linear Regression | 5.75 | 23.76% |
| Random Forest | 6.09 | 25.18% |
| Gradient Boosting | 6.81 | 28.15% |
| Weekly Naive Baseline | 7.40 | 30.56% |

Linear Regression was selected because it achieved
the strongest validation performance.

### Recursive 30-Day Backtesting

| Model | WAPE |
|---|---:|
| Weekly Naive Baseline | 54.68% |
| Champion Model | 32.64% |

Relative WAPE reduction: 40.3%.

The one-day validation metrics and recursive 30-day
backtesting metrics represent different evaluation
settings and should not be compared directly.

## 8. Inventory Intelligence

The inventory engine converts demand forecasts into
operational recommendations.

It calculates:

- Projected inventory levels
- Reorder points
- Lead-time demand
- Stockout dates
- Inventory risk classifications
- Recommended replenishment quantities
- Estimated procurement costs

### Example Business Scenario

| Metric | Value |
|---|---:|
| Current inventory | 350 units |
| Predicted 30-day demand | 597.99 units |
| Safety stock | 100 units |
| Supplier lead time | 14 days |
| Reorder point | 385 units |
| Recommended replenishment | 348 units |
| Estimated procurement cost | BRL 12,180 |
| Risk classification | HIGH |

This example represents a historical simulation using
synthetic inventory.

## 9. Generative AI and RAG

OpsPilot AI includes a business assistant that combines
structured analytical data with unstructured policy
documents.

### AI Components

- Qwen 2.5 3B language model
- Ollama inference runtime
- Nomic Embed Text embedding model
- ChromaDB vector storage
- Semantic document retrieval
- Business intelligence tools
- Deterministic business reasoning
- Policy-based decision safeguards

### Knowledge Base

The assistant retrieves information from:

- Inventory policies
- Procurement policies
- Supplier contracts
- Risk management policies

### Example Questions

- What is our current inventory position?
- What is the predicted demand for the next 30 days?
- How many units should we reorder?
- What is the estimated procurement cost?
- Who must approve the purchase?
- Why is safety stock important?

The assistant provides advisory recommendations.
It cannot authorize or execute purchases.

## 10. MLOps and Model Governance

The machine learning lifecycle is managed using MLflow.

### Implemented Capabilities

- Experiment tracking
- Parameter and metric logging
- Model artifact management
- Model versioning
- Champion and candidate aliases
- Automated model quality gates
- Controlled model promotion
- Rollback testing
- Forecast lineage
- Deployment audit history

### Model Lifecycle

```mermaid
flowchart LR
    A[Train Models] --> B[Evaluate]
    B --> C[Register Candidate]
    C --> D{Quality Gates}
    D -->|Pass| E[Approve Promotion]
    D -->|Fail| F[Reject Candidate]
    E --> G[Champion Model]
    G --> H[Inference]
    H --> I[Monitoring]
    I --> J[Retraining Assessment]
    J --> A
```

Model promotion requires explicit approval.
Retraining does not automatically replace the champion.

## 11. Monitoring and Retraining

The monitoring layer evaluates:

- Data quality
- Feature distribution drift
- Prediction distribution drift
- Historical forecasting performance
- Retraining eligibility

Population Stability Index (PSI) is used to identify
distribution changes.

During historical replay, demand-related drift triggered
a retraining recommendation. However, the evaluated
challenger models did not outperform the existing
champion sufficiently.

The system retained the champion rather than deploying
an inferior model.

## 12. REST API

FastAPI exposes application capabilities through
structured REST endpoints.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Application health |
| GET | /ready | Dependency readiness |
| GET | /sales/metrics | Sales KPIs |
| GET | /sales/categories | Category analytics |
| GET | /inventory/risk | Inventory risk |
| GET | /inventory/summary | Inventory summary |
| GET | /inventory/recommendations | Replenishment advice |
| GET | /forecast/summary | Forecast overview |
| GET | /forecast/daily | Daily predictions |
| GET | /forecast/lineage | Forecast provenance |
| GET | /models/champion | Active model |
| GET | /models/versions | Model versions |
| POST | /predict | On-demand prediction |
| POST | /assistant/query | Business AI assistant |
| GET | /monitoring/summary | Monitoring overview |
| GET | /monitoring/drift | Drift metrics |
| GET | /monitoring/performance | Performance metrics |
| GET | /retraining/status | Retraining decision |

### Example Prediction Request

```json
{
  "category": "health_beauty",
  "horizon": 7
}
```

### Example Prediction Result

```json
{
  "model_version": "1",
  "forecast_days": 7,
  "total_predicted_demand": 146.1,
  "average_daily_demand": 20.87,
  "published": false
}
```

Interactive API documentation is provided through Swagger.

## 13. Application Dashboard

The Streamlit application includes four primary modules:

### Executive Dashboard

Historical sales metrics and category-level analytics.

### Demand Forecasting

Daily demand predictions and future demand projections.

### Inventory Intelligence

Stockout risk, inventory projections, and replenishment
recommendations.

### AI Assistant

Natural language interaction with business data and
policy documents.

Additional dashboards support AI evaluation and
model monitoring.

## 14. Testing and Evaluation

The project includes automated tests covering:

- Business logic
- Inventory calculations
- Policy enforcement
- Document retrieval
- AI agent behavior
- API validation
- Model inference
- Retraining orchestration

### Validation Results

| Validation | Result |
|---|---|
| Local Docker test suite | 133 tests passed |
| Local AI golden dataset | 12/12 passed |
| GitHub Actions CI | Passed |
| AWS dependency readiness | 6/6 healthy |
| AWS prediction endpoint | Passed |
| AWS inventory assistant | Passed |
| AWS generative RAG demonstration | Passed |

The GitHub Actions workflow builds the Docker image,
verifies core imports, and runs a selected independent
unit-test suite.

The complete local integration suite is broader than
the CI test subset.

## 15. AWS Cloud Deployment

The application was successfully demonstrated on
an AWS EC2 Linux instance.

```mermaid
flowchart TD
    A[Developer Workstation] --> B[GitHub Repository]
    B --> C[GitHub Actions CI]
    A -->|Secure Project Transfer| D

    subgraph AWS
        D[EC2 Ubuntu Instance]
        D --> E[Docker Compose]
        E --> F[FastAPI]
        E --> G[Streamlit]
        E --> H[MLflow]
        E --> I[Ollama]
        J[EBS Persistent Storage]
        J --- F
        J --- G
        J --- H
        J --- I
    end

    K[Browser] -->|SSH Tunnel| D
```

### Cloud Configuration

- Ubuntu 24.04 LTS
- EC2 instance with 2 vCPUs and 8 GiB RAM
- 30 GiB EBS storage
- Four containerized application services
- Private service access through SSH port forwarding
- AWS budget alerts

Cloud validation confirmed successful database access,
model inference, registry access, document retrieval,
and generative AI responses.

The EC2 instance was stopped after validation to
minimize compute costs.

This is a private demonstration deployment, not an
always-on public production service.

## 16. Repository Structure

```text
opspilot-ai/
├── .github/
│   └── workflows/
│       └── ci.yml
├── app/
│   ├── dashboard.py
│   ├── evaluation_dashboard.py
│   └── monitoring_dashboard.py
├── docs/
│   └── knowledge_base/
├── src/
│   ├── ai/
│   ├── api/
│   ├── evaluation/
│   ├── ingestion/
│   ├── intelligence/
│   ├── ml/
│   ├── mlops/
│   ├── rag/
│   └── transformation/
├── tests/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

Runtime datasets, model artifacts, databases, and
generated reports are excluded from version control.

## 17. Getting Started

### Prerequisites

- Python 3.14
- Docker and Docker Compose
- Ollama
- Olist Brazilian E-Commerce Dataset
- Initialized analytical database
- Trained and registered forecasting model
- Indexed business policy documents

### Install Dependencies

```bash
git clone https://github.com/husnabayraktarr/opspilot-ai.git
cd opspilot-ai

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### Download AI Models

```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

### Build the Docker Image

```bash
docker build -t opspilot-ai:1.0 .
```

### Start the Application

Once the required data, model artifacts, knowledge
base, and supporting MLflow and Ollama services
have been initialized:

```bash
docker compose up -d
```

| Service | Local Address |
|---|---|
| Dashboard | http://localhost:8511 |
| Swagger API | http://localhost:8001/docs |
| MLflow | http://localhost:5000 |

A fresh clone is not yet a one-command deployment.
Runtime data initialization and model preparation
are required.

## 18. Engineering Decisions

| Decision | Rationale |
|---|---|
| DuckDB | Lightweight analytical SQL processing |
| Linear Regression | Best measured validation performance |
| MLflow | Reproducible experiments and model governance |
| RAG | Ground AI responses in business documents |
| Deterministic business logic | Reliable numerical recommendations |
| FastAPI | Structured, validated service interfaces |
| Docker | Consistent execution environments |
| AWS EC2 | Controlled cloud demonstration |
| Human approval | Prevent unauthorized business actions |

## 19. Limitations and Future Improvements

- Historical sales are a proxy for actual demand.
- Inventory and procurement scenarios are synthetic.
- Forecasting currently supports one product category.
- Historical backtesting is not live production validation.
- The AI evaluation dataset contains a limited number
  of curated questions.
- CPU-based LLM inference can introduce latency.
- Production-scale load testing has not been performed.
- Public authentication and high-availability infrastructure
  are outside the current demonstration scope.
- Full automated initialization from a fresh clone
  remains a future improvement.

Potential extensions include distributed data processing,
managed cloud storage, workflow orchestration, and
multi-category forecasting.

## 20. Data Source

Brazilian E-Commerce Public Dataset by Olist:

https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

The project uses historical e-commerce records for
educational and engineering demonstration purposes.

## 21. Author

**Husna Bayraktar**

Data Engineer | Cloud Data Platforms | Applied AI & ML

Master's in Informatics — Cloud Computing  
Northeastern University

Background in Industrial Engineering, Data Engineering,
Cloud Computing, Machine Learning, and Business Operations.

GitHub: https://github.com/husnabayraktarr

---

OpsPilot AI demonstrates the integration of data
engineering, predictive analytics, applied AI, and
cloud infrastructure to support business decisions
through reliable and traceable engineering systems.

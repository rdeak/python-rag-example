## Uses
- nomic-embed-text-v1.5 model

```
/
├── src/
│   ├── domain/          # 🧠 The "Inside": Business logic & Models
│   │   ├── models.py    # Pure Python objects (no SQLAlchemy/Pydantic)
│   │   └── services.py  # Business rules
│   │
│   ├── application/     # 🏗️ The "Inside": Orchestration
│   │   ├── ports/       # Abstract Interfaces (ABC/Protocols)
│   │   └── use_cases/   # Logic that coordinates the ports
│   │
│   └── adapters/        # 🔌 The "Outside": Implementations
│       ├── entrypoints/ # Driving: FastAPI, Flask, CLI
│       └── persistence/ # Driven: Postgres, SQL Alchemy, Redis
│
├── tests/                   # 🧪 Tests for each layer
└── pyproject.toml           # ⚙️ Project configuration
```
"""SQLite engine and session."""
from pathlib import Path
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from .models import Base

# db/app.db (directory of this file = db/)
_db_path = Path(__file__).resolve().parent / "app.db"
SQLITE_URL = f"sqlite:///{_db_path}"

engine = create_engine(SQLITE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    """Create all tables."""
    Base.metadata.create_all(bind=engine)
    _ensure_runtime_columns()


def _ensure_runtime_columns():
    column_map = {
        "requests": {
            "cohort_id": "TEXT",
        },
        "drift_metrics": {
            "request_count": "INTEGER",
            "window_start": "TEXT",
            "window_end": "TEXT",
            "cohort_id": "TEXT",
        },
        "retrain_runs": {
            "cohort_id": "TEXT",
            "cohort_size": "INTEGER",
            "cohort_weight": "REAL",
            "max_psi_at_trigger": "REAL",
            "mlflow_run_id": "TEXT",
            "mlflow_model_version": "TEXT",
        },
    }
    with engine.connect() as conn:
        for table, cols in column_map.items():
            try:
                existing = {row[1] for row in conn.execute(text(f"PRAGMA table_info({table})")).fetchall()}
            except Exception:
                continue
            for name, definition in cols.items():
                if name in existing:
                    continue
                conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {definition}"))

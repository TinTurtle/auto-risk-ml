"""SQLite engine and session."""
from pathlib import Path
from sqlalchemy import create_engine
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

import os
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker


def resolve_database_url():
    configured_url = os.getenv("DATABASE_URL")
    if configured_url:
        return configured_url

    candidates = [
        Path(__file__).resolve().parent.parent / "data" / "legal_search.db",
        Path("/app/data/legal_search.db"),
        Path("/data/legal_search.db"),
    ]

    for candidate in candidates:
        if candidate.parent.exists():
            return f"sqlite:///{candidate.resolve()}"

    return "sqlite:///:memory:"


DATABASE_URL = resolve_database_url()
engine_kwargs = {}
if DATABASE_URL.startswith("sqlite"):
    engine_kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
    engine_kwargs["pool_pre_ping"] = True

engine = create_engine(DATABASE_URL, **engine_kwargs)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

import os
import sys
from pathlib import Path

# Add the project root to python path to import backend
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from database import engine, Base, SessionLocal
from models import Precedent


def resolve_data_dir(*parts: str) -> Path:
    candidates = [
        Path(__file__).resolve().parent.parent / "data" / Path(*parts),
        Path("/app/data") / Path(*parts),
        Path("/data") / Path(*parts),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def init_db():
    print("Creating tables...")
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)

    text_dir = resolve_data_dir("text_formatted")
    if not text_dir.exists():
        print(f"Error: {text_dir} does not exist.")
        return

    files = sorted([f for f in os.listdir(text_dir) if f.endswith(".txt")])
    total_files = len(files)
    print(f"Found {total_files} text files in {text_dir}.")

    db = SessionLocal()
    try:
        precedents = []
        for fname in files:
            rel_path = text_dir / fname
            precedents.append(
                Precedent(
                    title=fname,
                    file_path=str(rel_path.resolve()),
                )
            )

        print("Bulk saving to database...")
        db.bulk_save_objects(precedents)
        db.commit()
        print(f"Successfully populated database with {total_files} precedents.")
    except Exception as e:
        db.rollback()
        print(f"Error occurred during population: {e}")
    finally:
        db.close()


if __name__ == "__main__":
    init_db()

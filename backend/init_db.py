import os
import sys

# Add the project root to python path to import backend
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.database import engine, Base, SessionLocal
from backend.models import Precedent

def init_db():
    print("Creating tables...")
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)

    print("Scanning data/text_formatted directory...")
    text_dir = "data/text_formatted"
    if not os.path.exists(text_dir):
        print(f"Error: {text_dir} does not exist.")
        return

    files = sorted([f for f in os.listdir(text_dir) if f.endswith('.txt')])
    total_files = len(files)
    print(f"Found {total_files} text files.")

    db = SessionLocal()
    try:
        precedents = []
        for idx, fname in enumerate(files):
            # Resolve path relative to the project root
            rel_path = os.path.join(text_dir, fname)
            # Store in DB
            precedents.append(
                Precedent(
                    title=fname,
                    file_path=os.path.abspath(rel_path)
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

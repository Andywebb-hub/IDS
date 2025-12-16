# create_tables.py
from database import init_db, engine

if __name__ == "__main__":
    init_db()
    print("✅ Database tables created successfully.")
    print(f"   Database file: {engine.url}")
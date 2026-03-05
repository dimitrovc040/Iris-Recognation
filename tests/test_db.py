from sqlalchemy import create_engine, text
from config import DB_URL

engine = create_engine(DB_URL)

try:
    with engine.connect() as conn:
        result = conn.execute(text("SELECT 1"))
        print("DB connection OK:", result.scalar())
except Exception as e:
    print("DB connection FAILED")
    print(e)
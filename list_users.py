from database.db import SessionLocal
from database.models import User
from sqlalchemy import select

db = SessionLocal()
try:
    users = db.execute(select(User)).scalars().all()
    print("=== USERS ===")
    for u in users:
        print(f"{u.id}: {u.name} ({u.created_at})")
finally:
    db.close()
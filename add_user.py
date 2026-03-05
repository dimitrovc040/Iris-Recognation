from database.db import SessionLocal
from database.models import User

name = input("Въведи име: ").strip()

db = SessionLocal()
try:
    u = User(name=name)
    db.add(u)
    db.commit()
    db.refresh(u)
    print(f"✅ Добавен user: id={u.id}, name={u.name}")
finally:
    db.close()
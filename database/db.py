from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from config import DB_URL
import logging

# Заглуши SQLAlchemy SQL логовете
logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
logging.getLogger("sqlalchemy.engine.Engine").setLevel(logging.WARNING)
logging.getLogger("sqlalchemy.pool").setLevel(logging.WARNING)

engine = create_engine(DB_URL, echo=False)

SessionLocal = sessionmaker(bind=engine)

Base = declarative_base()
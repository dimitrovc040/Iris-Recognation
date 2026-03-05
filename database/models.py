from sqlalchemy import Column, Integer, String, DateTime, ForeignKey
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
from sqlalchemy.dialects.mysql import MEDIUMBLOB  # <-- важно

from .db import Base


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class IrisTemplate(Base):
    __tablename__ = "iris_templates"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)

    # MySQL: MEDIUMBLOB (до 16MB)
    code = Column(MEDIUMBLOB, nullable=False)
    code_mask = Column(MEDIUMBLOB, nullable=False)

    radial_res = Column(Integer, nullable=False, default=64)
    ang_res = Column(Integer, nullable=False, default=360)

    created_at = Column(DateTime(timezone=True), server_default=func.now())

    user = relationship("User")
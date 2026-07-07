from sqlalchemy import Column, Integer, String
from backend.database import Base

class Precedent(Base):
    __tablename__ = "precedents"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, index=True)
    file_path = Column(String)

"""
Database Connection  & ORM Models - SQLite Schema
This module establishes the database connection using SQLAlchemy and defines the 'ChurnLog' table schema to store API prediction history.
Database File: churn_logs.db
Table Name: churn_logs
"""

from sqlalchemy import create_engine, Column, Integer, Float, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime

DATABASE_URL = "sqlite:///./churn_logs.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()
class ChurnLog(Base):
    __tablename__ = "churn_logs"

    id = Column(Integer, primary_key=True, index=True)
    tenure = Column(Integer)
    monthly_charges = Column(Float)
    total_charges = Column(Float)
    contract_type = Column(Integer)
    churn_prediction = Column(Integer)
    churn_probability = Column(Float)
    timestamp = Column(DateTime, default=datetime.utcnow)

Base.metadata.create_all(bind=engine)

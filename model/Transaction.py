# Define input schema (30 features: Time, V1-V28, Amount)
from pydantic import BaseModel


class Transaction(BaseModel):
    Time: float
    V1: float
    V2: float

    # ... Add V3 to V28 similarly
    V28: float
    Amount: float
"""Pydantic models for API request/response. Feature set must match baseline (notebooks/test.ipynb)."""
from typing import Optional, Any
from pydantic import BaseModel


class PredictRequest(BaseModel):
    """All 33 baseline features (same order as baseline)."""
    Age: float
    AnnualIncome: float
    CreditScore: float
    Experience: float
    LoanAmount: float
    LoanDuration: float
    NumberOfDependents: float
    MonthlyDebtPayments: float
    CreditCardUtilizationRate: float
    NumberOfOpenCreditLines: float
    NumberOfCreditInquiries: float
    DebtToIncomeRatio: float
    LengthOfCreditHistory: float
    SavingsAccountBalance: float
    CheckingAccountBalance: float
    TotalAssets: float
    TotalLiabilities: float
    MonthlyIncome: float
    JobTenure: float
    NetWorth: float
    BaseInterestRate: float
    InterestRate: float
    MonthlyLoanPayment: float
    TotalDebtToIncomeRatio: float
    EmploymentStatus: str
    MaritalStatus: str
    HomeOwnershipStatus: str
    LoanPurpose: str
    EducationLevel: str
    BankruptcyHistory: str
    PreviousLoanDefaults: str
    PaymentHistory: str
    UtilityBillsPaymentHistory: str

    class Config:
        extra = "forbid"


class PredictResponse(BaseModel):
    risk_score: float
    decision: str
    model_version: Optional[str] = None
    timestamp: Optional[str] = None


class HealthResponse(BaseModel):
    status: str = "ok"
    model_version: Optional[str] = None


class DriftStatusResponse(BaseModel):
    max_psi: Optional[float] = None
    severity: Optional[str] = None
    window_size: Optional[int] = None
    request_count: Optional[int] = None
    window_start: Optional[str] = None
    window_end: Optional[str] = None
    cohort_id: Optional[str] = None
    labeled_cohort_size: Optional[int] = None
    min_labeled_cohort_size: Optional[int] = None
    cohort_status: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class RetrainRunResponse(BaseModel):
    id: int
    drift_max_psi: Optional[float] = None
    drift_severity: Optional[str] = None
    status: Optional[str] = None
    promoted: Optional[bool] = None
    old_checkpoint: Optional[str] = None
    new_checkpoint: Optional[str] = None
    cohort_id: Optional[str] = None
    cohort_size: Optional[int] = None
    cohort_weight: Optional[float] = None
    max_psi_at_trigger: Optional[float] = None
    mlflow_run_id: Optional[str] = None
    mlflow_model_version: Optional[str] = None
    metrics: Optional[Any] = None
    error: Optional[str] = None
    created_at: Optional[str] = None

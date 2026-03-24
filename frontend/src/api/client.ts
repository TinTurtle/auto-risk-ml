// Base URL for the API.
// - In local dev, if VITE_API_BASE_URL is not set in frontend/.env,
//   we default to '/api' and rely on Vite's dev proxy (see vite.config.ts).
// - In production, set VITE_API_BASE_URL to the FastAPI URL (e.g. https://api.example.com).
const BASE = import.meta.env.VITE_API_BASE_URL || '/api'

export interface PredictRequest {
  Age: number
  AnnualIncome: number
  CreditScore: number
  Experience: number
  LoanAmount: number
  LoanDuration: number
  NumberOfDependents: number
  MonthlyDebtPayments: number
  CreditCardUtilizationRate: number
  NumberOfOpenCreditLines: number
  NumberOfCreditInquiries: number
  DebtToIncomeRatio: number
  LengthOfCreditHistory: number
  SavingsAccountBalance: number
  CheckingAccountBalance: number
  TotalAssets: number
  TotalLiabilities: number
  MonthlyIncome: number
  JobTenure: number
  NetWorth: number
  BaseInterestRate: number
  InterestRate: number
  MonthlyLoanPayment: number
  TotalDebtToIncomeRatio: number
  EmploymentStatus: string
  MaritalStatus: string
  HomeOwnershipStatus: string
  LoanPurpose: string
  EducationLevel: string
  BankruptcyHistory: string
  PreviousLoanDefaults: string
  PaymentHistory: string
  UtilityBillsPaymentHistory: string
}

export interface PredictResponse {
  risk_score: number
  decision: string
  model_version?: string
  timestamp?: string
}

export interface DriftStatusResponse {
  max_psi?: number
  severity?: string
  window_size?: number
  request_count?: number
  window_start?: string
  window_end?: string
  cohort_id?: string
  labeled_cohort_size?: number
  min_labeled_cohort_size?: number
  cohort_status?: string
  created_at?: string
  updated_at?: string
}

export interface RetrainRunResponse {
  id: number
  drift_max_psi?: number
  drift_severity?: string
  status?: string
  promoted?: boolean
  old_checkpoint?: string
  new_checkpoint?: string
  cohort_id?: string
  cohort_size?: number
  cohort_weight?: number
  max_psi_at_trigger?: number
  mlflow_run_id?: string
  mlflow_model_version?: string
  metrics?: any
  error?: string
  created_at?: string
}

export async function predict(body: PredictRequest): Promise<PredictResponse> {
  const res = await fetch(`${BASE}/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function getDriftStatus(): Promise<DriftStatusResponse> {
  const res = await fetch(`${BASE}/drift-status`)
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function getRetrainHistory(limit = 20): Promise<RetrainRunResponse[]> {
  const res = await fetch(`${BASE}/retrain-history?limit=${limit}`)
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function resetRuntimeState(): Promise<void> {
  const res = await fetch(`${BASE}/admin/reset-runtime?confirm=true`, {
    method: 'POST',
  })
  if (!res.ok) {
    throw new Error(await res.text())
  }
}

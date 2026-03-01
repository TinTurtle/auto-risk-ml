import { useState } from 'react'
import { predict, type PredictRequest } from '../api/client'

const NUMERIC_FIELDS = [
  'Age', 'AnnualIncome', 'CreditScore', 'Experience', 'LoanAmount', 'LoanDuration',
  'NumberOfDependents', 'MonthlyDebtPayments', 'CreditCardUtilizationRate', 'NumberOfOpenCreditLines',
  'NumberOfCreditInquiries', 'DebtToIncomeRatio', 'LengthOfCreditHistory', 'SavingsAccountBalance',
  'CheckingAccountBalance', 'TotalAssets', 'TotalLiabilities', 'MonthlyIncome', 'JobTenure', 'NetWorth',
  'BaseInterestRate', 'InterestRate', 'MonthlyLoanPayment', 'TotalDebtToIncomeRatio',
]
const CATEGORICAL_FIELDS = [
  { name: 'EmploymentStatus', options: ['Employed', 'Self-Employed', 'Unemployed', 'Other'] },
  { name: 'MaritalStatus', options: ['Single', 'Married', 'Divorced', 'Widowed'] },
  { name: 'HomeOwnershipStatus', options: ['Own', 'Rent', 'Mortgage', 'Other'] },
  { name: 'LoanPurpose', options: ['Debt Consolidation', 'Home Improvement', 'Business', 'Personal', 'Other'] },
  { name: 'EducationLevel', options: ['High School', 'Bachelor', 'Master', 'Doctorate', 'Other'] },
  { name: 'BankruptcyHistory', options: ['Yes', 'No'] },
  { name: 'PreviousLoanDefaults', options: ['0', '1', '2+'] },
  { name: 'PaymentHistory', options: ['Good', 'Fair', 'Poor'] },
  { name: 'UtilityBillsPaymentHistory', options: ['Good', 'Fair', 'Late'] },
]

const defaultValues: PredictRequest = {
  Age: 35, AnnualIncome: 60000, CreditScore: 700, Experience: 5, LoanAmount: 10000, LoanDuration: 36,
  NumberOfDependents: 1, MonthlyDebtPayments: 500, CreditCardUtilizationRate: 0.2, NumberOfOpenCreditLines: 5,
  NumberOfCreditInquiries: 2, DebtToIncomeRatio: 0.3, LengthOfCreditHistory: 60, SavingsAccountBalance: 5000,
  CheckingAccountBalance: 2000, TotalAssets: 50000, TotalLiabilities: 20000, MonthlyIncome: 5000, JobTenure: 3,
  NetWorth: 30000, BaseInterestRate: 5, InterestRate: 7, MonthlyLoanPayment: 300, TotalDebtToIncomeRatio: 0.35,
  EmploymentStatus: 'Employed', MaritalStatus: 'Married', HomeOwnershipStatus: 'Mortgage', LoanPurpose: 'Personal',
  EducationLevel: 'Bachelor', BankruptcyHistory: 'No', PreviousLoanDefaults: '0', PaymentHistory: 'Good',
  UtilityBillsPaymentHistory: 'Good',
}

interface Props {
  onResult: (r: import('../api/client').PredictResponse) => void
}

export function CreditForm({ onResult }: Props) {
  const [form, setForm] = useState<PredictRequest>(defaultValues)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setLoading(true)
    setError(null)
    try {
      const res = await predict(form)
      onResult(res)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Request failed')
    } finally {
      setLoading(false)
    }
  }

  const update = (key: keyof PredictRequest, value: string | number) => {
    setForm((prev) => ({ ...prev, [key]: value }))
  }

  return (
    <form onSubmit={handleSubmit} className="space-y-4 rounded-lg bg-white p-6 shadow">
      <h2 className="text-lg font-semibold text-slate-800">Applicant features</h2>
      <div className="grid gap-3 sm:grid-cols-2">
        {NUMERIC_FIELDS.map((name) => (
          <label key={name} className="flex flex-col gap-1">
            <span className="text-sm text-slate-600">{name}</span>
            <input
              type="number"
              step="any"
              value={form[name as keyof PredictRequest] as number}
              onChange={(e) => update(name as keyof PredictRequest, Number(e.target.value))}
              className="rounded border border-slate-300 px-2 py-1.5 text-sm"
            />
          </label>
        ))}
        {CATEGORICAL_FIELDS.map(({ name, options }) => (
          <label key={name} className="flex flex-col gap-1">
            <span className="text-sm text-slate-600">{name}</span>
            <select
              value={form[name as keyof PredictRequest] as string}
              onChange={(e) => update(name as keyof PredictRequest, e.target.value)}
              className="rounded border border-slate-300 px-2 py-1.5 text-sm"
            >
              {options.map((o) => (
                <option key={o} value={o}>{o}</option>
              ))}
            </select>
          </label>
        ))}
      </div>
      {error && <p className="text-sm text-red-600">{error}</p>}
      <button
        type="submit"
        disabled={loading}
        className="rounded bg-slate-800 px-4 py-2 text-white hover:bg-slate-700 disabled:opacity-50"
      >
        {loading ? 'Predicting…' : 'Get risk score'}
      </button>
    </form>
  )
}

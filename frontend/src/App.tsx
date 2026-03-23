import { CreditForm } from './components/CreditForm'
import { PredictionCard } from './components/PredictionCard'
import { DriftStatus } from './components/DriftStatus'
import { RetrainHistory } from './components/RetrainHistory'
import { useState } from 'react'
import type { PredictResponse } from './api/client'

export default function App() {
  const [prediction, setPrediction] = useState<PredictResponse | null>(null)

  return (
    <div className="min-h-screen bg-slate-50 p-6">
      <header className="mb-8">
        <h1 className="text-2xl font-bold text-slate-800">Credit Risk</h1>
        <p className="text-slate-600">Submit applicant features to get risk score and decision.</p>
      </header>
      <div className="grid gap-8 lg:grid-cols-2">
        <div>
          <CreditForm onResult={setPrediction} />
          {prediction && <PredictionCard result={prediction} />}
        </div>
        <div>
          <DriftStatus />
          <div className="mt-6">
            <RetrainHistory />
          </div>
        </div>
      </div>
    </div>
  )
}

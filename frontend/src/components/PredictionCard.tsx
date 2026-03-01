import type { PredictResponse } from '../api/client'

interface Props {
  result: PredictResponse
}

export function PredictionCard({ result }: Props) {
  const severityColor =
    result.decision === 'low'
      ? 'text-green-700 bg-green-100'
      : result.decision === 'medium'
      ? 'text-amber-800 bg-amber-100'
      : 'text-red-800 bg-red-100'

  return (
    <div className="mt-6 rounded-lg bg-white p-6 shadow">
      <h2 className="text-lg font-semibold text-slate-800">Prediction</h2>
      <div className="mt-4 flex flex-wrap gap-4">
        <div>
          <span className="text-sm text-slate-600">Risk score</span>
          <p className="text-xl font-mono font-semibold">{result.risk_score.toFixed(2)}</p>
        </div>
        <div>
          <span className="text-sm text-slate-600">Decision</span>
          <p className={`rounded px-2 py-1 text-sm font-medium ${severityColor}`}>{result.decision}</p>
        </div>
        {result.model_version && (
          <div>
            <span className="text-sm text-slate-600">Model</span>
            <p className="text-sm font-mono">{result.model_version}</p>
          </div>
        )}
        {result.timestamp && (
          <div>
            <span className="text-sm text-slate-600">Time</span>
            <p className="text-sm text-slate-500">{new Date(result.timestamp).toLocaleString()}</p>
          </div>
        )}
      </div>
    </div>
  )
}

import { useState, useEffect } from 'react'
import { getDriftStatus, type DriftStatusResponse } from '../api/client'

function useDriftStatus(intervalMs = 10000) {
  const [data, setData] = useState<DriftStatusResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    const fetch_ = () => {
      getDriftStatus()
        .then(setData)
        .catch((e) => setError(e instanceof Error ? e.message : 'Failed'))
    }
    fetch_()
    const id = setInterval(fetch_, intervalMs)
    return () => clearInterval(id)
  }, [intervalMs])
  return { data, error }
}

export function DriftStatus() {
  const { data, error } = useDriftStatus()

  const severityColor =
    !data?.severity || data.severity === 'no_drift'
      ? 'bg-green-100 text-green-800'
      : data.severity === 'moderate_drift'
      ? 'bg-amber-100 text-amber-800'
      : 'bg-red-100 text-red-800'

  return (
    <div className="rounded-lg bg-white p-6 shadow">
      <h2 className="text-lg font-semibold text-slate-800">Drift status</h2>
      {error && <p className="mt-2 text-sm text-red-600">{error}</p>}
      {data && (
        <div className="mt-4 space-y-2">
          <p>
            <span className="text-sm text-slate-600">Severity</span>
            <span className={`ml-2 rounded px-2 py-0.5 text-sm font-medium ${severityColor}`}>
              {data.severity ?? '—'}
            </span>
          </p>
          {data.max_psi != null && (
            <p>
              <span className="text-sm text-slate-600">Max PSI</span>
              <span className="ml-2 font-mono text-sm">{data.max_psi.toFixed(4)}</span>
            </p>
          )}
          {data.window_size != null && (
            <p>
              <span className="text-sm text-slate-600">Window size</span>
              <span className="ml-2 font-mono text-sm">{data.window_size}</span>
            </p>
          )}
          {data.created_at && (
            <p className="text-xs text-slate-500">Updated {new Date(data.created_at).toLocaleString()}</p>
          )}
        </div>
      )}
      {!data && !error && <p className="mt-2 text-sm text-slate-500">No drift data yet.</p>}
    </div>
  )
}

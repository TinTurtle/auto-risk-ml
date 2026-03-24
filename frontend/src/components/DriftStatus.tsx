import { useEffect, useMemo, useState } from 'react'
import { getDriftStatus, type DriftStatusResponse, resetRuntimeState } from '../api/client'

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
  const [adminStatus, setAdminStatus] = useState<string | null>(null)
  const [isResetting, setIsResetting] = useState(false)
  const isAdminMode = import.meta.env.VITE_ENABLE_ADMIN === 'true'

  const severityColor =
    !data?.severity || data.severity === 'none'
      ? 'bg-green-100 text-green-800'
      : data.severity === 'moderate'
      ? 'bg-amber-100 text-amber-800'
      : 'bg-red-100 text-red-800'

  const cohortProgress = useMemo(() => {
    if (!data) return null
    if (data.cohort_status === 'eligible') return 'Cohort ready for retraining'
    if (data.cohort_status === 'collecting_labels')
      return `Collecting labels: ${data.labeled_cohort_size ?? 0} / ${data.min_labeled_cohort_size ?? '—'}`
    return null
  }, [data])

  const formatTimestamp = (value?: string) => (value ? new Date(value).toLocaleString() : '—')

  const handleReset = async () => {
    setAdminStatus(null)
    setIsResetting(true)
    try {
      await resetRuntimeState()
      setAdminStatus('Runtime state reset.')
    } catch (err) {
      setAdminStatus(err instanceof Error ? err.message : 'Reset failed')
    } finally {
      setIsResetting(false)
    }
  }

  return (
    <div className="rounded-lg bg-white p-6 shadow">
      <h2 className="text-lg font-semibold text-slate-800">Drift status</h2>
      {error && <p className="mt-2 text-sm text-red-600">{error}</p>}
      {data && (
        <div className="mt-4 space-y-3">
          <p>
            <span className="text-sm text-slate-600">Severity</span>
            <span className={`ml-2 rounded px-2 py-0.5 text-sm font-medium ${severityColor}`}>{data.severity ?? '—'}</span>
          </p>
          {data.max_psi != null && (
            <p>
              <span className="text-sm text-slate-600">Max PSI</span>
              <span className="ml-2 font-mono text-sm">{data.max_psi.toFixed(4)}</span>
            </p>
          )}
          {data.request_count != null && (
            <p>
              <span className="text-sm text-slate-600">Requests</span>
              <span className="ml-2 font-mono text-sm">{data.request_count}</span>
            </p>
          )}
          {data.window_size != null && (
            <p>
              <span className="text-sm text-slate-600">Window size</span>
              <span className="ml-2 font-mono text-sm">{data.window_size}</span>
            </p>
          )}
          <p className="text-sm text-slate-600">
            Window:&nbsp;
            <span className="text-slate-800">{formatTimestamp(data.window_start)}</span> →&nbsp;
            <span className="text-slate-800">{formatTimestamp(data.window_end)}</span>
          </p>
          {data.cohort_id && (
            <p>
              <span className="text-sm text-slate-600">Cohort</span>
              <span className="ml-2 font-mono text-sm">{data.cohort_id}</span>
            </p>
          )}
          {cohortProgress && <p className="text-sm text-slate-700">{cohortProgress}</p>}
          {data.updated_at && (
            <p className="text-xs text-slate-500">Updated {formatTimestamp(data.updated_at)}</p>
          )}
        </div>
      )}
      {!data && !error && <p className="mt-2 text-sm text-slate-500">No drift data yet.</p>}
      {isAdminMode && (
        <div className="mt-4 border-t border-slate-200 pt-4">
          <p className="text-xs text-slate-500">
            Runtime reset (dev only). This must remain disabled in production.
          </p>
          {adminStatus && <p className="text-sm text-slate-600">{adminStatus}</p>}
          <button
            className="mt-2 rounded bg-slate-800 px-3 py-1 text-xs font-semibold uppercase tracking-wide text-white disabled:cursor-wait disabled:opacity-60"
            onClick={handleReset}
            disabled={isResetting}
          >
            {isResetting ? 'Resetting…' : 'Reset runtime state'}
          </button>
        </div>
      )}
    </div>
  )
}

import { useEffect, useState } from 'react'
import { getRetrainHistory, type RetrainRunResponse } from '../api/client'

function useRetrainHistory(intervalMs = 15000, limit = 10) {
  const [data, setData] = useState<RetrainRunResponse[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    const fetch_ = () => {
      getRetrainHistory(limit)
        .then(setData)
        .catch((e) => setError(e instanceof Error ? e.message : 'Failed'))
    }
    fetch_()
    const id = setInterval(fetch_, intervalMs)
    return () => clearInterval(id)
  }, [intervalMs, limit])
  return { data, error }
}

function formatMetric(value: unknown) {
  if (typeof value === 'number') return value.toFixed(4)
  return '—'
}

export function RetrainHistory() {
  const { data, error } = useRetrainHistory()

  return (
    <div className="rounded-lg bg-white p-6 shadow">
      <h2 className="text-lg font-semibold text-slate-800">Retraining history</h2>
      <p className="mt-1 text-sm text-slate-500">Automatic runs triggered by significant drift.</p>
      {error && <p className="mt-2 text-sm text-red-600">{error}</p>}
      {!data && !error && <p className="mt-3 text-sm text-slate-500">Loading history…</p>}
      {data && data.length === 0 && <p className="mt-3 text-sm text-slate-500">No retraining runs yet.</p>}
      {data && data.length > 0 && (
        <div className="mt-4 space-y-3">
          {data.map((run) => {
            const statusColor =
              run.status === 'failed'
                ? 'bg-red-100 text-red-800'
                : run.status === 'skipped'
                ? 'bg-slate-100 text-slate-700'
                : 'bg-green-100 text-green-800'
            const promotedLabel = run.promoted ? 'Promoted' : 'Not promoted'
            const valRmse = run.metrics?.val_metrics?.rmse
            const otvNew = run.metrics?.otv_metrics_new?.rmse
            const otvCur = run.metrics?.otv_metrics_current?.rmse
            return (
              <div key={run.id} className="rounded border border-slate-200 p-3">
                <div className="flex flex-wrap items-center gap-2">
                  <span className={`rounded px-2 py-0.5 text-xs font-medium ${statusColor}`}>
                    {run.status ?? 'unknown'}
                  </span>
                  <span className="text-xs text-slate-500">
                    {run.created_at ? new Date(run.created_at).toLocaleString() : '—'}
                  </span>
                  <span className="text-xs text-slate-500">{promotedLabel}</span>
                </div>
                <div className="mt-2 grid gap-2 text-sm text-slate-700 sm:grid-cols-2">
                  <div>
                    <div className="text-xs text-slate-500">Drift trigger</div>
                    <div className="font-mono">
                      {run.drift_severity ?? '—'} | PSI {formatMetric(run.drift_max_psi)}
                    </div>
                    {run.max_psi_at_trigger != null && (
                      <p className="text-xs text-slate-500">Triggered at PSI {run.max_psi_at_trigger.toFixed(4)}</p>
                    )}
                    {run.cohort_id && (
                      <p className="text-xs text-slate-500">Cohort {run.cohort_id}</p>
                    )}
                    {run.cohort_size != null && (
                      <p className="text-xs text-slate-500">{run.cohort_size} labeled samples</p>
                    )}
                    {run.mlflow_run_id && <p className="text-xs text-slate-500">MLflow run {run.mlflow_run_id}</p>}
                    {run.mlflow_model_version && (
                      <p className="text-xs text-slate-500">Registered v{run.mlflow_model_version}</p>
                    )}
                  </div>
                  <div>
                    <div className="text-xs text-slate-500">Metrics (RMSE)</div>
                    <div className="font-mono">
                      val {formatMetric(valRmse)} • otv new {formatMetric(otvNew)} • otv cur {formatMetric(otvCur)}
                    </div>
                  </div>
                </div>
                {run.error && <p className="mt-2 text-xs text-red-600">{run.error}</p>}
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}

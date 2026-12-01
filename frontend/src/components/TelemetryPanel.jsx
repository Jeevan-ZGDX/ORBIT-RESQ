import { useState, useEffect, useCallback } from 'react'
import Plot from 'react-plotly.js'
import { getJson } from '../api.js'

export default function TelemetryPanel({ satId, stationId }) {
  const [useLstm, setUseLstm] = useState(true)
  const [injectFaults, setInjectFaults] = useState(true)
  const [audit, setAudit] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const runAudit = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      const data = await getJson(
        `/api/telemetry/audit?sat_id=${encodeURIComponent(satId || '25544')}&station_id=${encodeURIComponent(stationId || 'hyderabad')}&use_lstm=${useLstm}&inject_faults=${injectFaults}`,
        { maxAge: 0 }
      )
      setAudit(data)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }, [satId, stationId, useLstm, injectFaults])

  useEffect(() => {
    runAudit()
  }, [runAudit])

  const statusColor = s => s === 'CRITICAL' || s === 'ALL_NOMINAL' ? (s === 'CRITICAL' ? '#ef4444' : '#4ade80') : s === 'NOMINAL' ? '#4ade80' : '#fbbf24'

  return (
    <div style={{ flex: 1, overflowY: 'auto', padding: 20, background: '#0a0e1a', color: '#e2e8f0' }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 16, flexWrap: 'wrap' }}>
        <div>
          <h2 style={{ margin: 0, fontSize: 16, color: '#4ade80' }}>
            NASA JPL Telemanom Telemetry Anomaly Detection
          </h2>
          <div style={{ fontSize: 12, color: '#94a3b8', marginTop: 2 }}>
            2-Layer Stacked LSTM Predictor · Forward & Inverse Non-Parametric Dynamic Thresholding (p=0.13 Pruning)
          </div>
        </div>

        <div style={{ marginLeft: 'auto', display: 'flex', gap: 12, alignItems: 'center' }}>
          <label style={{ fontSize: 12, color: '#94a3b8', display: 'flex', alignItems: 'center', gap: 5 }}>
            <input type="checkbox" checked={useLstm} onChange={e => setUseLstm(e.target.checked)} />
            Stacked LSTM
          </label>
          <label style={{ fontSize: 12, color: '#94a3b8', display: 'flex', alignItems: 'center', gap: 5 }}>
            <input type="checkbox" checked={injectFaults} onChange={e => setInjectFaults(e.target.checked)} />
            Inject Spacecraft Faults
          </label>
          <button
            onClick={runAudit}
            disabled={loading}
            style={{
              padding: '6px 14px', borderRadius: 6, border: '1px solid #4ade80',
              background: '#102b23', color: '#4ade80', cursor: 'pointer', fontSize: 12, fontWeight: 600,
            }}
          >
            {loading ? 'Auditing…' : 'Run Anomaly Audit'}
          </button>
        </div>
      </div>

      {error && <div style={{ padding: 10, background: '#3f1515', color: '#fca5a5', borderRadius: 6, marginBottom: 14 }}>{error}</div>}

      {audit && (
        <>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: 12, marginBottom: 18 }}>
            <div style={{ background: '#080c18', border: '1px solid #1e293b', borderRadius: 8, padding: 12 }}>
              <div style={{ fontSize: 11, color: '#64748b' }}>System Health</div>
              <div style={{ fontSize: 18, fontWeight: 700, color: statusColor(audit.system_status), marginTop: 4 }}>
                {audit.system_status}
              </div>
            </div>
            <div style={{ background: '#080c18', border: '1px solid #1e293b', borderRadius: 8, padding: 12 }}>
              <div style={{ fontSize: 11, color: '#64748b' }}>Detector Mode</div>
              <div style={{ fontSize: 14, fontWeight: 600, color: '#38bdf8', marginTop: 6 }}>{audit.detector_mode}</div>
            </div>
            <div style={{ background: '#080c18', border: '1px solid #1e293b', borderRadius: 8, padding: 12 }}>
              <div style={{ fontSize: 11, color: '#64748b' }}>Anomalies Found</div>
              <div style={{ fontSize: 18, fontWeight: 700, color: '#fbbf24', marginTop: 4 }}>{audit.total_anomalies_detected}</div>
            </div>
            <div style={{ background: '#080c18', border: '1px solid #1e293b', borderRadius: 8, padding: 12 }}>
              <div style={{ fontSize: 11, color: '#64748b' }}>Precision / Recall</div>
              <div style={{ fontSize: 16, fontWeight: 700, color: '#e2e8f0', marginTop: 4 }}>
                {(audit.precision * 100).toFixed(1)}% / {(audit.recall * 100).toFixed(1)}%
              </div>
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(360px, 1fr))', gap: 14 }}>
            {Object.entries(audit.channels).map(([ch, info]) => (
              <div key={ch} style={{ background: '#080c18', border: '1px solid #1e293b', borderRadius: 8, padding: 12 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                  <span style={{ fontWeight: 700, fontSize: 13 }}>{ch}</span>
                  <span style={{
                    fontSize: 11, fontWeight: 700, padding: '2px 8px', borderRadius: 4,
                    color: statusColor(info.status),
                    background: '#0f1525',
                  }}>
                    {info.status} ({info.num_anomalies} · Peak {info.peak_score})
                  </span>
                </div>
                <Plot
                  data={[
                    {
                      y: info.series,
                      type: 'scatter',
                      mode: 'lines',
                      line: { color: info.num_anomalies > 0 ? '#f472b6' : '#38bdf8', width: 1.8 },
                      name: ch,
                    },
                  ]}
                  layout={{
                    paper_bgcolor: '#080c18', plot_bgcolor: '#0a0e1a',
                    font: { color: '#64748b', size: 9 },
                    xaxis: { gridcolor: '#1e293b', showticklabels: false },
                    yaxis: { gridcolor: '#1e293b' },
                    margin: { l: 36, r: 10, t: 10, b: 18 },
                    showlegend: false,
                  }}
                  style={{ width: '100%', height: 180 }}
                  useResizeHandler
                />
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  )
}

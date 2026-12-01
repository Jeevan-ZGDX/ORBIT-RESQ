import { useState, useEffect, useCallback } from 'react'
import { getJson } from '../api.js'

export default function SchedulerPanel({ stationId, stationName }) {
  const [algo, setAlgo] = useState('exact_cpsat')
  const [maxPerSat, setMaxPerSat] = useState('')
  const [comparison, setComparison] = useState(null)
  const [schedule, setSchedule] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const runOptimization = useCallback(async () => {
    if (!stationId) return
    setLoading(true)
    setError('')
    try {
      const capParam = maxPerSat ? `&max_per_sat=${encodeURIComponent(maxPerSat)}` : ''
      const [compData, schedData] = await Promise.all([
        getJson(`/api/schedule/compare?station_id=${encodeURIComponent(stationId)}${capParam}`, { maxAge: 0 }),
        getJson(`/api/schedule?station_id=${encodeURIComponent(stationId)}&algorithm=${encodeURIComponent(algo)}${capParam}`, { maxAge: 0 }),
      ])
      setComparison(compData)
      setSchedule(schedData)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }, [stationId, algo, maxPerSat])

  useEffect(() => {
    runOptimization()
  }, [runOptimization])

  return (
    <div style={{ flex: 1, overflowY: 'auto', padding: 20, background: '#0a0e1a', color: '#e2e8f0' }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 16, flexWrap: 'wrap' }}>
        <div>
          <h2 style={{ margin: 0, fontSize: 16, color: '#38bdf8' }}>
            GSPS Slew-Constrained Contact Scheduler
          </h2>
          <div style={{ fontSize: 12, color: '#94a3b8', marginTop: 2 }}>
            Station: {stationName || stationId} · Selective-TSP OR-Tools CP-SAT vs DP & Greedy Baselines
          </div>
        </div>

        <div style={{ marginLeft: 'auto', display: 'flex', gap: 10, alignItems: 'center' }}>
          <label style={{ fontSize: 12, color: '#94a3b8' }}>
            Solver:
            <select
              value={algo}
              onChange={e => setAlgo(e.target.value)}
              style={{
                marginLeft: 6, background: '#1e293b', color: '#e2e8f0',
                border: '1px solid #334155', borderRadius: 6, padding: '5px 8px', fontSize: 12,
              }}
            >
              <option value="exact_cpsat">Exact CP-SAT (OR-Tools)</option>
              <option value="weighted_dp">Weighted DP (Worst-Case Slew)</option>
              <option value="greedy_eft">Greedy Earliest Finish Time</option>
              <option value="greedy_value_density">Greedy Value Density</option>
            </select>
          </label>

          <label style={{ fontSize: 12, color: '#94a3b8' }}>
            Daily Cap/Sat:
            <input
              type="number"
              min="1"
              placeholder="∞"
              value={maxPerSat}
              onChange={e => setMaxPerSat(e.target.value)}
              style={{
                marginLeft: 6, width: 64, background: '#1e293b', color: '#e2e8f0',
                border: '1px solid #334155', borderRadius: 6, padding: '5px 8px', fontSize: 12,
              }}
            />
          </label>

          <button
            onClick={runOptimization}
            disabled={loading}
            style={{
              padding: '6px 14px', borderRadius: 6, border: '1px solid #38bdf8',
              background: '#1e3a5f', color: '#38bdf8', cursor: 'pointer', fontSize: 12, fontWeight: 600,
            }}
          >
            {loading ? 'Solving…' : 'Solve Schedule'}
          </button>
        </div>
      </div>

      {error && <div style={{ padding: 10, background: '#3f1515', color: '#fca5a5', borderRadius: 6, marginBottom: 14 }}>{error}</div>}

      {comparison && (
        <div style={{ background: '#080c18', border: '1px solid #1e293b', borderRadius: 8, padding: 16, marginBottom: 18 }}>
          <div style={{ fontSize: 12, color: '#94a3b8', marginBottom: 10 }}>
            Algorithm Benchmark ({comparison.candidate_passes} candidate passes over 24h)
          </div>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
            <thead>
              <tr style={{ borderBottom: '1px solid #1e293b', color: '#64748b', textAlign: 'left' }}>
                <th style={{ padding: '8px 10px' }}>Algorithm</th>
                <th style={{ padding: '8px 10px' }}>Contacts</th>
                <th style={{ padding: '8px 10px' }}>Total Value</th>
                <th style={{ padding: '8px 10px' }}>Optimality Gap</th>
                <th style={{ padding: '8px 10px' }}>Utilization</th>
                <th style={{ padding: '8px 10px' }}>Sats Served</th>
                <th style={{ padding: '8px 10px' }}>Proved Optimal</th>
                <th style={{ padding: '8px 10px' }}>Wall Time</th>
              </tr>
            </thead>
            <tbody>
              {comparison.comparisons.map(row => (
                <tr key={row.algorithm} style={{
                  borderBottom: '1px solid #0f1525',
                  background: row.algorithm === algo ? '#0f1e35' : 'transparent',
                }}>
                  <td style={{ padding: '8px 10px', fontWeight: 600, color: row.proved_optimal ? '#4ade80' : '#e2e8f0' }}>
                    {row.algorithm}
                  </td>
                  <td style={{ padding: '8px 10px' }}>{row.contacts_scheduled}</td>
                  <td style={{ padding: '8px 10px', fontFamily: 'monospace' }}>{row.total_value.toFixed(2)}</td>
                  <td style={{ padding: '8px 10px', color: row.optimality_gap_pct === 0 ? '#4ade80' : '#fbbf24' }}>
                    {row.optimality_gap_pct.toFixed(2)}%
                  </td>
                  <td style={{ padding: '8px 10px' }}>{row.antenna_utilization_pct.toFixed(2)}%</td>
                  <td style={{ padding: '8px 10px' }}>{row.distinct_satellites_served}</td>
                  <td style={{ padding: '8px 10px' }}>{row.proved_optimal ? '✓ Yes' : 'Heuristic'}</td>
                  <td style={{ padding: '8px 10px', fontFamily: 'monospace', color: '#94a3b8' }}>{row.wall_clock_s.toFixed(4)}s</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {schedule && (
        <div style={{ background: '#080c18', border: '1px solid #1e293b', borderRadius: 8, padding: 16 }}>
          <div style={{ fontSize: 12, color: '#94a3b8', marginBottom: 10 }}>
            Selected Contact Timeline — <strong style={{ color: '#e2e8f0' }}>{schedule.algorithm}</strong> ({schedule.scheduled_contacts.length} contacts)
          </div>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 11 }}>
            <thead>
              <tr style={{ borderBottom: '1px solid #1e293b', color: '#64748b', textAlign: 'left' }}>
                <th style={{ padding: '7px 10px' }}>#</th>
                <th style={{ padding: '7px 10px' }}>Satellite</th>
                <th style={{ padding: '7px 10px' }}>AOS (UTC)</th>
                <th style={{ padding: '7px 10px' }}>LOS (UTC)</th>
                <th style={{ padding: '7px 10px' }}>Duration</th>
                <th style={{ padding: '7px 10px' }}>Max El</th>
                <th style={{ padding: '7px 10px' }}>AOS → LOS Az</th>
                <th style={{ padding: '7px 10px' }}>Value</th>
              </tr>
            </thead>
            <tbody>
              {schedule.scheduled_contacts.map((c, idx) => (
                <tr key={`${c.norad_id}:${c.aos}`} style={{ borderBottom: '1px solid #0f1525' }}>
                  <td style={{ padding: '7px 10px', color: '#64748b' }}>{idx + 1}</td>
                  <td style={{ padding: '7px 10px', fontWeight: 600 }}>{c.satellite}</td>
                  <td style={{ padding: '7px 10px', fontFamily: 'monospace' }}>{c.aos.slice(0, 19).replace('T', ' ')}</td>
                  <td style={{ padding: '7px 10px', fontFamily: 'monospace' }}>{c.los.slice(0, 19).replace('T', ' ')}</td>
                  <td style={{ padding: '7px 10px' }}>{c.duration_s}s</td>
                  <td style={{ padding: '7px 10px', color: '#38bdf8' }}>{c.max_elevation_deg}°</td>
                  <td style={{ padding: '7px 10px', color: '#94a3b8' }}>{c.aos_azimuth_deg}° → {c.los_azimuth_deg}°</td>
                  <td style={{ padding: '7px 10px', fontFamily: 'monospace', color: '#4ade80' }}>{c.value}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

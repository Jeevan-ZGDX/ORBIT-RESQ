import { useState, useEffect, useCallback } from 'react'
import Plot from 'react-plotly.js'
import { getJson } from '../api.js'

export default function AutonomyPanel({ satId, stationId }) {
  const [policy, setPolicy] = useState('ppo')
  const [numTargets, setNumTargets] = useState(40)
  const [sim, setSim] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const runSimulation = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      const data = await getJson(
        `/api/simulate?sat_id=${encodeURIComponent(satId || '25544')}&station_id=${encodeURIComponent(stationId || 'hyderabad')}&policy=${encodeURIComponent(policy)}&num_targets=${numTargets}`,
        { maxAge: 0 }
      )
      setSim(data)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }, [satId, stationId, policy, numTargets])

  useEffect(() => {
    runSimulation()
  }, [runSimulation])

  return (
    <div style={{ flex: 1, overflowY: 'auto', padding: 20, background: '#0a0e1a', color: '#e2e8f0' }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 16, flexWrap: 'wrap' }}>
        <div>
          <h2 style={{ margin: 0, fontSize: 16, color: '#a78bfa' }}>
            Argus-RL On-Board Spacecraft Autonomy & Resource Dynamics
          </h2>
          <div style={{ fontSize: 12, color: '#94a3b8', marginTop: 2 }}>
            Gymnasium EOSchedulingEnv · Stable-Baselines3 PPO vs Lookahead & Greedy Baselines
          </div>
        </div>

        <div style={{ marginLeft: 'auto', display: 'flex', gap: 10, alignItems: 'center' }}>
          <label style={{ fontSize: 12, color: '#94a3b8' }}>
            Policy:
            <select
              value={policy}
              onChange={e => setPolicy(e.target.value)}
              style={{
                marginLeft: 6, background: '#1e293b', color: '#e2e8f0',
                border: '1px solid #334155', borderRadius: 6, padding: '5px 8px', fontSize: 12,
              }}
            >
              <option value="ppo">PPO Neural Policy (SB3)</option>
              <option value="lookahead">Lookahead Heuristic</option>
              <option value="greedy">Greedy Value Density</option>
              <option value="fcfs">FCFS Greedy</option>
              <option value="random">Random Baseline</option>
            </select>
          </label>

          <label style={{ fontSize: 12, color: '#94a3b8' }}>
            Targets:
            <input
              type="number"
              min="10"
              max="200"
              value={numTargets}
              onChange={e => setNumTargets(Number(e.target.value) || 40)}
              style={{
                marginLeft: 6, width: 64, background: '#1e293b', color: '#e2e8f0',
                border: '1px solid #334155', borderRadius: 6, padding: '5px 8px', fontSize: 12,
              }}
            />
          </label>

          <button
            onClick={runSimulation}
            disabled={loading}
            style={{
              padding: '6px 14px', borderRadius: 6, border: '1px solid #a78bfa',
              background: '#2d1b69', color: '#a78bfa', cursor: 'pointer', fontSize: 12, fontWeight: 600,
            }}
          >
            {loading ? 'Simulating…' : 'Run Mission Sim'}
          </button>
        </div>
      </div>

      {error && <div style={{ padding: 10, background: '#3f1515', color: '#fca5a5', borderRadius: 6, marginBottom: 14 }}>{error}</div>}

      {sim && (
        <>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))', gap: 12, marginBottom: 18 }}>
            <MetricCard label="Targets Imaged" value={`${sim.targets_imaged} / ${sim.targets_encountered}`} color="#38bdf8" />
            <MetricCard label="Scientific Value" value={sim.total_value_captured.toFixed(2)} color="#4ade80" />
            <MetricCard label="Data Downlinked" value={`${sim.total_data_downlinked_gb} / ${sim.total_data_generated_gb} GB`} color="#a78bfa" />
            <MetricCard label="Scheduled Passes" value={sim.scheduled_downlinks} color="#fbbf24" />
            <MetricCard label="Final Battery SOC" value={`${sim.final_battery_soc_pct}%`} color="#4ade80" />
            <MetricCard label="Final SSMM Used" value={`${sim.final_ssmm_occupancy_pct}%`} color="#f472b6" />
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
            <div style={{ background: '#080c18', border: '1px solid #1e293b', borderRadius: 8, padding: 12 }}>
              <Plot
                data={[
                  {
                    x: sim.timeseries.map(d => d.t),
                    y: sim.timeseries.map(d => d.battery_soc),
                    type: 'scatter', mode: 'lines', name: 'Battery SOC (%)',
                    line: { color: '#4ade80', width: 2 },
                  },
                  {
                    x: sim.timeseries.map(d => d.t),
                    y: sim.timeseries.map(d => d.ssmm_pct),
                    type: 'scatter', mode: 'lines', name: 'SSMM Storage (%)',
                    line: { color: '#a78bfa', width: 2 },
                  },
                ]}
                layout={{
                  title: { text: 'Battery SOC & Mass Memory Buffer (%)', font: { color: '#e2e8f0', size: 13 } },
                  paper_bgcolor: '#080c18', plot_bgcolor: '#0a0e1a',
                  font: { color: '#94a3b8', size: 10 },
                  xaxis: { gridcolor: '#1e293b' },
                  yaxis: { gridcolor: '#1e293b', range: [0, 105] },
                  margin: { l: 40, r: 20, t: 40, b: 40 },
                  legend: { orientation: 'h', y: -0.2 },
                }}
                style={{ width: '100%', height: 320 }}
                useResizeHandler
              />
            </div>

            <div style={{ background: '#080c18', border: '1px solid #1e293b', borderRadius: 8, padding: 12 }}>
              <Plot
                data={[
                  {
                    x: sim.timeseries.map(d => d.t),
                    y: sim.timeseries.map(d => d.bus_voltage),
                    type: 'scatter', mode: 'lines', name: 'Bus Voltage (V)',
                    line: { color: '#38bdf8', width: 2 },
                  },
                  {
                    x: sim.timeseries.map(d => d.t),
                    y: sim.timeseries.map(d => d.payload_temp),
                    type: 'scatter', mode: 'lines', name: 'Payload Temp (°C)',
                    line: { color: '#fbbf24', width: 2 },
                  },
                ]}
                layout={{
                  title: { text: 'EPS Bus Voltage & Optical Payload Thermal Inertia', font: { color: '#e2e8f0', size: 13 } },
                  paper_bgcolor: '#080c18', plot_bgcolor: '#0a0e1a',
                  font: { color: '#94a3b8', size: 10 },
                  xaxis: { gridcolor: '#1e293b' },
                  yaxis: { gridcolor: '#1e293b' },
                  margin: { l: 40, r: 20, t: 40, b: 40 },
                  legend: { orientation: 'h', y: -0.2 },
                }}
                style={{ width: '100%', height: 320 }}
                useResizeHandler
              />
            </div>
          </div>
        </>
      )}
    </div>
  )
}

function MetricCard({ label, value, color }) {
  return (
    <div style={{ background: '#080c18', border: '1px solid #1e293b', borderRadius: 8, padding: '12px 14px' }}>
      <div style={{ fontSize: 11, color: '#64748b' }}>{label}</div>
      <div style={{ fontSize: 18, fontWeight: 700, color, marginTop: 4 }}>{value}</div>
    </div>
  )
}

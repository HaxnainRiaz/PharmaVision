import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  BarChart3,
  Camera,
  Cpu,
  CreditCard,
  Download,
  Film,
  Layers,
  LayoutDashboard,
  QrCode,
  Ruler,
  Settings,
  ShieldAlert,
} from 'lucide-react';
import { apiFetch, formatSeconds } from './api';
import { EChart } from './components/EChart';
import { VideoAnalyzerPlayer } from './components/VideoAnalyzerPlayer';

type TabKey =
  | 'overview'
  | 'live'
  | 'cameras'
  | 'zones'
  | 'calibration'
  | 'events'
  | 'videos'
  | 'pos'
  | 'models'
  | 'settings';

const NAV_ITEMS: { key: TabKey; label: string; icon: any }[] = [
  { key: 'overview', label: 'Overview', icon: LayoutDashboard },
  { key: 'live', label: 'Live Monitoring', icon: Activity },
  { key: 'cameras', label: 'Cameras & QR', icon: Camera },
  { key: 'zones', label: 'Zone Editor', icon: Layers },
  { key: 'calibration', label: 'Calibration', icon: Ruler },
  { key: 'events', label: 'Events & Review', icon: ShieldAlert },
  { key: 'videos', label: 'Video Analysis', icon: Film },
  { key: 'pos', label: 'POS & Cash', icon: CreditCard },
  { key: 'models', label: 'Models & Health', icon: Cpu },
  { key: 'settings', label: 'Settings & Reports', icon: Settings },
];

export default function App() {
  const [tab, setTab] = useState<TabKey>('overview');
  const [telemetry, setTelemetry] = useState<any>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [analytics, setAnalytics] = useState<any>(null);
  const [cameras, setCameras] = useState<any[]>([]);
  const [zones, setZones] = useState<any[]>([]);
  const [events, setEvents] = useState<any[]>([]);
  const [videoJobs, setVideoJobs] = useState<any[]>([]);
  const [posTxs, setPosTxs] = useState<any[]>([]);
  const [modelsData, setModelsData] = useState<any>(null);
  const [profilesData, setProfilesData] = useState<any>(null);
  const [auditLogs, setAuditLogs] = useState<any[]>([]);
  const [pairingSessions, setPairingSessions] = useState<any[]>([]);
  const [qrResult, setQrResult] = useState<any>(null);

  // Forms state
  const [camForm, setCamForm] = useState({ name: 'Entrance Webcam', source_type: 'webcam', stream_url: '0', substream_url: '', location: 'Main Entrance', target_fps: 2 });
  const [pairName, setPairName] = useState('Mobile Camera 1');
  const [eventFilterStatus, setEventFilterStatus] = useState('');
  const [eventFilterSeverity, setEventFilterSeverity] = useState('');
  const [selectedEvidence, setSelectedEvidence] = useState<any>(null);
  const [activePlayerJob, setActivePlayerJob] = useState<any>(null);
  const [liveLogFilter, setLiveLogFilter] = useState('');
  const [uploadCamId, setUploadCamId] = useState('');
  const [daysWindow, setDaysWindow] = useState(7);

  // Zone editor state
  const [zoneCamId, setZoneCamId] = useState('');
  const [zoneName, setZoneName] = useState('Entrance Line');
  const [zoneType, setZoneType] = useState('entrance_exit_line');
  const [zoneGeom, setZoneGeom] = useState<'line' | 'polygon'>('line');
  const [draftPoints, setDraftPoints] = useState<number[][]>([]);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // Calibration state
  const [calCamId, setCalCamId] = useState('');
  const [calResult, setCalResult] = useState<any>(null);
  const [imgPtsText, setImgPtsText] = useState('[[0.1,0.8],[0.9,0.8],[0.8,0.3],[0.2,0.3]]');
  const [worldPtsText, setWorldPtsText] = useState('[[0,0],[4,0],[4,3],[0,3]]');
  const [measureRes, setMeasureRes] = useState<any>(null);

  const loadCore = useCallback(async () => {
    try {
      const [cams, zns, evts, ana] = await Promise.all([
        apiFetch<any[]>('/cameras'),
        apiFetch<any[]>('/zones'),
        apiFetch<any[]>(`/events?limit=100${eventFilterStatus ? `&review_status=${eventFilterStatus}` : ''}${eventFilterSeverity ? `&severity=${eventFilterSeverity}` : ''}`),
        apiFetch<any>(`/analytics/overview?days=${daysWindow}`),
      ]);
      setCameras(cams);
      setZones(zns);
      setEvents(evts);
      setAnalytics(ana);
      if (!zoneCamId && cams[0]) setZoneCamId(cams[0].id);
      if (!calCamId && cams[0]) setCalCamId(cams[0].id);
      setError(null);
    } catch (err: any) {
      setError(err?.message || 'Backend API unreachable');
    }
  }, [daysWindow, eventFilterStatus, eventFilterSeverity, zoneCamId, calCamId]);

  const loadTabExtras = useCallback(async () => {
    try {
      if (tab === 'videos') setVideoJobs(await apiFetch('/videos/jobs'));
      if (tab === 'pos') setPosTxs(await apiFetch('/pos/transactions'));
      if (tab === 'models') setModelsData(await apiFetch('/models'));
      if (tab === 'cameras') setPairingSessions(await apiFetch('/pairing/sessions'));
      if (tab === 'settings') {
        const [p, a] = await Promise.all([apiFetch('/profiles'), apiFetch('/audit-logs?limit=40')]);
        setProfilesData(p);
        setAuditLogs(a);
      }
      if (tab === 'calibration' && calCamId) {
        setCalResult(await apiFetch(`/calibrations/${calCamId}`));
      }
    } catch (err: any) {
      setError(err?.message || 'Failed loading tab data');
    }
  }, [tab, calCamId]);

  useEffect(() => {
    loadCore();
    const id = setInterval(loadCore, 5000);
    return () => clearInterval(id);
  }, [loadCore]);

  useEffect(() => {
    loadTabExtras();
    if (tab === 'videos') {
      const id = setInterval(loadTabExtras, 2500);
      return () => clearInterval(id);
    }
  }, [tab, loadTabExtras]);

  // WebSocket live telemetry
  useEffect(() => {
    const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${window.location.host}/ws/telemetry`);
    ws.onopen = () => setWsConnected(true);
    ws.onclose = () => setWsConnected(false);
    ws.onmessage = (ev) => {
      try { setTelemetry(JSON.parse(ev.data)); } catch { /* ignore */ }
    };
    return () => ws.close();
  }, []);

  // Redraw Zone Editor canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // subtle grid
    ctx.strokeStyle = 'rgba(148,163,184,0.12)';
    for (let x = 0; x < canvas.width; x += 40) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, canvas.height); ctx.stroke(); }
    for (let y = 0; y < canvas.height; y += 40) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(canvas.width, y); ctx.stroke(); }

    // existing zones for camera
    zones.filter((z) => z.camera_id === zoneCamId).forEach((z) => {
      const pts: number[][] = z.points || [];
      if (!pts.length) return;
      ctx.strokeStyle = z.color || '#38bdf8';
      ctx.lineWidth = 2;
      ctx.beginPath();
      pts.forEach((p, i) => {
        const px = p[0] * canvas.width;
        const py = p[1] * canvas.height;
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      if (z.geometry_type === 'polygon') ctx.closePath();
      ctx.stroke();
      ctx.fillStyle = z.color || '#38bdf8';
      ctx.font = '12px system-ui';
      ctx.fillText(z.name, pts[0][0] * canvas.width + 4, pts[0][1] * canvas.height - 6);
    });

    // draft points
    if (draftPoints.length) {
      ctx.strokeStyle = '#22c55e';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      draftPoints.forEach((p, i) => {
        const px = p[0] * canvas.width;
        const py = p[1] * canvas.height;
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      if (zoneGeom === 'polygon' && draftPoints.length >= 3) ctx.closePath();
      ctx.stroke();
      draftPoints.forEach((p) => {
        ctx.fillStyle = '#22c55e';
        ctx.beginPath();
        ctx.arc(p[0] * canvas.width, p[1] * canvas.height, 4, 0, Math.PI * 2);
        ctx.fill();
      });
    }
  }, [zones, zoneCamId, draftPoints, zoneGeom, tab]);

  const hw = telemetry?.hardware;
  const inf = telemetry?.inference;
  const k = analytics?.kpis;

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-dot" />
          <div>
            <h1>Edge Vision</h1>
            <span>Retail & Loss Prevention</span>
          </div>
        </div>
        {NAV_ITEMS.map(({ key, label, icon: Icon }) => (
          <button key={key} className={`nav-btn ${tab === key ? 'active' : ''}`} onClick={() => setTab(key)}>
            <Icon size={16} />
            {label}
          </button>
        ))}
      </aside>

      <div className="main">
        <header className="topbar">
          <h2>{NAV_ITEMS.find((n) => n.key === tab)?.label}</h2>
          <div className="status-pills">
            <span className={`pill ${wsConnected ? 'ok' : 'warn'}`}>{wsConnected ? 'Live WS' : 'Reconnecting'}</span>
            {hw && <span className={`pill ${hw.throttled ? 'alert' : ''}`}>CPU {hw.cpu_percent}% · RAM {hw.ram_percent}%</span>}
            {inf && <span className="pill">{inf.engine ? `${inf.engine} · ${inf.last_latency_ms}ms` : 'Model not loaded'}</span>}
            {hw && <span className="pill">Profile: {hw.active_profile}</span>}
          </div>
        </header>

        <div className="content">
          {error && <div className="error-box">{error}</div>}

          {/* OVERVIEW */}
          {tab === 'overview' && (
            <>
              <div className="form-row" style={{ justifyContent: 'space-between' }}>
                <div className="notice" style={{ margin: 0, flex: 1 }}>
                  <strong>Data integrity:</strong> {analytics?.data_quality_note || 'Loading live analytics...'}
                </div>
                <select value={daysWindow} onChange={(e) => setDaysWindow(Number(e.target.value))}>
                  <option value={1}>Last 24h</option>
                  <option value={7}>Last 7 days</option>
                  <option value={30}>Last 30 days</option>
                </select>
              </div>
              <div style={{ height: 14 }} />
              <div className="grid-4">
                <div className="card"><div className="kpi-label">Total Visits</div><div className="kpi-val">{k?.total_visits ?? 0}</div><div className="kpi-sub">Entries: {k?.entries ?? 0} · Exits: {k?.exits ?? 0}</div></div>
                <div className="card"><div className="kpi-label">Est. Occupancy</div><div className="kpi-val">{k?.current_occupancy_estimate ?? 0}</div><div className="kpi-sub">Cameras online: {k?.cameras_online ?? 0}/{k?.cameras_total ?? 0}</div></div>
                <div className="card"><div className="kpi-label">Reviewable Alerts</div><div className="kpi-val">{k?.unreviewed_alerts ?? 0}</div><div className="kpi-sub">Total events: {k?.total_events ?? 0}</div></div>
                <div className="card"><div className="kpi-label">Conversion Rate</div><div className="kpi-val">{k?.conversion_rate_percent != null ? `${k.conversion_rate_percent}%` : 'N/A'}</div><div className="kpi-sub">Verified: {k?.verified_purchasing_visits ?? 0} · Unknown: {k?.unknown_purchase_visits ?? 0}</div></div>
                <div className="card"><div className="kpi-label">Avg Dwell Time</div><div className="kpi-val">{formatSeconds(k?.avg_dwell_seconds)}</div><div className="kpi-sub">Peak hour: {k?.peak_hour != null ? `${k.peak_hour}:00` : '—'}</div></div>
                <div className="card"><div className="kpi-label">Avg Queue Wait</div><div className="kpi-val">{formatSeconds(k?.avg_queue_wait_seconds)}</div><div className="kpi-sub">Service: {formatSeconds(k?.avg_service_seconds)}</div></div>
                <div className="card"><div className="kpi-label">POS Transactions</div><div className="kpi-val">{k?.pos_transactions_total ?? 0}</div><div className="kpi-sub">Matched: {k?.pos_matched ?? 0} · Unmatched: {k?.pos_unmatched ?? 0}</div></div>
                <div className="card"><div className="kpi-label">Verified Revenue</div><div className="kpi-val">{k?.pos_revenue_verified != null ? `PKR ${k.pos_revenue_verified.toLocaleString()}` : 'No POS'}</div><div className="kpi-sub">Never inferred from video</div></div>
              </div>

              <div className="grid-2">
                <div className="card">
                  <h3>Hourly Activity Distribution</h3>
                  <EChart option={{
                    backgroundColor: 'transparent',
                    tooltip: { trigger: 'axis' },
                    xAxis: { type: 'category', data: (analytics?.hourly_distribution || []).map((d: any) => `${d.hour}:00`), axisLabel: { color: '#94a3b8' } },
                    yAxis: { type: 'value', axisLabel: { color: '#94a3b8' }, splitLine: { lineStyle: { color: '#1e293b' } } },
                    series: [{ type: 'bar', data: (analytics?.hourly_distribution || []).map((d: any) => d.events), itemStyle: { color: '#38bdf8', borderRadius: [4, 4, 0, 0] } }],
                    grid: { left: 40, right: 16, top: 16, bottom: 28 },
                  }} />
                </div>
                <div className="card">
                  <h3>Event Types Breakdown</h3>
                  <EChart option={{
                    backgroundColor: 'transparent',
                    tooltip: { trigger: 'item' },
                    series: [{
                      type: 'pie',
                      radius: ['42%', '72%'],
                      label: { color: '#cbd5e1', fontSize: 11 },
                      data: (analytics?.event_types || []).length
                        ? analytics.event_types.map((e: any) => ({ name: e.event_type, value: e.count }))
                        : [{ name: 'No events yet', value: 1, itemStyle: { color: '#1e293b' } }],
                    }],
                  }} />
                </div>
              </div>
            </>
          )}

          {/* LIVE MONITORING — Side-by-side: Camera LEFT | Live Activity Log & Evidence RIGHT */}
          {tab === 'live' && (
            <>
              <div className="color-legend">
                <strong>Overlay colors:</strong>
                <span><i className="swatch" style={{ background: '#3b82f6' }} />Person</span>
                <span><i className="swatch" style={{ background: '#facc15' }} />Phone</span>
                <span><i className="swatch" style={{ background: '#ef4444' }} />Medicine / Bottle / Product</span>
                <span><i className="swatch" style={{ background: '#a855f7' }} />Bag / Backpack</span>
                <span><i className="swatch" style={{ background: '#22c55e' }} />Cash / Drawer</span>
                <span><i className="swatch" style={{ background: '#22d3ee' }} />Other</span>
              </div>
              {cameras.length === 0 && <div className="card empty">No cameras configured yet. Add a webcam or RTSP stream in <strong>Cameras &amp; QR</strong>.</div>}
              {cameras.map((cam) => {
                const camEvents = events
                  .filter((e) => e.camera_id === cam.id || (!e.camera_id && cam.source_type === 'webcam'))
                  .filter((e) => !liveLogFilter || e.summary.toLowerCase().includes(liveLogFilter.toLowerCase()) || e.event_type.toLowerCase().includes(liveLogFilter.toLowerCase()))
                  .slice(0, 40);
                return (
                  <div className="cam-split" key={cam.id}>
                    <div className="card">
                      <div className="form-row" style={{ justifyContent: 'space-between', marginBottom: 8 }}>
                        <div>
                          <strong style={{ fontSize: 15 }}>{cam.name}</strong>
                          <span className="kpi-sub" style={{ marginLeft: 10 }}>{cam.location || cam.source_type}</span>
                        </div>
                        <span className={`badge ${cam.status}`}>{cam.status}</span>
                      </div>
                      <div className="stream-box">
                        {cam.status === 'online'
                          ? <img src={`/api/cameras/${cam.id}/stream`} alt={cam.name} />
                          : <span>{cam.last_error || 'Camera offline or waiting for first frame...'}</span>}
                      </div>
                      <div className="kpi-sub" style={{ marginTop: 10 }}>
                        Capture: <strong>{cam.capture_fps ?? 0} FPS</strong> · Preview: <strong>{cam.preview_fps ?? 0} FPS</strong> · AI: <strong>{cam.effective_fps} FPS</strong> · Latency: <strong>{cam.last_latency_ms} ms</strong> · Tracks: <strong>{cam.active_tracks}</strong> · Dropped: <strong>{cam.dropped_frames ?? 0}</strong>
                      </div>
                    </div>

                    <div className="card" style={{ display: 'flex', flexDirection: 'column' }}>
                      <div className="form-row" style={{ justifyContent: 'space-between', marginBottom: 8 }}>
                        <strong style={{ fontSize: 14 }}>Live Logs &amp; Reports — {cam.name}</strong>
                        <input placeholder="Filter logs..." value={liveLogFilter} onChange={(e) => setLiveLogFilter(e.target.value)} style={{ width: 140, padding: '4px 8px', fontSize: 12 }} />
                      </div>
                      <div className="live-log" style={{ flex: 1 }}>
                        {camEvents.length === 0 ? <div className="empty" style={{ padding: 18 }}>No activity recorded for this camera yet.</div> : camEvents.map((e) => (
                          <div
                            key={e.id}
                            className={`live-log-item ${selectedEvidence?.id === e.id ? 'selected' : ''}`}
                            onClick={() => setSelectedEvidence(e)}
                          >
                            <div>
                              <code>{new Date(e.timestamp).toLocaleTimeString()}</code> — {e.summary}
                              <div className="kpi-sub">Track: {e.track_id ?? '—'} · Conf: {Math.round((e.confidence || 0) * 100)}% · {e.review_status}</div>
                            </div>
                            <span className={`badge ${e.severity}`}>{e.event_type}</span>
                          </div>
                        ))}
                      </div>
                      {selectedEvidence && (
                        <div style={{ marginTop: 10, borderTop: '1px solid var(--border)', paddingTop: 10 }}>
                          <div className="form-row" style={{ justifyContent: 'space-between', marginBottom: 6 }}>
                            <strong style={{ fontSize: 12 }}>Selected Evidence</strong>
                            <button className="btn small secondary" onClick={() => setSelectedEvidence(null)}>Clear</button>
                          </div>
                          {selectedEvidence.evidence_image_url
                            ? <img src={selectedEvidence.evidence_image_url} alt="Evidence" style={{ width: '100%', maxHeight: 200, objectFit: 'contain', borderRadius: 6, background: '#000' }} />
                            : <div className="kpi-sub">No image snapshot saved for this event.</div>}
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}
            </>
          )}

          {/* CAMERAS & QR PAIRING */}
          {tab === 'cameras' && (
            <div className="grid-2">
              <div className="card">
                <h3>Add Camera (Webcam / RTSP / ONVIF)</h3>
                <div className="form-row">
                  <label>Name<input value={camForm.name} onChange={(e) => setCamForm({ ...camForm, name: e.target.value })} /></label>
                  <label>Type
                    <select value={camForm.source_type} onChange={(e) => setCamForm({ ...camForm, source_type: e.target.value })}>
                      <option value="webcam">USB Webcam</option>
                      <option value="rtsp">RTSP / DVR / NVR</option>
                      <option value="onvif">ONVIF</option>
                    </select>
                  </label>
                </div>
                <div className="form-row">
                  <label style={{ flex: 1 }}>Main Stream / Device Index<input value={camForm.stream_url} onChange={(e) => setCamForm({ ...camForm, stream_url: e.target.value })} /></label>
                  <label style={{ flex: 1 }}>Substream (AI, optional)<input value={camForm.substream_url} onChange={(e) => setCamForm({ ...camForm, substream_url: e.target.value })} /></label>
                </div>
                <div className="form-row">
                  <label>Location<input value={camForm.location} onChange={(e) => setCamForm({ ...camForm, location: e.target.value })} /></label>
                  <label>Target FPS<input type="number" step="0.5" min="0.5" max="15" value={camForm.target_fps} onChange={(e) => setCamForm({ ...camForm, target_fps: Number(e.target.value) })} /></label>
                  <button className="btn" onClick={async () => {
                    await apiFetch('/cameras', { method: 'POST', body: JSON.stringify(camForm) });
                    loadCore();
                  }}>Add &amp; Start</button>
                </div>

                <table>
                  <thead><tr><th>Name</th><th>Type</th><th>Status</th><th>Actions</th></tr></thead>
                  <tbody>
                    {cameras.map((c) => (
                      <tr key={c.id}>
                        <td>{c.name}</td><td>{c.source_type}</td>
                        <td><span className={`badge ${c.status}`}>{c.status}</span></td>
                        <td style={{ display: 'flex', gap: 6 }}>
                          <button className="btn small secondary" onClick={async () => { await apiFetch(`/cameras/${c.id}/${c.enabled ? 'stop' : 'start'}`, { method: 'POST' }); loadCore(); }}>{c.enabled ? 'Stop' : 'Start'}</button>
                          <button className="btn small danger" onClick={async () => { await apiFetch(`/cameras/${c.id}`, { method: 'DELETE' }); loadCore(); }}>Delete</button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="card">
                <h3><QrCode size={15} style={{ verticalAlign: 'middle', marginRight: 6 }} />Mobile Camera QR Pairing</h3>
                <div className="form-row">
                  <label style={{ flex: 1 }}>Mobile Camera Name<input value={pairName} onChange={(e) => setPairName(e.target.value)} /></label>
                  <button className="btn" onClick={async () => {
                    const res = await apiFetch('/pairing/create', { method: 'POST', body: JSON.stringify({ camera_name: pairName }) });
                    setQrResult(res);
                    loadTabExtras();
                  }}>Generate QR</button>
                </div>
                {qrResult && (
                  <div style={{ textAlign: 'center', margin: '12px 0' }}>
                    <img src={qrResult.qr_data_url} alt="Pairing QR" style={{ width: 180, height: 180, background: '#fff', padding: 6, borderRadius: 8 }} />
                    <div className="kpi-sub" style={{ marginTop: 8 }}>HTTPS URL: <code>{qrResult.pairing_url}</code> (LAN IP: {qrResult.lan_ip})</div>
                    <div style={{ marginTop: 8 }}>
                      <a className="btn small secondary" href="/api/pairing/cert.crt">Download Local TLS Cert</a>
                    </div>
                    <ul style={{ textAlign: 'left', fontSize: 12, color: '#94a3b8' }}>
                      {(qrResult.notes || []).map((n: string, i: number) => <li key={i}>{n}</li>)}
                    </ul>
                  </div>
                )}
                {pairingSessions.length > 0 && (
                  <table>
                    <thead><tr><th>Name</th><th>LAN IP</th><th>Status</th></tr></thead>
                    <tbody>{pairingSessions.map((s) => <tr key={s.id}><td>{s.camera_name}</td><td>{s.lan_ip}</td><td><span className="badge">{s.status}</span></td></tr>)}</tbody>
                  </table>
                )}
              </div>
            </div>
          )}

          {/* ZONE EDITOR */}
          {tab === 'zones' && (
            <div className="grid-2">
              <div className="card">
                <h3>Draw Zone or Boundary Line</h3>
                <div className="form-row">
                  <label>Camera
                    <select value={zoneCamId} onChange={(e) => setZoneCamId(e.target.value)}>
                      {cameras.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
                    </select>
                  </label>
                  <label>Name<input value={zoneName} onChange={(e) => setZoneName(e.target.value)} /></label>
                  <label>Type
                    <select value={zoneType} onChange={(e) => setZoneType(e.target.value)}>
                      <option value="entrance_exit_line">Entrance/Exit Line</option>
                      <option value="cash_counter">Cash Counter</option>
                      <option value="cash_drawer">Cash Drawer</option>
                      <option value="queue">Queue Zone</option>
                      <option value="product_shelf">Product Shelf</option>
                      <option value="employee_area">Employee Area</option>
                      <option value="customer_area">Customer Area</option>
                      <option value="waiting_area">Waiting Area</option>
                      <option value="restricted_area">Restricted Area</option>
                    </select>
                  </label>
                  <label>Geometry
                    <select value={zoneGeom} onChange={(e) => { setZoneGeom(e.target.value as any); setDraftPoints([]); }}>
                      <option value="line">Line (2 pts)</option>
                      <option value="polygon">Polygon (3+ pts)</option>
                    </select>
                  </label>
                </div>
                <div className="zone-canvas-wrap">
                  <canvas
                    ref={canvasRef}
                    width={640}
                    height={360}
                    onClick={(e) => {
                      const rect = e.currentTarget.getBoundingClientRect();
                      const nx = (e.clientX - rect.left) / rect.width;
                      const ny = (e.clientY - rect.top) / rect.height;
                      setDraftPoints((prev) => zoneGeom === 'line' && prev.length >= 2 ? [[nx, ny]] : [...prev, [Number(nx.toFixed(3)), Number(ny.toFixed(3))]]);
                    }}
                  />
                </div>
                <div className="form-row" style={{ marginTop: 10 }}>
                  <button className="btn secondary" onClick={() => setDraftPoints([])}>Clear Points</button>
                  <button className="btn" disabled={!zoneCamId || draftPoints.length < (zoneGeom === 'line' ? 2 : 3)} onClick={async () => {
                    await apiFetch('/zones', {
                      method: 'POST',
                      body: JSON.stringify({ camera_id: zoneCamId, name: zoneName, zone_type: zoneType, geometry_type: zoneGeom, points: draftPoints }),
                    });
                    setDraftPoints([]);
                    loadCore();
                  }}>Save Zone</button>
                </div>
              </div>

              <div className="card">
                <h3>Configured Zones</h3>
                {zones.length === 0 ? <div className="empty">No zones defined yet. Click on the canvas to place points.</div> : (
                  <table>
                    <thead><tr><th>Name</th><th>Type</th><th>Geom</th><th></th></tr></thead>
                    <tbody>
                      {zones.map((z) => (
                        <tr key={z.id}>
                          <td>{z.name}</td><td>{z.zone_type}</td><td>{z.geometry_type}</td>
                          <td><button className="btn small danger" onClick={async () => { await apiFetch(`/zones/${z.id}`, { method: 'DELETE' }); loadCore(); }}>Delete</button></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            </div>
          )}

          {/* CALIBRATION */}
          {tab === 'calibration' && (
            <div className="card">
              <h3>Camera Homography Calibration (Meters / Centimeters)</h3>
              <div className="notice">Uncalibrated pixel distances are never reported as physical distances. Provide at least 4 matching normalized image points and ground-plane coordinates in meters.</div>
              <div className="form-row">
                <label>Camera
                  <select value={calCamId} onChange={(e) => setCalCamId(e.target.value)}>
                    {cameras.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
                  </select>
                </label>
              </div>
              <div className="grid-2">
                <label>Image Points (normalized [0..1] JSON)<textarea rows={3} value={imgPtsText} onChange={(e) => setImgPtsText(e.target.value)} /></label>
                <label>World Points (meters JSON)<textarea rows={3} value={worldPtsText} onChange={(e) => setWorldPtsText(e.target.value)} /></label>
              </div>
              <div className="form-row" style={{ marginTop: 10 }}>
                <button className="btn" disabled={!calCamId} onClick={async () => {
                  const res = await apiFetch('/calibrations', { method: 'POST', body: JSON.stringify({ camera_id: calCamId, image_points: JSON.parse(imgPtsText), world_points: JSON.parse(worldPtsText) }) });
                  setCalResult(res);
                }}>Compute &amp; Save Homography</button>
                <button className="btn secondary" disabled={!calCamId} onClick={async () => {
                  setMeasureRes(await apiFetch(`/calibrations/${calCamId}/measure`, { method: 'POST', body: JSON.stringify({ p1: [0.2, 0.7], p2: [0.8, 0.7] }) }));
                }}>Test Measure (0.2→0.8)</button>
              </div>
              {calResult && <div className="kpi-sub">Status: {calResult.calibrated ? `Calibrated (reprojection error: ${calResult.reprojection_error_m} m)` : 'Uncalibrated'}</div>}
              {measureRes && <div className="kpi-sub" style={{ marginTop: 6 }}>{measureRes.calibrated ? `Distance: ${measureRes.distance_m} m (${measureRes.distance_cm} cm)` : measureRes.note}</div>}
            </div>
          )}

          {/* EVENTS & REVIEW — Right-side full Event Details & Evidence Panel */}
          {tab === 'events' && (
            <div className="events-split">
              <div className="card">
                <div className="form-row" style={{ justifyContent: 'space-between' }}>
                  <h3 style={{ margin: 0 }}>Events &amp; Activity Logs ({events.length})</h3>
                  <div style={{ display: 'flex', gap: 8 }}>
                    <select value={eventFilterSeverity} onChange={(e) => setEventFilterSeverity(e.target.value)}>
                      <option value="">All severities</option>
                      <option value="info">Info</option>
                      <option value="warning">Warning</option>
                      <option value="alert">Alert</option>
                    </select>
                    <select value={eventFilterStatus} onChange={(e) => setEventFilterStatus(e.target.value)}>
                      <option value="">All review states</option>
                      <option value="unreviewed">Unreviewed</option>
                      <option value="verified">Verified</option>
                      <option value="dismissed">Dismissed</option>
                      <option value="escalated">Escalated</option>
                    </select>
                  </div>
                </div>
                {events.length === 0 ? <div className="empty">No events recorded yet. Upload a video or start a camera with zones.</div> : (
                  <div style={{ maxHeight: '72vh', overflowY: 'auto' }}>
                    <table>
                      <thead><tr><th>Time</th><th>Type</th><th>Severity</th><th>Summary</th><th>Status</th></tr></thead>
                      <tbody>
                        {events.map((e) => (
                          <tr
                            key={e.id}
                            className={`clickable-row ${selectedEvidence?.id === e.id ? 'selected' : ''}`}
                            onClick={() => setSelectedEvidence(e)}
                          >
                            <td style={{ whiteSpace: 'nowrap' }}>{new Date(e.timestamp).toLocaleString()}</td>
                            <td>{e.event_type}</td>
                            <td><span className={`badge ${e.severity}`}>{e.severity}</span></td>
                            <td>{e.summary}</td>
                            <td><span className={`badge ${e.review_status}`}>{e.review_status}</span></td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              <div className="card sticky-panel">
                <div className="form-row" style={{ justifyContent: 'space-between', marginBottom: 8 }}>
                  <h3 style={{ margin: 0 }}>Event Details &amp; Evidence</h3>
                  {selectedEvidence && <button className="btn small secondary" onClick={() => setSelectedEvidence(null)}>Clear</button>}
                </div>
                {!selectedEvidence ? (
                  <div className="empty">Click any event row on the left to inspect its full evidence image, metadata, and review controls here.</div>
                ) : (
                  <>
                    {selectedEvidence.evidence_image_url ? (
                      <img
                        src={selectedEvidence.evidence_image_url}
                        alt="Event Evidence"
                        style={{ width: '100%', maxHeight: 300, objectFit: 'contain', borderRadius: 8, background: '#000', border: '1px solid var(--border)' }}
                      />
                    ) : (
                      <div className="notice">No evidence image was captured for this event.</div>
                    )}
                    <div className="detail-kv">
                      <span>Event ID</span><td><code style={{ fontSize: 11 }}>{selectedEvidence.id}</code></td>
                      <span>Timestamp</span><td>{new Date(selectedEvidence.timestamp).toLocaleString()}</td>
                      <span>Event Type</span><td><strong>{selectedEvidence.event_type}</strong></td>
                      <span>Severity</span><td><span className={`badge ${selectedEvidence.severity}`}>{selectedEvidence.severity}</span></td>
                      <span>Fact Level</span><td>{selectedEvidence.fact_level}</td>
                      <span>Confidence</span><td>{Math.round((selectedEvidence.confidence || 0) * 100)}% (uncertainty {Math.round((selectedEvidence.uncertainty || 0) * 100)}%)</td>
                      <span>Track / Visit</span><td>Track #{selectedEvidence.track_id ?? '—'} · Visit {selectedEvidence.visit_id ? selectedEvidence.visit_id.slice(0, 8) : '—'}</td>
                      <span>Zone</span><td>{selectedEvidence.zone_name || '—'}</td>
                      <span>Transaction</span><td>{selectedEvidence.transaction_id || 'Unmatched / None'}</td>
                      <span>Review Status</span><td><span className={`badge ${selectedEvidence.review_status}`}>{selectedEvidence.review_status}</span></td>
                    </div>
                    <p style={{ fontSize: 13, color: '#cbd5e1', margin: '8px 0 12px' }}>{selectedEvidence.summary}</p>
                    <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                      <button className="btn small" onClick={async () => {
                        const updated = await apiFetch(`/events/${selectedEvidence.id}/review`, { method: 'PATCH', body: JSON.stringify({ review_status: 'verified' }) });
                        setSelectedEvidence(updated);
                        loadCore();
                      }}>Verify</button>
                      <button className="btn small secondary" onClick={async () => {
                        const updated = await apiFetch(`/events/${selectedEvidence.id}/review`, { method: 'PATCH', body: JSON.stringify({ review_status: 'dismissed' }) });
                        setSelectedEvidence(updated);
                        loadCore();
                      }}>Dismiss</button>
                      <button className="btn small danger" onClick={async () => {
                        const updated = await apiFetch(`/events/${selectedEvidence.id}/review`, { method: 'PATCH', body: JSON.stringify({ review_status: 'escalated' }) });
                        setSelectedEvidence(updated);
                        loadCore();
                      }}>Escalate</button>
                    </div>
                  </>
                )}
              </div>
            </div>
          )}

          {/* UPLOADED VIDEO ANALYSIS */}
          {tab === 'videos' && (
            <div className="card">
              <h3>Uploaded Video Analysis (Shared Pipeline)</h3>
              <div className="form-row">
                <label>Associate Camera Zones (optional)
                  <select value={uploadCamId} onChange={(e) => setUploadCamId(e.target.value)}>
                    <option value="">None</option>
                    {cameras.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
                  </select>
                </label>
                <label>Select Video File
                  <input type="file" accept="video/*" onChange={async (e) => {
                    const file = e.target.files?.[0];
                    if (!file) return;
                    const fd = new FormData();
                    fd.append('file', file);
                    if (uploadCamId) fd.append('camera_id', uploadCamId);
                    await apiFetch('/videos/upload', { method: 'POST', body: fd });
                    e.target.value = '';
                    loadTabExtras();
                  }} />
                </label>
              </div>
              {videoJobs.length === 0 ? <div className="empty">No video analysis jobs yet.</div> : (
                <table>
                  <thead><tr><th>File</th><th>Status</th><th>Progress</th><th>Detections</th><th>Events</th><th>Latency</th><th>Actions</th></tr></thead>
                  <tbody>
                    {videoJobs.map((j) => (
                      <tr key={j.id}>
                        <td>{j.filename}</td>
                        <td><span className={`badge ${j.status}`}>{j.status}</span></td>
                        <td>{j.progress_percent}%</td>
                        <td>{j.detections_count}</td>
                        <td>{j.events_count}</td>
                        <td>{j.avg_latency_ms ? `${j.avg_latency_ms}ms` : '—'}</td>
                        <td style={{ display: 'flex', gap: 6 }}>
                          {j.status === 'running' && <button className="btn small danger" onClick={() => apiFetch(`/videos/jobs/${j.id}/cancel`, { method: 'POST' })}>Cancel</button>}
                          {j.status === 'completed' && <button className="btn small" onClick={() => setActivePlayerJob(j)}>Play + Overlays</button>}
                          {j.report_url && <a className="btn small secondary" href={j.report_url} target="_blank" rel="noreferrer">Report</a>}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
              {activePlayerJob && (
                <VideoAnalyzerPlayer
                  jobId={activePlayerJob.id}
                  filename={activePlayerJob.filename}
                  onClose={() => setActivePlayerJob(null)}
                />
              )}
            </div>
          )}

          {/* POS & CASH */}
          {tab === 'pos' && (
            <div className="card">
              <h3>POS Integration &amp; Transaction Correlation</h3>
              <div className="form-row">
                <label>Import CSV / Excel
                  <input type="file" accept=".csv,.xlsx" onChange={async (e) => {
                    const f = e.target.files?.[0];
                    if (!f) return;
                    const fd = new FormData();
                    fd.append('file', f);
                    await apiFetch('/pos/import', { method: 'POST', body: fd });
                    loadTabExtras(); loadCore();
                  }} />
                </label>
                <button className="btn secondary" onClick={async () => { await apiFetch('/pos/simulate?count=10', { method: 'POST' }); loadTabExtras(); loadCore(); }}>Simulate 10 Mock TX</button>
                <button className="btn" onClick={async () => { await apiFetch('/pos/correlate', { method: 'POST' }); loadTabExtras(); loadCore(); }}>Correlate with Events</button>
              </div>
              {posTxs.length === 0 ? <div className="empty">No POS records imported yet. Import a CSV/XLSX or generate mock transactions to test correlation.</div> : (
                <table>
                  <thead><tr><th>TX ID</th><th>Time</th><th>Counter</th><th>Amount</th><th>Method</th><th>Source</th><th>Match</th></tr></thead>
                  <tbody>
                    {posTxs.map((t) => (
                      <tr key={t.id}>
                        <td><code>{t.transaction_id}</code></td>
                        <td>{new Date(t.timestamp).toLocaleString()}</td>
                        <td>{t.counter_name}</td>
                        <td>{t.amount != null ? `${t.currency} ${t.amount}` : '—'}</td>
                        <td>{t.payment_method}</td>
                        <td>{t.source}</td>
                        <td><span className={`badge ${t.match_status}`}>{t.match_status}</span></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          )}

          {/* MODELS & HEALTH */}
          {tab === 'models' && (
            <div className="grid-2">
              <div className="card">
                <h3>Model Registry &amp; Verification</h3>
                {(modelsData?.registry?.models || []).map((m: any) => (
                  <div key={m.id} style={{ padding: '10px 0', borderBottom: '1px solid var(--border)' }}>
                    <strong>{m.name}</strong> <span className={`badge ${m.downloaded ? 'online' : ''}`}>{m.downloaded ? `${m.size_mb} MB` : 'Not downloaded'}</span>
                    <div className="kpi-sub">License: {m.license} · Checksum: {m.checksum_verified === true ? 'Verified' : m.checksum_verified === false ? 'Mismatch!' : 'N/A'}</div>
                    <div className="kpi-sub">{m.notes}</div>
                  </div>
                ))}
                <div style={{ marginTop: 12 }}>
                  <strong>Custom Pharmacy Classes (require fine-tuning):</strong>
                  <div className="kpi-sub">{(modelsData?.registry?.custom_pharmacy_classes || []).map((c: any) => c.name).join(', ')}</div>
                </div>
                {(modelsData?.registry?.training_runs || []).length > 0 && (
                  <div style={{ marginTop: 14, borderTop: '1px solid var(--border)', paddingTop: 12 }}>
                    <h3 style={{ marginBottom: 6 }}>Actual Training Runs</h3>
                    {modelsData.registry.training_runs.map((tr: any) => (
                      <div key={tr.model_id} style={{ fontSize: 12 }}>
                        <strong>{tr.model_id}</strong> ({tr.epochs} epochs, {tr.duration_seconds}s, {tr.onnx_size_mb} MB ONNX)
                        <div className="kpi-sub">
                          Precision: <strong>{tr.precision}</strong> · Recall: <strong>{tr.recall}</strong> · mAP50: <strong>{tr.mAP50}</strong> · mAP50-95: <strong>{tr.mAP50_95}</strong>
                        </div>
                        <div className="kpi-sub">Dataset: {tr.dataset}</div>
                        <div className="kpi-sub">Classes: {(tr.classes || []).join(', ')}</div>
                        <div className="notice" style={{ marginTop: 8, marginBottom: 0 }}>{tr.honest_limitation}</div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
              <div className="card">
                <h3>Hardware &amp; Engine Health</h3>
                {hw ? (
                  <table>
                    <tbody>
                      <tr><td>OS</td><td>{hw.os}</td></tr>
                      <tr><td>CPU Usage</td><td>{hw.cpu_percent}% ({hw.cpu_count_logical} logical cores)</td></tr>
                      <tr><td>RAM Usage</td><td>{hw.ram_used_gb} / {hw.ram_total_gb} GB ({hw.ram_percent}%)</td></tr>
                      <tr><td>Process RAM</td><td>{hw.process_ram_mb} MB</td></tr>
                      <tr><td>Disk Free</td><td>{hw.disk_free_gb} / {hw.disk_total_gb} GB</td></tr>
                      <tr><td>Inference Engine</td><td>{inf?.engine || 'Not loaded'} (avg {inf?.avg_latency_ms ?? 0} ms)</td></tr>
                      <tr><td>Total Inferences</td><td>{inf?.total_inferences ?? 0}</td></tr>
                    </tbody>
                  </table>
                ) : <div className="empty">Waiting for live telemetry...</div>}
              </div>
            </div>
          )}

          {/* SETTINGS & REPORTS */}
          {tab === 'settings' && (
            <div className="grid-2">
              <div className="card">
                <h3>Hardware Profile &amp; Mode</h3>
                <div className="form-row">
                  <label>Active Profile
                    <select value={profilesData?.active || 'low_end'} onChange={async (e) => {
                      await apiFetch('/settings', { method: 'PUT', body: JSON.stringify({ active_profile_name: e.target.value }) });
                      loadTabExtras(); loadCore();
                    }}>
                      {(profilesData?.profiles || []).map((p: any) => <option key={p.name} value={p.name}>{p.name} — {p.description?.slice(0, 40)}</option>)}
                    </select>
                  </label>
                </div>
                <div className="form-row">
                  <button className="btn secondary" onClick={async () => { await apiFetch('/settings', { method: 'PUT', body: JSON.stringify({ pos_mode: 'cctv_only' }) }); loadCore(); }}>CCTV-Only Mode</button>
                  <button className="btn" onClick={async () => { await apiFetch('/settings', { method: 'PUT', body: JSON.stringify({ pos_mode: 'cctv_plus_pos' }) }); loadCore(); }}>CCTV + POS Mode</button>
                  <a className="btn secondary" href="/api/reports/events.csv"><Download size={14} style={{ verticalAlign: 'middle', marginRight: 4 }} />Export Events CSV</a>
                  <a className="btn secondary" href={`/api/reports/summary.html?days=${daysWindow}`} target="_blank" rel="noreferrer">Printable Report (PDF)</a>
                </div>
              </div>
              <div className="card">
                <h3><BarChart3 size={15} style={{ verticalAlign: 'middle', marginRight: 6 }} />Audit Log</h3>
                {auditLogs.length === 0 ? <div className="empty">No audit events yet.</div> : (
                  <table>
                    <thead><tr><th>Time</th><th>User</th><th>Action</th><th>Resource</th></tr></thead>
                    <tbody>{auditLogs.slice(0, 12).map((a) => <tr key={a.id}><td>{new Date(a.timestamp).toLocaleTimeString()}</td><td>{a.username}</td><td>{a.action}</td><td>{a.resource}</td></tr>)}</tbody>
                  </table>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

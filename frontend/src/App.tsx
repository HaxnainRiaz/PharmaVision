import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  BarChart3,
  Calendar,
  Camera,
  Check,
  Clock,
  Cpu,
  CreditCard,
  Download,
  Film,
  Home,
  Layers,
  Monitor,
  QrCode,
  Search,
  Settings,
  ShieldAlert,
  ShoppingCart,
  Store,
  Upload,
  Users,
  X,
} from 'lucide-react';
import { apiFetch, formatSeconds } from './api';
import { EChart } from './components/EChart';
import { VideoAnalyzerPlayer } from './components/VideoAnalyzerPlayer';

type TabKey =
  | 'overview'
  | 'live'
  | 'events'
  | 'videos'
  | 'analytics'
  | 'cameras'
  | 'settings';

const NAV_ITEMS: { key: TabKey; label: string; icon: any }[] = [
  { key: 'overview', label: 'Overview', icon: Home },
  { key: 'live', label: 'Live Monitoring', icon: Monitor },
  { key: 'events', label: 'Events & Evidence', icon: Layers },
  { key: 'videos', label: 'Video Analysis', icon: Film },
  { key: 'analytics', label: 'Analytics', icon: BarChart3 },
  { key: 'cameras', label: 'Cameras', icon: Camera },
  { key: 'settings', label: 'Settings', icon: Settings },
];

export default function App() {
  const [tab, setTab] = useState<TabKey>('overview');
  const [analyticsSub, setAnalyticsSub] = useState<'overview' | 'pos'>('overview');
  const [camerasSub, setCamerasSub] = useState<'cameras' | 'zones' | 'calibration'>('cameras');
  const [settingsSub, setSettingsSub] = useState<'general' | 'models' | 'audit'>('general');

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

  // Filters & Selection
  const [daysWindow, setDaysWindow] = useState(7);
  const [eventFilterCam, setEventFilterCam] = useState('');
  const [eventFilterType, setEventFilterType] = useState('');
  const [eventFilterStatus, setEventFilterStatus] = useState('');
  const [eventSearch, setEventSearch] = useState('');
  const [selectedEvent, setSelectedEvent] = useState<any>(null);

  // Live Monitoring controls
  const [liveGrid, setLiveGrid] = useState<'2' | '1'>('2');
  const [liveCamFilter, setLiveCamFilter] = useState('');
  const [activeCamId, setActiveCamId] = useState('');
  const [showZonesHint, setShowZonesHint] = useState(true);

  // Video Analysis
  const [activePlayerJob, setActivePlayerJob] = useState<any>(null);
  const [uploadCamId, setUploadCamId] = useState('');
  const fileUploadRef = useRef<HTMLInputElement | null>(null);

  // Camera & QR forms
  const [camForm, setCamForm] = useState({ name: 'Entrance Webcam', source_type: 'webcam', stream_url: '0', substream_url: '', location: 'Main Entrance', target_fps: 2 });
  const [pairName, setPairName] = useState('Mobile Camera 1');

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
      const qs = new URLSearchParams({ limit: '150' });
      if (eventFilterCam) qs.set('camera_id', eventFilterCam);
      if (eventFilterType) qs.set('event_type', eventFilterType);
      if (eventFilterStatus) qs.set('review_status', eventFilterStatus);

      const [cams, zns, evts, ana] = await Promise.all([
        apiFetch<any[]>('/cameras'),
        apiFetch<any[]>('/zones'),
        apiFetch<any[]>(`/events?${qs.toString()}`),
        apiFetch<any>(`/analytics/overview?days=${daysWindow}`),
      ]);
      setCameras(cams);
      setZones(zns);
      setEvents(evts);
      setAnalytics(ana);
      if (!zoneCamId && cams[0]) setZoneCamId(cams[0].id);
      if (!calCamId && cams[0]) setCalCamId(cams[0].id);
      if (!activeCamId && cams[0]) setActiveCamId(cams[0].id);
      if (!selectedEvent && evts[0]) setSelectedEvent(evts[0]);
      setError(null);
    } catch (err: any) {
      setError(err?.message || 'Backend API unreachable');
    }
  }, [daysWindow, eventFilterCam, eventFilterType, eventFilterStatus, zoneCamId, calCamId, activeCamId, selectedEvent]);

  const loadTabExtras = useCallback(async () => {
    try {
      if (tab === 'videos') setVideoJobs(await apiFetch('/videos/jobs'));
      if (tab === 'analytics' && analyticsSub === 'pos') setPosTxs(await apiFetch('/pos/transactions'));
      if (tab === 'settings' && settingsSub === 'models') setModelsData(await apiFetch('/models'));
      if (tab === 'cameras' && camerasSub === 'cameras') setPairingSessions(await apiFetch('/pairing/sessions'));
      if (tab === 'settings') {
        const [p, a, m] = await Promise.all([
          apiFetch('/profiles'),
          apiFetch('/audit-logs?limit=50'),
          apiFetch('/models'),
        ]);
        setProfilesData(p);
        setAuditLogs(a);
        setModelsData(m);
      }
      if (tab === 'cameras' && camerasSub === 'calibration' && calCamId) {
        setCalResult(await apiFetch(`/calibrations/${calCamId}`));
      }
    } catch (err: any) {
      setError(err?.message || 'Failed loading tab data');
    }
  }, [tab, analyticsSub, camerasSub, settingsSub, calCamId]);

  useEffect(() => {
    loadCore();
    const id = setInterval(loadCore, 5000);
    return () => clearInterval(id);
  }, [loadCore]);

  useEffect(() => {
    loadTabExtras();
    if (tab === 'videos') {
      const id = setInterval(loadTabExtras, 3000);
      return () => clearInterval(id);
    }
  }, [tab, loadTabExtras]);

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

  // Draw Zone Editor canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#071016';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    ctx.strokeStyle = 'rgba(46,229,176,0.08)';
    for (let x = 0; x < canvas.width; x += 40) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, canvas.height); ctx.stroke(); }
    for (let y = 0; y < canvas.height; y += 40) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(canvas.width, y); ctx.stroke(); }

    zones.filter((z) => z.camera_id === zoneCamId).forEach((z) => {
      const pts: number[][] = z.points || [];
      if (!pts.length) return;
      ctx.strokeStyle = z.zone_type === 'restricted_area' ? '#f4b740' : '#2ee5b0';
      ctx.fillStyle = z.zone_type === 'restricted_area' ? 'rgba(244,183,64,0.12)' : 'rgba(46,229,176,0.12)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      pts.forEach((p, i) => {
        const px = p[0] * canvas.width;
        const py = p[1] * canvas.height;
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      if (z.geometry_type === 'polygon') { ctx.closePath(); ctx.fill(); }
      ctx.stroke();
      ctx.fillStyle = '#fff';
      ctx.font = 'bold 12px system-ui';
      ctx.fillText(z.name, pts[0][0] * canvas.width + 6, pts[0][1] * canvas.height - 6);
    });

    if (draftPoints.length) {
      ctx.strokeStyle = '#2ee5b0';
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
        ctx.fillStyle = '#2ee5b0';
        ctx.beginPath();
        ctx.arc(p[0] * canvas.width, p[1] * canvas.height, 4.5, 0, Math.PI * 2);
        ctx.fill();
      });
    }
  }, [zones, zoneCamId, draftPoints, zoneGeom, tab, camerasSub]);

  const hw = telemetry?.hardware;
  const inf = telemetry?.inference;
  const k = analytics?.kpis;

  const filteredEvents = useMemo(() => {
    const q = eventSearch.trim().toLowerCase();
    return events.filter((e) => {
      if (!q) return true;
      return (
        (e.summary || '').toLowerCase().includes(q) ||
        (e.event_type || '').toLowerCase().includes(q) ||
        (e.zone_name || '').toLowerCase().includes(q)
      );
    });
  }, [events, eventSearch]);

  const eventTypesList = useMemo(() => {
    return Array.from(new Set(events.map((e) => e.event_type))).sort();
  }, [events]);

  const relatedEvents = useMemo(() => {
    if (!selectedEvent) return [];
    const targetMs = new Date(selectedEvent.timestamp).getTime();
    return events
      .filter((e) => Math.abs(new Date(e.timestamp).getTime() - targetMs) <= 5 * 60 * 1000)
      .slice(0, 5)
      .reverse();
  }, [events, selectedEvent]);

  const camNameById = (cid: string | null | undefined) => {
    if (!cid) return 'Video / Unassigned';
    return cameras.find((c) => c.id === cid)?.name || cid.slice(0, 8);
  };

  const reviewLabel = (st: string) => {
    if (st === 'verified') return 'Reviewed';
    if (st === 'dismissed') return 'Dismissed';
    if (st === 'escalated') return 'Escalated';
    return 'Under review';
  };

  const visibleLiveCams = cameras.filter((c) => !liveCamFilter || c.id === liveCamFilter);
  const camOnlinePct = k?.cameras_total ? Math.round((k.cameras_online / k.cameras_total) * 100) : 0;

  return (
    <div className="layout">
      {/* Sidebar matching reference screenshots */}
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">EV</div>
          <div>
            <h1>EDGE VISION</h1>
            <span>Retail Intelligence</span>
          </div>
        </div>
        {NAV_ITEMS.map(({ key, label, icon: Icon }) => (
          <button key={key} className={`nav-btn ${tab === key ? 'active' : ''}`} onClick={() => setTab(key)}>
            <Icon size={17} />
            {label}
          </button>
        ))}
      </aside>

      <div className="main">
        {/* Topbar matching reference screenshots */}
        <header className="topbar">
          <div className="topbar-left">
            <div className="store-chip">
              <Store size={15} color="#2ee5b0" />
              <span>Main Pharmacy</span>
            </div>
            <div className={`engine-pill ${wsConnected ? '' : 'warn'}`}>
              <span className={`live-dot ${wsConnected ? '' : 'amber'}`} />
              <span>
                {wsConnected
                  ? (inf?.loaded ? `Local engine online · ${inf.model_name || inf.engine}` : 'Local engine online (offline)')
                  : 'Reconnecting local engine...'}
              </span>
            </div>
          </div>

          <div className="topbar-right">
            <div className="store-chip" style={{ padding: '4px 10px' }}>
              <Calendar size={14} color="#a6b9c6" />
              <select
                value={daysWindow}
                onChange={(e) => setDaysWindow(Number(e.target.value))}
                style={{ border: 0, background: 'transparent', padding: '4px 2px', color: '#f1f5f9' }}
              >
                <option value={1} style={{ background: '#101e27' }}>Last 24 hours</option>
                <option value={7} style={{ background: '#101e27' }}>Last 7 days</option>
                <option value={30} style={{ background: '#101e27' }}>Last 30 days</option>
              </select>
            </div>
          </div>
        </header>

        <div className="content">
          {error && <div className="error-box">{error}</div>}

          {/* ================= 1. OVERVIEW (Matches Screenshots 2 & 4) ================= */}
          {tab === 'overview' && (
            <>
              <div className="page-head">
                <div>
                  <h2>Store overview</h2>
                  <div className="page-sub">
                    Owner command center · Main Pharmacy · Counts are per anonymous visit, not unique people
                  </div>
                </div>
                <div style={{ display: 'flex', gap: 8 }}>
                  <a className="btn secondary" href={`/api/reports/summary.html?days=${daysWindow}`} target="_blank" rel="noreferrer">
                    <Download size={15} /> Export
                  </a>
                </div>
              </div>

              <div className="grid-4">
                <div className="kpi-card">
                  <div className="kpi-icon"><Users size={20} /></div>
                  <div>
                    <div className="kpi-label">Visits</div>
                    <div className="kpi-val">{k?.total_visits ?? 0}</div>
                    <div className="kpi-sub pos">Entries: {k?.entries ?? 0} · Exits: {k?.exits ?? 0}</div>
                  </div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-icon"><ShoppingCart size={20} /></div>
                  <div>
                    <div className="kpi-label">Verified purchases</div>
                    <div className="kpi-val">{k?.verified_purchasing_visits ?? 0}</div>
                    <div className="kpi-sub">Unknown: {k?.unknown_purchase_visits ?? 0} · POS TX: {k?.pos_transactions_total ?? 0}</div>
                  </div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-icon blue"><Clock size={20} /></div>
                  <div>
                    <div className="kpi-label">Avg. wait</div>
                    <div className="kpi-val">{formatSeconds(k?.avg_queue_wait_seconds)}</div>
                    <div className="kpi-sub">Avg dwell: {formatSeconds(k?.avg_dwell_seconds)}</div>
                  </div>
                </div>
                <div className="kpi-card amber">
                  <div className="kpi-icon amber"><ShieldAlert size={20} /></div>
                  <div>
                    <div className="kpi-label">Events to review</div>
                    <div className="kpi-val">{k?.unreviewed_alerts ?? 0}</div>
                    <div className="kpi-sub warn">{(k?.unreviewed_alerts ?? 0) > 0 ? 'Requires attention' : 'All clear'}</div>
                  </div>
                </div>
              </div>

              <div className="overview-mid">
                <div className="card">
                  <h3><Activity size={16} color="#2ee5b0" /> Customer traffic (hourly)</h3>
                  <div className="page-sub" style={{ marginBottom: 8 }}>Observed activity events detected locally by AI</div>
                  <EChart
                    height={225}
                    option={{
                      backgroundColor: 'transparent',
                      tooltip: { trigger: 'axis', backgroundColor: '#101e27', borderColor: '#274556', textStyle: { color: '#f1f5f9' } },
                      xAxis: {
                        type: 'category',
                        boundaryGap: false,
                        data: (analytics?.hourly_distribution || []).map((d: any) => `${d.hour}:00`),
                        axisLabel: { color: '#6f8796', fontSize: 11 },
                        axisLine: { lineStyle: { color: '#1e3542' } },
                      },
                      yAxis: {
                        type: 'value',
                        axisLabel: { color: '#6f8796', fontSize: 11 },
                        splitLine: { lineStyle: { color: '#162834' } },
                      },
                      series: [{
                        type: 'line',
                        smooth: true,
                        symbol: 'circle',
                        symbolSize: 6,
                        lineStyle: { color: '#2ee5b0', width: 2.5 },
                        itemStyle: { color: '#2ee5b0' },
                        areaStyle: {
                          color: {
                            type: 'linear', x: 0, y: 0, x2: 0, y2: 1,
                            colorStops: [
                              { offset: 0, color: 'rgba(46,229,176,0.34)' },
                              { offset: 1, color: 'rgba(46,229,176,0.01)' },
                            ],
                          },
                        },
                        data: (analytics?.hourly_distribution || []).map((d: any) => d.events),
                      }],
                      grid: { left: 38, right: 16, top: 18, bottom: 26 },
                    }}
                  />
                </div>

                <div className="card">
                  <h3><Layers size={16} color="#2ee5b0" /> Zone activity</h3>
                  <div className="page-sub" style={{ marginBottom: 14 }}>Recorded events across configured zones</div>
                  {(analytics?.zone_activity || []).length === 0 ? (
                    <div className="empty" style={{ padding: 20 }}>No zone events yet. Draw zones in Cameras → Zones.</div>
                  ) : (
                    (() => {
                      const maxVal = Math.max(1, ...analytics.zone_activity.map((z: any) => z.count));
                      return analytics.zone_activity.slice(0, 5).map((z: any) => {
                        const pct = Math.round((z.count / maxVal) * 100);
                        return (
                          <div className="bar-row" key={z.zone}>
                            <div className="bar-head"><span>{z.zone}</span><strong>{z.count}</strong></div>
                            <div className="bar-track"><div className="bar-fill" style={{ width: `${pct}%` }} /></div>
                          </div>
                        );
                      });
                    })()
                  )}
                </div>
              </div>

              <div className="overview-bot">
                <div className="card">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
                    <h3 style={{ margin: 0 }}>Live cameras</h3>
                    <button className="btn small secondary" onClick={() => setTab('live')}>Open monitoring</button>
                  </div>
                  {cameras.length === 0 ? (
                    <div className="empty">No cameras added yet. Go to <strong>Cameras</strong> to add a webcam or RTSP stream.</div>
                  ) : (
                    <div className="cam-grid-2">
                      {cameras.slice(0, 2).map((cam) => (
                        <div className="cam-tile" key={cam.id}>
                          <div className="cam-tile-head">
                            <span className="live-badge"><span className={`live-dot ${cam.status === 'online' ? '' : 'amber'}`} />{cam.status === 'online' ? 'LIVE' : cam.status.toUpperCase()}</span>
                            <span>{cam.name}</span>
                          </div>
                          <div className="stream-box">
                            {cam.status === 'online'
                              ? <img src={`/api/cameras/${cam.id}/stream`} alt={cam.name} />
                              : <span>{cam.last_error || 'Camera offline'}</span>}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                <div className="card">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
                    <h3 style={{ margin: 0 }}>Recent events</h3>
                    <button className="btn small secondary" onClick={() => setTab('events')}>View all →</button>
                  </div>
                  <div className="feed-list" style={{ maxHeight: 270 }}>
                    {events.slice(0, 6).map((e) => (
                      <div key={e.id} className="feed-item" onClick={() => { setSelectedEvent(e); setTab('events'); }}>
                        <div>
                          <div style={{ fontWeight: 600, color: '#fff' }}>{e.event_type}</div>
                          <div className="ev-sub">{new Date(e.timestamp).toLocaleTimeString()} · {e.zone_name || camNameById(e.camera_id)}</div>
                        </div>
                        <span className={`badge ${e.review_status}`}>{reviewLabel(e.review_status)}</span>
                      </div>
                    ))}
                    {events.length === 0 && <div className="empty">No events recorded yet.</div>}
                  </div>
                </div>
              </div>

              <div className="telemetry-strip">
                <div className="tel-item" style={{ flex: 1 }}>
                  <Camera size={18} color="#2ee5b0" />
                  <div style={{ flex: 1 }}>
                    <div className="bar-head"><span>Operating coverage</span><strong>{k?.cameras_online ?? 0} / {k?.cameras_total ?? 0} ({camOnlinePct}%)</strong></div>
                    <div className="bar-track"><div className="bar-fill" style={{ width: `${camOnlinePct}%` }} /></div>
                  </div>
                </div>
                <div className="tel-item" style={{ flex: 1 }}>
                  <Cpu size={18} color="#2ee5b0" />
                  <div style={{ flex: 1 }}>
                    <div className="bar-head"><span>Local engine (CPU)</span><strong>{hw ? `${hw.cpu_percent}%` : '—'}</strong></div>
                    <div className="bar-track"><div className="bar-fill" style={{ width: `${Math.min(100, hw?.cpu_percent || 0)}%` }} /></div>
                  </div>
                </div>
                <div className="tel-item">
                  <span className={`badge ${hw?.throttled ? 'warning' : 'verified'}`}>{hw?.throttled ? 'Throttled' : 'Normal'}</span>
                  <div className="kpi-sub">RAM {hw ? `${hw.ram_percent}%` : '—'} · {analytics?.pos_mode || 'cctv_only'}</div>
                </div>
              </div>
            </>
          )}

          {/* ================= 2. LIVE MONITORING (Matches Screenshot 5) ================= */}
          {tab === 'live' && (
            <>
              <div className="page-head">
                <div>
                  <h2>Live monitoring</h2>
                  <div className="page-sub">AI analysis running locally (offline) · Decoupled preview &amp; inference pipelines</div>
                </div>
              </div>

              <div className="toolbar" style={{ justifyContent: 'space-between' }}>
                <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
                  <select value={liveGrid} onChange={(e) => setLiveGrid(e.target.value as any)}>
                    <option value="2">Grid (2 × 2)</option>
                    <option value="1">Single focus</option>
                  </select>
                  <select value={liveCamFilter} onChange={(e) => setLiveCamFilter(e.target.value)}>
                    <option value="">All cameras ({cameras.length})</option>
                    {cameras.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
                  </select>
                  <label style={{ flexDirection: 'row', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
                    <input type="checkbox" checked={showZonesHint} onChange={(e) => setShowZonesHint(e.target.checked)} /> Color legend
                  </label>
                </div>
                <div style={{ display: 'flex', gap: 8 }}>
                  <button className="btn secondary" onClick={() => setTab('cameras')}>Manage cameras</button>
                </div>
              </div>

              {showZonesHint && (
                <div className="color-legend">
                  <span><i className="swatch" style={{ background: '#3b82f6' }} />Person</span>
                  <span><i className="swatch" style={{ background: '#facc15' }} />Phone</span>
                  <span><i className="swatch" style={{ background: '#ef4444' }} />Medicine / Bottle / Product</span>
                  <span><i className="swatch" style={{ background: '#a855f7' }} />Bag / Backpack</span>
                  <span><i className="swatch" style={{ background: '#22c55e' }} />Cash / Drawer</span>
                  <span><i className="swatch" style={{ background: '#22d3ee' }} />Other</span>
                </div>
              )}

              <div className="live-layout">
                <div>
                  {visibleLiveCams.length === 0 ? (
                    <div className="card empty">No cameras configured yet. Add a webcam or RTSP stream in <strong>Cameras</strong>.</div>
                  ) : (
                    <div className={liveGrid === '2' ? 'cam-grid-2' : 'cam-grid-1'}>
                      {visibleLiveCams.map((cam) => (
                        <div
                          key={cam.id}
                          className={`cam-tile ${activeCamId === cam.id ? 'active' : ''}`}
                          onClick={() => setActiveCamId(cam.id)}
                        >
                          <div className="cam-tile-head">
                            <span>{cam.name}</span>
                            <span className="live-badge">
                              <span className={`live-dot ${cam.status === 'online' ? '' : 'amber'}`} />
                              {cam.status === 'online' ? 'LIVE' : cam.status.toUpperCase()}
                            </span>
                          </div>
                          <div className="stream-box">
                            {cam.status === 'online'
                              ? <img src={`/api/cameras/${cam.id}/stream`} alt={cam.name} />
                              : <span>{cam.last_error || 'Camera offline or connecting...'}</span>}
                          </div>
                          <div style={{ padding: '7px 12px', fontSize: 11.5, color: 'var(--muted)', display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 6 }}>
                            <span>Preview {cam.preview_fps ?? 0} fps · AI {cam.effective_fps} fps</span>
                            <span>Latency {cam.last_latency_ms} ms · Tracks {cam.active_tracks}</span>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                <div className="card" style={{ display: 'flex', flexDirection: 'column' }}>
                  <h3 style={{ marginBottom: 10 }}>
                    <Activity size={16} color="#2ee5b0" /> Live activity
                  </h3>
                  <div className="feed-list" style={{ flex: 1 }}>
                    {events
                      .filter((e) => !activeCamId || e.camera_id === activeCamId || !e.camera_id)
                      .slice(0, 30)
                      .map((e) => (
                        <div key={e.id} className="feed-item" onClick={() => { setSelectedEvent(e); setTab('events'); }}>
                          <div>
                            <div className="ev-sub" style={{ marginTop: 0 }}>{new Date(e.timestamp).toLocaleTimeString()}</div>
                            <div style={{ fontWeight: 600, color: '#fff', marginTop: 2 }}>{e.summary}</div>
                            <div className="ev-sub">{e.zone_name || camNameById(e.camera_id)}</div>
                          </div>
                          <span className={`badge ${e.severity === 'alert' ? 'alert' : (e.severity === 'warning' ? 'warning' : 'verified')}`}>
                            {e.event_type}
                          </span>
                        </div>
                      ))}
                    {events.length === 0 && <div className="empty">No live events recorded yet.</div>}
                  </div>
                  <button className="btn secondary" style={{ width: '100%', justifyContent: 'center', marginTop: 10 }} onClick={() => setTab('events')}>
                    View all live events →
                  </button>
                </div>
              </div>

              <div className="telemetry-strip">
                <div className="tel-item"><Monitor size={18} color="#2ee5b0" /><div><div className="kpi-label">Preview FPS</div><div className="tel-val">{cameras.find((c) => c.id === activeCamId)?.preview_fps ?? 0} fps</div></div></div>
                <div className="tel-item"><Activity size={18} color="#2ee5b0" /><div><div className="kpi-label">Analysis FPS</div><div className="tel-val">{cameras.find((c) => c.id === activeCamId)?.effective_fps ?? 0} fps</div></div></div>
                <div className="tel-item" style={{ flex: 1 }}><Cpu size={18} color="#2ee5b0" /><div style={{ flex: 1 }}><div className="bar-head"><span>CPU (Local Engine)</span><strong>{hw?.cpu_percent ?? 0}%</strong></div><div className="bar-track"><div className="bar-fill" style={{ width: `${Math.min(100, hw?.cpu_percent || 0)}%` }} /></div></div></div>
                <div className="tel-item"><Camera size={18} color="#2ee5b0" /><div><div className="kpi-label">Camera Health</div><div className="tel-val">{k?.cameras_online ?? 0} / {k?.cameras_total ?? 0} Online</div></div></div>
              </div>
            </>
          )}

          {/* ================= 3. EVENTS & EVIDENCE (Matches Screenshot 1) ================= */}
          {tab === 'events' && (
            <>
              <div className="page-head">
                <div>
                  <h2>Events &amp; evidence</h2>
                  <div className="page-sub">Reviewable observations with snapshots, 5s pre/post MP4 clips &amp; related timeline</div>
                </div>
              </div>

              <div className="toolbar">
                <select value={eventFilterCam} onChange={(e) => setEventFilterCam(e.target.value)}>
                  <option value="">All cameras</option>
                  {cameras.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
                </select>
                <select value={eventFilterType} onChange={(e) => setEventFilterType(e.target.value)}>
                  <option value="">All event types</option>
                  {eventTypesList.map((t) => <option key={t} value={t}>{t}</option>)}
                </select>
                <select value={eventFilterStatus} onChange={(e) => setEventFilterStatus(e.target.value)}>
                  <option value="">All review statuses</option>
                  <option value="unreviewed">Under review</option>
                  <option value="verified">Reviewed / Confirmed</option>
                  <option value="dismissed">Dismissed</option>
                  <option value="escalated">Escalated</option>
                </select>
                <div style={{ position: 'relative', flex: 1, minWidth: 200 }}>
                  <Search size={14} style={{ position: 'absolute', left: 10, top: 10, color: '#6f8796' }} />
                  <input
                    placeholder="Search events, tracks, zones..."
                    value={eventSearch}
                    onChange={(e) => setEventSearch(e.target.value)}
                    style={{ width: '100%', paddingLeft: 32 }}
                  />
                </div>
              </div>

              <div className="events-layout">
                <div className="card">
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 10 }}>
                    <h3 style={{ margin: 0 }}>Events ({filteredEvents.length})</h3>
                    <span className="kpi-sub">Newest first</span>
                  </div>
                  <div className="ev-list">
                    {filteredEvents.length === 0 ? <div className="empty">No matching events found.</div> : filteredEvents.map((e) => (
                      <div
                        key={e.id}
                        className={`ev-row ${selectedEvent?.id === e.id ? 'selected' : ''}`}
                        onClick={() => setSelectedEvent(e)}
                      >
                        {e.evidence_image_url
                          ? <img src={e.evidence_image_url} alt="" className="ev-thumb" />
                          : <div className="ev-thumb">No img</div>}
                        <div>
                          <div className="ev-title">{e.event_type}</div>
                          <div className="ev-sub">{e.zone_name || camNameById(e.camera_id)}</div>
                        </div>
                        <div className="ev-time">
                          <div>{new Date(e.timestamp).toLocaleTimeString()}</div>
                          <div className="ev-sub">{new Date(e.timestamp).toLocaleDateString()}</div>
                        </div>
                        <div style={{ textAlign: 'right' }}>
                          <span className={`badge ${e.review_status}`}>{reviewLabel(e.review_status)}</span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="card">
                  {!selectedEvent ? (
                    <div className="empty">Select an event on the left to inspect its full evidence image, video clip, and review actions.</div>
                  ) : (
                    <>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 12, marginBottom: 10 }}>
                        <div>
                          <h3 style={{ margin: 0, fontSize: 18 }}>{selectedEvent.event_type}</h3>
                          <div className="page-sub">
                            {camNameById(selectedEvent.camera_id)} · {new Date(selectedEvent.timestamp).toLocaleString()}
                          </div>
                        </div>
                        <span className={`badge ${selectedEvent.review_status}`}>{reviewLabel(selectedEvent.review_status)}</span>
                      </div>

                      {selectedEvent.evidence_clip_url ? (
                        <video
                          src={selectedEvent.evidence_clip_url}
                          controls
                          poster={selectedEvent.evidence_image_url || undefined}
                          style={{ width: '100%', maxHeight: 330, borderRadius: 10, background: '#000', border: '1px solid var(--border)' }}
                        />
                      ) : selectedEvent.evidence_image_url ? (
                        <img
                          src={selectedEvent.evidence_image_url}
                          alt="Evidence"
                          style={{ width: '100%', maxHeight: 330, objectFit: 'contain', borderRadius: 10, background: '#000', border: '1px solid var(--border)' }}
                        />
                      ) : (
                        <div className="notice">No snapshot or clip was captured for this event.</div>
                      )}

                      <div className="detail-kv">
                        <span>Observation</span><strong>{selectedEvent.summary}</strong>
                        <span>Fact level</span><span>{selectedEvent.fact_level} · Confidence {Math.round((selectedEvent.confidence || 0) * 100)}%</span>
                        <span>Track / Zone</span><span>Track #{selectedEvent.track_id ?? '—'} · {selectedEvent.zone_name || 'Unassigned'}</span>
                        <span>POS Record</span><span>{selectedEvent.transaction_id || 'No matching POS record in review window.'}</span>
                        <span>Evidence status</span><span className={`badge ${selectedEvent.review_status}`} style={{ width: 'fit-content' }}>{reviewLabel(selectedEvent.review_status)}</span>
                      </div>

                      <div style={{ display: 'flex', gap: 10, marginTop: 10, flexWrap: 'wrap', alignItems: 'center' }}>
                        <span className="kpi-sub" style={{ marginRight: 6 }}>Human review</span>
                        <button className="btn" onClick={async () => {
                          const updated = await apiFetch(`/events/${selectedEvent.id}/review`, { method: 'PATCH', body: JSON.stringify({ review_status: 'verified' }) });
                          setSelectedEvent(updated);
                          loadCore();
                        }}><Check size={15} /> Confirm observation</button>
                        <button className="btn secondary" onClick={async () => {
                          const updated = await apiFetch(`/events/${selectedEvent.id}/review`, { method: 'PATCH', body: JSON.stringify({ review_status: 'dismissed' }) });
                          setSelectedEvent(updated);
                          loadCore();
                        }}><X size={15} /> Dismiss</button>
                      </div>

                      {relatedEvents.length > 0 && (
                        <div style={{ marginTop: 18, borderTop: '1px solid var(--border)', paddingTop: 12 }}>
                          <strong style={{ fontSize: 13 }}>Related events (± 5 minutes)</strong>
                          <div className="rel-timeline">
                            {relatedEvents.map((re) => (
                              <div
                                key={re.id}
                                className={`rel-node ${re.id === selectedEvent.id ? 'active' : ''}`}
                                onClick={() => setSelectedEvent(re)}
                              >
                                <div className="rel-dot" />
                                <div style={{ fontWeight: 600, color: re.id === selectedEvent.id ? '#fff' : '#a6b9c6' }}>
                                  {new Date(re.timestamp).toLocaleTimeString()}
                                </div>
                                <div className="ev-sub">{re.event_type}</div>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </>
                  )}
                </div>
              </div>
            </>
          )}

          {/* ================= 4. VIDEO ANALYSIS (Matches Screenshot 3) ================= */}
          {tab === 'videos' && (
            <>
              <div className="page-head">
                <div>
                  <h2>Video analysis</h2>
                  <div className="page-sub">Uploaded footage analyzed through the exact same detection, pose &amp; event pipeline</div>
                </div>
                <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                  <select value={uploadCamId} onChange={(e) => setUploadCamId(e.target.value)}>
                    <option value="">Zone template (none)</option>
                    {cameras.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
                  </select>
                  <input
                    ref={fileUploadRef}
                    type="file"
                    accept="video/*"
                    style={{ display: 'none' }}
                    onChange={async (e) => {
                      const file = e.target.files?.[0];
                      if (!file) return;
                      const fd = new FormData();
                      fd.append('file', file);
                      if (uploadCamId) fd.append('camera_id', uploadCamId);
                      await apiFetch('/videos/upload', { method: 'POST', body: fd });
                      e.target.value = '';
                      loadTabExtras();
                    }}
                  />
                  <button className="btn secondary" onClick={() => fileUploadRef.current?.click()}><Upload size={15} /> Upload video</button>
                  {activePlayerJob?.report_url && (
                    <a className="btn" href={activePlayerJob.report_url} target="_blank" rel="noreferrer"><Download size={15} /> Export report</a>
                  )}
                </div>
              </div>

              <div className="card">
                {videoJobs.length === 0 ? <div className="empty">No uploaded videos yet. Click <strong>Upload video</strong> above.</div> : (
                  <table>
                    <thead><tr><th>File</th><th>Status</th><th>Progress</th><th>Detections</th><th>Events</th><th>Avg Latency</th><th>Actions</th></tr></thead>
                    <tbody>
                      {videoJobs.map((j) => (
                        <tr key={j.id}>
                          <td style={{ fontWeight: 600 }}>{j.filename}</td>
                          <td><span className={`badge ${j.status}`}>{j.status}</span></td>
                          <td>{j.progress_percent}%</td>
                          <td>{j.detections_count}</td>
                          <td>{j.events_count}</td>
                          <td>{j.avg_latency_ms ? `${j.avg_latency_ms} ms` : '—'}</td>
                          <td style={{ display: 'flex', gap: 6 }}>
                            {j.status === 'running' && <button className="btn small danger" onClick={() => apiFetch(`/videos/jobs/${j.id}/cancel`, { method: 'POST' })}>Cancel</button>}
                            {j.status === 'completed' && <button className="btn small" onClick={() => setActivePlayerJob(j)}>Play + Overlays</button>}
                            {j.report_url && <a className="btn small secondary" href={j.report_url} target="_blank" rel="noreferrer">JSON</a>}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>

              {activePlayerJob && (
                <VideoAnalyzerPlayer
                  jobId={activePlayerJob.id}
                  filename={activePlayerJob.filename}
                  onClose={() => setActivePlayerJob(null)}
                />
              )}
            </>
          )}

          {/* ================= 5. ANALYTICS (POS & Cash sub-tab) ================= */}
          {tab === 'analytics' && (
            <>
              <div className="page-head">
                <div>
                  <h2>Analytics &amp; POS reconciliation</h2>
                  <div className="page-sub">{analytics?.data_quality_note}</div>
                </div>
                <a className="btn secondary" href={`/api/reports/summary.html?days=${daysWindow}`} target="_blank" rel="noreferrer">
                  <Download size={15} /> Printable PDF Report
                </a>
              </div>

              <div className="filter-tabs">
                <button className={`filter-tab ${analyticsSub === 'overview' ? 'active' : ''}`} onClick={() => setAnalyticsSub('overview')}>Traffic &amp; Events</button>
                <button className={`filter-tab ${analyticsSub === 'pos' ? 'active' : ''}`} onClick={() => setAnalyticsSub('pos')}>POS &amp; Cash Reconciliation</button>
              </div>

              {analyticsSub === 'overview' && (
                <div className="grid-2">
                  <div className="card">
                    <h3>Event breakdown</h3>
                    <EChart
                      height={260}
                      option={{
                        backgroundColor: 'transparent',
                        tooltip: { trigger: 'item', backgroundColor: '#101e27', borderColor: '#274556', textStyle: { color: '#f1f5f9' } },
                        series: [{
                          type: 'pie',
                          radius: ['46%', '74%'],
                          label: { color: '#a6b9c6', fontSize: 11 },
                          data: (analytics?.event_types || []).length
                            ? analytics.event_types.map((e: any) => ({ name: e.event_type, value: e.count }))
                            : [{ name: 'No events yet', value: 1, itemStyle: { color: '#1e3542' } }],
                        }],
                      }}
                    />
                  </div>
                  <div className="card">
                    <h3>Store purchase outcomes</h3>
                    <div className="detail-kv" style={{ marginTop: 18 }}>
                      <span>Verified purchases</span><strong>{k?.verified_purchasing_visits ?? 0}</strong>
                      <span>Non-purchasing visits</span><strong>{k?.non_purchasing_visits ?? 0}</strong>
                      <span>Unknown outcomes</span><strong>{k?.unknown_purchase_visits ?? 0}</strong>
                      <span>Conversion rate</span><strong>{k?.conversion_rate_percent != null ? `${k.conversion_rate_percent}%` : 'Unavailable (no POS)'}</strong>
                      <span>Verified revenue</span><strong>{k?.pos_revenue_verified != null ? `PKR ${k.pos_revenue_verified.toLocaleString()}` : 'No POS records'}</strong>
                      <span>Peak hour</span><strong>{k?.peak_hour != null ? `${k.peak_hour}:00` : '—'}</strong>
                    </div>
                  </div>
                </div>
              )}

              {analyticsSub === 'pos' && (
                <div className="card">
                  <h3><CreditCard size={16} color="#2ee5b0" /> POS transactions &amp; matching</h3>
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
                    <button className="btn secondary" onClick={async () => { await apiFetch('/pos/simulate?count=10', { method: 'POST' }); loadTabExtras(); loadCore(); }}>Simulate 10 mock TX</button>
                    <button className="btn" onClick={async () => { await apiFetch('/pos/correlate', { method: 'POST' }); loadTabExtras(); loadCore(); }}>Correlate with events</button>
                  </div>
                  {posTxs.length === 0 ? <div className="empty">No POS records yet.</div> : (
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
            </>
          )}

          {/* ================= 6. CAMERAS (Sub-tabs: Cameras & QR / Zones / Calibration) ================= */}
          {tab === 'cameras' && (
            <>
              <div className="page-head">
                <div>
                  <h2>Cameras, zones &amp; calibration</h2>
                  <div className="page-sub">Manage webcams, RTSP/ONVIF streams, HTTPS mobile QR pairing &amp; store zones</div>
                </div>
              </div>

              <div className="filter-tabs">
                <button className={`filter-tab ${camerasSub === 'cameras' ? 'active' : ''}`} onClick={() => setCamerasSub('cameras')}>Cameras &amp; QR Pairing</button>
                <button className={`filter-tab ${camerasSub === 'zones' ? 'active' : ''}`} onClick={() => setCamerasSub('zones')}>Zone &amp; Boundary Editor</button>
                <button className={`filter-tab ${camerasSub === 'calibration' ? 'active' : ''}`} onClick={() => setCamerasSub('calibration')}>Ground Calibration</button>
              </div>

              {camerasSub === 'cameras' && (
                <div className="grid-2">
                  <div className="card">
                    <h3>Add camera (Webcam / RTSP / ONVIF)</h3>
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
                      <label style={{ flex: 1 }}>Main stream / device index<input value={camForm.stream_url} onChange={(e) => setCamForm({ ...camForm, stream_url: e.target.value })} /></label>
                      <label style={{ flex: 1 }}>Substream (AI, optional)<input value={camForm.substream_url} onChange={(e) => setCamForm({ ...camForm, substream_url: e.target.value })} /></label>
                    </div>
                    <div className="form-row">
                      <label>Location<input value={camForm.location} onChange={(e) => setCamForm({ ...camForm, location: e.target.value })} /></label>
                      <label>Target FPS<input type="number" step="0.5" min="0.5" max="15" value={camForm.target_fps} onChange={(e) => setCamForm({ ...camForm, target_fps: Number(e.target.value) })} /></label>
                      <button className="btn" onClick={async () => { await apiFetch('/cameras', { method: 'POST', body: JSON.stringify(camForm) }); loadCore(); }}>Add &amp; start</button>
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
                    <h3><QrCode size={16} color="#2ee5b0" /> Connect mobile camera (HTTPS QR)</h3>
                    <div className="form-row">
                      <label style={{ flex: 1 }}>Camera name<input value={pairName} onChange={(e) => setPairName(e.target.value)} /></label>
                      <button className="btn" onClick={async () => {
                        const res = await apiFetch('/pairing/create', { method: 'POST', body: JSON.stringify({ camera_name: pairName }) });
                        setQrResult(res);
                        loadTabExtras();
                      }}>Generate QR</button>
                    </div>
                    {qrResult && (
                      <div style={{ textAlign: 'center', margin: '12px 0' }}>
                        <img src={qrResult.qr_data_url} alt="Pairing QR" style={{ width: 176, height: 176, background: '#fff', padding: 8, borderRadius: 10 }} />
                        <div className="kpi-sub" style={{ marginTop: 8 }}>HTTPS URL: <code>{qrResult.pairing_url}</code></div>
                        <div style={{ marginTop: 8 }}><a className="btn small secondary" href="/api/pairing/cert.crt">Download Local TLS Cert</a></div>
                        <ul style={{ textAlign: 'left', fontSize: 12, color: 'var(--text-sec)' }}>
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

              {camerasSub === 'zones' && (
                <div className="grid-2">
                  <div className="card">
                    <h3>Draw zone or boundary line</h3>
                    <div className="form-row">
                      <label>Camera
                        <select value={zoneCamId} onChange={(e) => setZoneCamId(e.target.value)}>
                          {cameras.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
                        </select>
                      </label>
                      <label>Name<input value={zoneName} onChange={(e) => setZoneName(e.target.value)} /></label>
                      <label>Type
                        <select value={zoneType} onChange={(e) => setZoneType(e.target.value)}>
                          <option value="entrance_exit_line">Entrance / Exit Line</option>
                          <option value="cash_counter">Cash Counter</option>
                          <option value="checkout">Checkout</option>
                          <option value="product_shelf">Product Shelf</option>
                          <option value="queue">Queue Zone</option>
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
                      <button className="btn secondary" onClick={() => setDraftPoints([])}>Clear points</button>
                      <button className="btn" disabled={!zoneCamId || draftPoints.length < (zoneGeom === 'line' ? 2 : 3)} onClick={async () => {
                        await apiFetch('/zones', { method: 'POST', body: JSON.stringify({ camera_id: zoneCamId, name: zoneName, zone_type: zoneType, geometry_type: zoneGeom, points: draftPoints }) });
                        setDraftPoints([]);
                        loadCore();
                      }}>Save zone</button>
                    </div>
                  </div>

                  <div className="card">
                    <h3>Configured zones ({zones.length})</h3>
                    {zones.length === 0 ? <div className="empty">No zones defined yet.</div> : (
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

              {camerasSub === 'calibration' && (
                <div className="card">
                  <h3>Camera homography calibration (meters / cm)</h3>
                  <div className="notice">Uncalibrated pixel distances are never reported as physical distances. Provide at least 4 ground-plane point pairs.</div>
                  <div className="form-row">
                    <label>Camera
                      <select value={calCamId} onChange={(e) => setCalCamId(e.target.value)}>
                        {cameras.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
                      </select>
                    </label>
                  </div>
                  <div className="grid-2">
                    <label>Image points (normalized [0..1] JSON)<textarea rows={3} value={imgPtsText} onChange={(e) => setImgPtsText(e.target.value)} /></label>
                    <label>World points (meters JSON)<textarea rows={3} value={worldPtsText} onChange={(e) => setWorldPtsText(e.target.value)} /></label>
                  </div>
                  <div className="form-row" style={{ marginTop: 10 }}>
                    <button className="btn" disabled={!calCamId} onClick={async () => {
                      const res = await apiFetch('/calibrations', { method: 'POST', body: JSON.stringify({ camera_id: calCamId, image_points: JSON.parse(imgPtsText), world_points: JSON.parse(worldPtsText) }) });
                      setCalResult(res);
                    }}>Compute &amp; save</button>
                    <button className="btn secondary" disabled={!calCamId} onClick={async () => {
                      setMeasureRes(await apiFetch(`/calibrations/${calCamId}/measure`, { method: 'POST', body: JSON.stringify({ p1: [0.2, 0.7], p2: [0.8, 0.7] }) }));
                    }}>Test measure (0.2→0.8)</button>
                  </div>
                  {calResult && <div className="kpi-sub">Status: {calResult.calibrated ? `Calibrated (error: ${calResult.reprojection_error_m} m)` : 'Uncalibrated'}</div>}
                  {measureRes && <div className="kpi-sub" style={{ marginTop: 6 }}>{measureRes.calibrated ? `Distance: ${measureRes.distance_m} m (${measureRes.distance_cm} cm)` : measureRes.note}</div>}
                </div>
              )}
            </>
          )}

          {/* ================= 7. SETTINGS (Profiles / Models & Health / Audit) ================= */}
          {tab === 'settings' && (
            <>
              <div className="page-head">
                <div>
                  <h2>Settings &amp; system health</h2>
                  <div className="page-sub">Offline hardware profiles, AI model registry, training metrics &amp; audit trail</div>
                </div>
              </div>

              <div className="filter-tabs">
                <button className={`filter-tab ${settingsSub === 'general' ? 'active' : ''}`} onClick={() => setSettingsSub('general')}>Profiles &amp; Reports</button>
                <button className={`filter-tab ${settingsSub === 'models' ? 'active' : ''}`} onClick={() => setSettingsSub('models')}>Models &amp; Training</button>
                <button className={`filter-tab ${settingsSub === 'audit' ? 'active' : ''}`} onClick={() => setSettingsSub('audit')}>Audit Log</button>
              </div>

              {settingsSub === 'general' && (
                <div className="grid-2">
                  <div className="card">
                    <h3>Hardware profile &amp; mode</h3>
                    <div className="form-row">
                      <label style={{ flex: 1 }}>Active profile
                        <select value={profilesData?.active || 'low_end'} onChange={async (e) => {
                          await apiFetch('/settings', { method: 'PUT', body: JSON.stringify({ active_profile_name: e.target.value }) });
                          loadTabExtras(); loadCore();
                        }}>
                          {(profilesData?.profiles || []).map((p: any) => <option key={p.name} value={p.name}>{p.name} — {p.description?.slice(0, 48)}</option>)}
                        </select>
                      </label>
                    </div>
                    <div className="form-row">
                      <button className="btn secondary" onClick={async () => { await apiFetch('/settings', { method: 'PUT', body: JSON.stringify({ pos_mode: 'cctv_only' }) }); loadCore(); }}>CCTV-Only mode</button>
                      <button className="btn" onClick={async () => { await apiFetch('/settings', { method: 'PUT', body: JSON.stringify({ pos_mode: 'cctv_plus_pos' }) }); loadCore(); }}>CCTV + POS mode</button>
                    </div>
                    <div style={{ display: 'flex', gap: 8, marginTop: 8 }}>
                      <a className="btn secondary" href="/api/reports/events.csv"><Download size={14} /> Export Events CSV</a>
                      <a className="btn secondary" href={`/api/reports/summary.html?days=${daysWindow}`} target="_blank" rel="noreferrer"><Download size={14} /> Printable PDF Report</a>
                    </div>
                  </div>
                  <div className="card">
                    <h3>System health</h3>
                    {hw ? (
                      <table>
                        <tbody>
                          <tr><td>OS</td><td>{hw.os}</td></tr>
                          <tr><td>CPU Usage</td><td>{hw.cpu_percent}% ({hw.cpu_count_logical} logical cores)</td></tr>
                          <tr><td>RAM Usage</td><td>{hw.ram_used_gb} / {hw.ram_total_gb} GB ({hw.ram_percent}%)</td></tr>
                          <tr><td>Process RAM</td><td>{hw.process_ram_mb} MB</td></tr>
                          <tr><td>Disk Free</td><td>{hw.disk_free_gb} / {hw.disk_total_gb} GB</td></tr>
                          <tr><td>Active Detector</td><td>{inf?.model_name || '—'} ({inf?.engine || '—'}, avg {inf?.avg_latency_ms ?? 0} ms)</td></tr>
                        </tbody>
                      </table>
                    ) : <div className="empty">Waiting for live telemetry...</div>}
                  </div>
                </div>
              )}

              {settingsSub === 'models' && (
                <div className="grid-2">
                  <div className="card">
                    <h3>Model registry</h3>
                    {(modelsData?.registry?.models || []).map((m: any) => (
                      <div key={m.id} style={{ padding: '10px 0', borderBottom: '1px solid var(--border)' }}>
                        <strong>{m.name}</strong> <span className={`badge ${m.downloaded ? 'online' : ''}`}>{m.downloaded ? `${m.size_mb} MB` : 'Not downloaded'}</span>
                        <div className="kpi-sub">License: {m.license} · Checksum: {m.checksum_verified === true ? 'Verified' : 'N/A'}</div>
                        <div className="kpi-sub">{m.notes}</div>
                      </div>
                    ))}
                  </div>
                  <div className="card">
                    <h3>Training runs</h3>
                    {(modelsData?.registry?.training_runs || []).length === 0 ? (
                      <div className="empty">No training runs recorded yet.</div>
                    ) : modelsData.registry.training_runs.map((tr: any) => (
                      <div key={tr.model_id} style={{ padding: '10px 0', borderBottom: '1px solid var(--border)', fontSize: 12.5 }}>
                        <strong>{tr.model_id}</strong> ({tr.epochs} epochs, {tr.duration_seconds}s)
                        <div className="kpi-sub">P: <strong>{tr.precision}</strong> · R: <strong>{tr.recall}</strong> · mAP50: <strong>{tr.mAP50}</strong> · mAP50-95: <strong>{tr.mAP50_95}</strong></div>
                        <div className="kpi-sub">Dataset: {tr.dataset}</div>
                        <div className="notice" style={{ marginTop: 8, marginBottom: 0 }}>{tr.honest_limitation}</div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {settingsSub === 'audit' && (
                <div className="card">
                  <h3>Audit log</h3>
                  {auditLogs.length === 0 ? <div className="empty">No audit events yet.</div> : (
                    <table>
                      <thead><tr><th>Time</th><th>User</th><th>Action</th><th>Resource</th></tr></thead>
                      <tbody>{auditLogs.map((a) => <tr key={a.id}><td>{new Date(a.timestamp).toLocaleString()}</td><td>{a.username}</td><td>{a.action}</td><td>{a.resource}</td></tr>)}</tbody>
                    </table>
                  )}
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}

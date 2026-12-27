import { useEffect, useRef, useState } from 'react';
import { apiFetch } from '../api';

interface TrackBox {
  track_id: number;
  class_name: string;
  confidence: number;
  bbox_norm: [number, number, number, number];
  color: string;
}

interface TimelineSample {
  t: number;
  tracks: TrackBox[];
}

interface EventMarker {
  id: string;
  t: number;
  event_type: string;
  summary: string;
  severity: string;
}

export function VideoAnalyzerPlayer({ jobId, filename, onClose }: { jobId: string; filename: string; onClose: () => void }) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [samples, setSamples] = useState<TimelineSample[]>([]);
  const [markers, setMarkers] = useState<EventMarker[]>([]);
  const [duration, setDuration] = useState(0);
  const [showOverlays, setShowOverlays] = useState(true);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [currentTime, setCurrentTime] = useState(0);
  const [filterMode, setFilterMode] = useState<'all' | 'lp' | 'ops'>('all');
  const [classFilter, setClassFilter] = useState('');
  const [err, setErr] = useState<string | null>(null);
  const [generating, setGenerating] = useState(false);

  const loadTracks = () => {
    setErr(null);
    apiFetch(`/videos/jobs/${jobId}/tracks`)
      .then((data) => {
        setSamples(data.samples || []);
        setMarkers(data.markers || []);
        if (data.duration_seconds) setDuration(data.duration_seconds);
      })
      .catch((e) => setErr(e?.message || 'No synchronized overlay timeline stored for this video job.'));
  };

  useEffect(() => { loadTracks(); }, [jobId]);
  useEffect(() => { if (videoRef.current) videoRef.current.playbackRate = playbackRate; }, [playbackRate]);

  const generateTracksNow = async () => {
    setGenerating(true);
    setErr(null);
    try {
      await apiFetch(`/videos/jobs/${jobId}/generate-tracks`, { method: 'POST' });
      loadTracks();
    } catch (e: any) {
      setErr(e?.message || 'Failed to generate synchronized overlays.');
    } finally {
      setGenerating(false);
    }
  };

  useEffect(() => {
    const v = videoRef.current;
    const c = canvasRef.current;
    if (!v || !c) return;
    let raf = 0;

    const render = () => {
      const rect = v.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0 && (c.width !== Math.round(rect.width) || c.height !== Math.round(rect.height))) {
        c.width = Math.round(rect.width);
        c.height = Math.round(rect.height);
      }
      const ctx = c.getContext('2d');
      if (ctx) {
        ctx.clearRect(0, 0, c.width, c.height);
        if (showOverlays && samples.length && v.videoWidth > 0 && v.videoHeight > 0) {
          const t = v.currentTime;
          let best = samples[0];
          let bestDiff = Math.abs(samples[0].t - t);
          for (let i = 1; i < samples.length; i++) {
            const d = Math.abs(samples[i].t - t);
            if (d < bestDiff) { bestDiff = d; best = samples[i]; }
            if (samples[i].t > t + 1.5) break;
          }
          if (bestDiff <= 1.2) {
            const containerAspect = c.width / c.height;
            const videoAspect = v.videoWidth / v.videoHeight;
            let dw = c.width, dh = c.height, ox = 0, oy = 0;
            if (videoAspect > containerAspect) {
              dw = c.width; dh = dw / videoAspect; oy = (c.height - dh) / 2;
            } else {
              dh = c.height; dw = dh * videoAspect; ox = (c.width - dw) / 2;
            }
            best.tracks
              .filter((tr) => !classFilter || tr.class_name.toLowerCase().includes(classFilter.toLowerCase()))
              .forEach((tr) => {
                const [x1n, y1n, x2n, y2n] = tr.bbox_norm;
                const x = ox + x1n * dw;
                const y = oy + y1n * dh;
                const w = (x2n - x1n) * dw;
                const h = (y2n - y1n) * dh;
                const col = tr.class_name === 'person' ? '#2ee5b0' : (tr.color || '#f4b740');
                ctx.strokeStyle = col;
                ctx.lineWidth = 2;
                ctx.strokeRect(x, y, w, h);
                const label = `ID: P${String(tr.track_id).padStart(2, '0')} · ${tr.class_name} ${Math.round(tr.confidence * 100)}%`;
                ctx.font = 'bold 11px system-ui';
                const tw = ctx.measureText(label).width + 10;
                ctx.fillStyle = col;
                ctx.fillRect(x, Math.max(0, y - 19), tw, 19);
                ctx.fillStyle = '#062118';
                ctx.fillText(label, x + 5, Math.max(13, y - 5));
              });
          }
        }
      }
      raf = requestAnimationFrame(render);
    };
    raf = requestAnimationFrame(render);
    return () => cancelAnimationFrame(raf);
  }, [samples, showOverlays, classFilter]);

  const jumpTo = (sec: number) => {
    if (videoRef.current) {
      videoRef.current.currentTime = Math.max(0, sec);
      videoRef.current.play().catch(() => {});
    }
  };

  const lpMarkers = markers.filter((m) => m.severity !== 'info' || m.event_type.includes('carrying') || m.event_type.includes('conceal') || m.event_type.includes('weapon'));
  const opsMarkers = markers.filter((m) => !lpMarkers.includes(m));
  const shownMarkers = filterMode === 'lp' ? lpMarkers : (filterMode === 'ops' ? opsMarkers : markers);
  const uniquePersons = new Set(samples.flatMap((s) => s.tracks.filter((t) => t.class_name === 'person').map((t) => t.track_id))).size;
  const effectiveDur = Math.max(1, duration || (samples.length ? samples[samples.length - 1].t : 1));

  return (
    <div style={{ marginTop: 14 }}>
      {err && (
        <div className="notice" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
          <span>{err}</span>
          <button className="btn small" disabled={generating} onClick={generateTracksNow}>
            {generating ? 'Generating Overlays...' : 'Generate Live Overlays Now'}
          </button>
        </div>
      )}

      <div className="video-layout">
        <div>
          <div className="card" style={{ padding: 12 }}>
            <div style={{ position: 'relative', background: '#02080d', borderRadius: 9, overflow: 'hidden' }}>
              <video
                ref={videoRef}
                src={`/api/videos/jobs/${jobId}/media`}
                controls
                onLoadedMetadata={(e) => { if (!duration && e.currentTarget.duration) setDuration(e.currentTarget.duration); }}
                onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
                style={{ width: '100%', maxHeight: '58vh', objectFit: 'contain', display: 'block', background: '#000' }}
              />
              <canvas ref={canvasRef} style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none' }} />
            </div>

            <div className="toolbar" style={{ marginTop: 10, marginBottom: 8, justifyContent: 'space-between' }}>
              <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
                <span className="badge verified">{currentTime.toFixed(1)}s / {effectiveDur.toFixed(1)}s</span>
                <select value={playbackRate} onChange={(e) => setPlaybackRate(Number(e.target.value))}>
                  <option value={0.5}>0.5×</option>
                  <option value={1}>1×</option>
                  <option value={1.5}>1.5×</option>
                  <option value={2}>2×</option>
                </select>
                <label style={{ flexDirection: 'row', alignItems: 'center', gap: 5, cursor: 'pointer' }}>
                  <input type="checkbox" checked={showOverlays} onChange={(e) => setShowOverlays(e.target.checked)} /> Detections
                </label>
                <input placeholder="Filter object..." value={classFilter} onChange={(e) => setClassFilter(e.target.value)} style={{ width: 130, padding: '5px 9px' }} />
              </div>
              <button className="btn small secondary" onClick={onClose}>Close player</button>
            </div>

            {/* Interactive event scrubber bar matching reference mockup */}
            <div style={{ position: 'relative', height: 22, background: 'var(--bg-deep)', borderRadius: 6, border: '1px solid var(--border)', marginTop: 6 }}>
              <div style={{ position: 'absolute', left: 0, top: 0, bottom: 0, width: `${Math.min(100, (currentTime / effectiveDur) * 100)}%`, background: 'var(--accent-dim)', borderRight: '2px solid var(--accent)' }} />
              {markers.slice(0, 60).map((m) => (
                <button
                  key={m.id}
                  title={`${m.t.toFixed(1)}s — ${m.summary}`}
                  onClick={() => jumpTo(m.t)}
                  style={{
                    position: 'absolute',
                    left: `${Math.min(99, (m.t / effectiveDur) * 100)}%`,
                    top: 4,
                    width: 8,
                    height: 12,
                    borderRadius: 2,
                    border: 0,
                    padding: 0,
                    cursor: 'pointer',
                    background: m.severity === 'info' ? '#2ee5b0' : '#f4b740',
                  }}
                />
              ))}
            </div>
          </div>

          <div className="grid-4" style={{ marginTop: 14, marginBottom: 0 }}>
            <div className="kpi-card"><div><div className="kpi-label">Person Tracks</div><div className="kpi-val">{uniquePersons}</div><div className="kpi-sub">Per-video anonymous IDs</div></div></div>
            <div className="kpi-card"><div><div className="kpi-label">Detected Events</div><div className="kpi-val">{markers.length}</div><div className="kpi-sub">{samples.length} synced samples</div></div></div>
            <div className="kpi-card"><div><div className="kpi-label">Coverage</div><div className="kpi-val">100%</div><div className="kpi-sub pos">Stored analysis loaded</div></div></div>
            <div className="kpi-card amber"><div><div className="kpi-label">LP / Review</div><div className="kpi-val">{lpMarkers.length}</div><div className="kpi-sub warn">Flagged for review</div></div></div>
          </div>
        </div>

        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
            <h3 style={{ margin: 0 }}>Event timeline</h3>
            <span className="kpi-sub">{shownMarkers.length} events</span>
          </div>
          <div className="filter-tabs">
            <button className={`filter-tab ${filterMode === 'all' ? 'active' : ''}`} onClick={() => setFilterMode('all')}>All ({markers.length})</button>
            <button className={`filter-tab ${filterMode === 'lp' ? 'active' : ''}`} onClick={() => setFilterMode('lp')}>Loss Prev ({lpMarkers.length})</button>
            <button className={`filter-tab ${filterMode === 'ops' ? 'active' : ''}`} onClick={() => setFilterMode('ops')}>Ops ({opsMarkers.length})</button>
          </div>
          <div className="feed-list" style={{ maxHeight: 500 }}>
            {shownMarkers.length === 0 ? <div className="empty">No events in this filter.</div> : shownMarkers.map((m) => (
              <div key={m.id} className="feed-item" onClick={() => jumpTo(m.t)}>
                <div>
                  <div style={{ fontWeight: 600, color: '#fff' }}>
                    <code style={{ color: 'var(--accent)', marginRight: 6 }}>{m.t.toFixed(1)}s</code>
                    {m.event_type}
                  </div>
                  <div className="ev-sub">{m.summary}</div>
                </div>
                <span className={`badge ${m.severity}`}>Jump</span>
              </div>
            ))}
          </div>
          <div className="kpi-sub" style={{ marginTop: 10 }}>File: {filename}</div>
        </div>
      </div>
    </div>
  );
}

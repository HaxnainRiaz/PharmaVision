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
  const [showOverlays, setShowOverlays] = useState(true);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [currentTime, setCurrentTime] = useState(0);
  const [err, setErr] = useState<string | null>(null);
  const [generating, setGenerating] = useState(false);
  const [classFilter, setClassFilter] = useState('');

  const loadTracks = () => {
    setErr(null);
    apiFetch(`/videos/jobs/${jobId}/tracks`)
      .then((data) => {
        setSamples(data.samples || []);
        setMarkers(data.markers || []);
      })
      .catch((e) => setErr(e?.message || 'No synchronized overlay timeline stored for this older video job.'));
  };

  useEffect(() => {
    loadTracks();
  }, [jobId]);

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
    if (videoRef.current) videoRef.current.playbackRate = playbackRate;
  }, [playbackRate]);

  // Draw synchronized color-coded bounding boxes matching the video frame time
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
          // Find nearest sample within 1.2s
          let best = samples[0];
          let bestDiff = Math.abs(samples[0].t - t);
          for (let i = 1; i < samples.length; i++) {
            const d = Math.abs(samples[i].t - t);
            if (d < bestDiff) { bestDiff = d; best = samples[i]; }
            if (samples[i].t > t + 1.5) break;
          }
          if (bestDiff <= 1.2) {
            // Compute actual contained video draw rect (object-fit: contain math!)
            const containerAspect = c.width / c.height;
            const videoAspect = v.videoWidth / v.videoHeight;
            let dw = c.width, dh = c.height, ox = 0, oy = 0;
            if (videoAspect > containerAspect) {
              dw = c.width;
              dh = dw / videoAspect;
              oy = (c.height - dh) / 2;
            } else {
              dh = c.height;
              dw = dh * videoAspect;
              ox = (c.width - dw) / 2;
            }

            best.tracks
              .filter((tr) => !classFilter || tr.class_name.toLowerCase().includes(classFilter.toLowerCase()))
              .forEach((tr) => {
                const [x1n, y1n, x2n, y2n] = tr.bbox_norm;
                const x = ox + x1n * dw;
                const y = oy + y1n * dh;
                const w = (x2n - x1n) * dw;
                const h = (y2n - y1n) * dh;
                const col = tr.color || '#22d3ee';
                ctx.strokeStyle = col;
                ctx.lineWidth = 2;
                ctx.strokeRect(x, y, w, h);
                const label = `#${tr.track_id} ${tr.class_name} ${Math.round(tr.confidence * 100)}%`;
                ctx.font = 'bold 11px system-ui';
                const tw = ctx.measureText(label).width + 8;
                ctx.fillStyle = col;
                ctx.fillRect(x, Math.max(0, y - 18), tw, 18);
                ctx.fillStyle = tr.class_name === 'cell phone' ? '#0f172a' : '#fff';
                ctx.fillText(label, x + 4, Math.max(13, y - 5));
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

  return (
    <div className="card" style={{ marginTop: 16 }}>
      <div className="form-row" style={{ justifyContent: 'space-between' }}>
        <h3 style={{ margin: 0 }}>Analyzed Video Player — {filename}</h3>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
          <label style={{ flexDirection: 'row', alignItems: 'center', gap: 4 }}>
            <input type="checkbox" checked={showOverlays} onChange={(e) => setShowOverlays(e.target.checked)} /> Overlays
          </label>
          <select value={playbackRate} onChange={(e) => setPlaybackRate(Number(e.target.value))}>
            <option value={0.5}>0.5×</option>
            <option value={1}>1×</option>
            <option value={1.5}>1.5×</option>
            <option value={2}>2×</option>
          </select>
          <input placeholder="Filter object..." value={classFilter} onChange={(e) => setClassFilter(e.target.value)} style={{ width: 130 }} />
          <button className="btn small secondary" onClick={onClose}>Close</button>
        </div>
      </div>

      {err && (
        <div className="notice" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
          <span>{err}</span>
          <button className="btn small" disabled={generating} onClick={generateTracksNow}>
            {generating ? 'Generating Overlays...' : 'Generate Live Overlays Now'}
          </button>
        </div>
      )}

      <div style={{ position: 'relative', background: '#020617', borderRadius: 8, overflow: 'hidden' }}>
        <video
          ref={videoRef}
          src={`/api/videos/jobs/${jobId}/media`}
          controls
          onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
          style={{ width: '100%', maxHeight: '62vh', objectFit: 'contain', display: 'block', background: '#000' }}
        />
        <canvas
          ref={canvasRef}
          style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none' }}
        />
      </div>

      <div style={{ marginTop: 12 }}>
        <div className="kpi-sub" style={{ marginBottom: 6 }}>
          Current time: {currentTime.toFixed(1)}s · Synced samples: {samples.length} · Event markers: {markers.length}
        </div>
        {markers.length > 0 && (
          <div style={{ maxHeight: 200, overflowY: 'auto', border: '1px solid var(--border)', borderRadius: 8 }}>
            <table>
              <thead><tr><th>Time</th><th>Type</th><th>Summary</th><th></th></tr></thead>
              <tbody>
                {markers.map((m) => (
                  <tr key={m.id}>
                    <td><code>{m.t.toFixed(1)}s</code></td>
                    <td><span className={`badge ${m.severity}`}>{m.event_type}</span></td>
                    <td>{m.summary}</td>
                    <td><button className="btn small secondary" onClick={() => jumpTo(m.t)}>Jump</button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}

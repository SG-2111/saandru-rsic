import { useState } from 'react';
import { ShieldCheck, UploadCloud, FileVideo, AlertTriangle, CheckCircle2, Activity } from 'lucide-react';
import { analyzeVideo } from './services/api';

export default function App() {
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  async function submit(event) {
    event.preventDefault();
    if (!file) return;
    setBusy(true); setError(''); setResult(null);
    try { setResult(await analyzeVideo(file)); }
    catch (err) { setError(err.message); }
    finally { setBusy(false); }
  }

  return <div className="shell">
    <header className="topbar"><div className="brand"><span className="brand-icon"><ShieldCheck size={21}/></span><span>Saandru</span></div><span className="top-label">EVIDENCE INTEGRITY PLATFORM</span></header>
    <main>
      <section className="hero"><p className="eyebrow">TWO-WHEELER SAFETY · ENFORCEMENT ASSURANCE</p><h1>Evidence should be<br/><em>worthy of trust.</em></h1><p className="intro">Review footage quality before a helmet-violation event is linked to a vehicle and its registration plate.</p></section>
      <section className="workspace">
        <div className="section-heading"><div><p className="eyebrow">01 / INPUT</p><h2>Submit enforcement footage</h2></div><span className="pill">LOCAL DEMO</span></div>
        <form onSubmit={submit}>
          <label className="dropzone"><UploadCloud size={30}/><strong>{file ? file.name : 'Choose a video to inspect'}</strong><span>MP4, MOV, AVI or MKV · Maximum 200 MB</span><input type="file" accept="video/mp4,video/quicktime,video/x-msvideo,video/x-matroska" onChange={e => {setFile(e.target.files?.[0] || null); setResult(null); setError('');}} /></label>
          <button disabled={!file || busy}>{busy ? 'Inspecting footage…' : 'Run initial evidence check'} <span>→</span></button>
        </form>
        {error && <div className="error"><AlertTriangle size={17}/>{error}</div>}
      </section>
      {result && <section className="results">
        <div className="section-heading"><div><p className="eyebrow">02 / REPORT</p><h2>Initial quality assessment</h2></div><span className={`status ${result.quality_summary.overall_status === 'REVIEW' ? 'review' : 'passed'}`}>{result.quality_summary.overall_status}</span></div>
        <div className="stats"><div><span>Duration</span><strong>{result.video.duration_seconds ?? '—'} s</strong></div><div><span>Resolution</span><strong>{result.video.width} × {result.video.height}</strong></div><div><span>Frames sampled</span><strong>{result.quality_summary.sampled_frames}</strong></div><div><span>Frames flagged</span><strong>{result.quality_summary.flagged_frames}</strong></div></div>
        <div className="frame-list"><h3>Frame quality checks</h3>{result.frame_checks.map(frame => <div className="frame-row" key={frame.frame_index}><span>Frame {frame.frame_index}</span><span>Blur score: {frame.blur_score}</span><span>Brightness: {frame.brightness}</span><span className={frame.quality_flags.length ? 'flag' : 'clear'}>{frame.quality_flags.join(', ') || 'No basic quality flag'}</span></div>)}</div>
        <p className="disclaimer"><AlertTriangle size={16}/> This is only a preliminary blur/brightness check. It does not detect helmet violations, identify vehicles or verify number plates.</p>
      </section>}
      <footer><span><Activity size={15}/> Saandru · Prototype v0.1</span><span>Human review remains mandatory</span></footer>
    </main>
  </div>;
}

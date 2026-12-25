const API_BASE = 'http://localhost:8000/api';

export async function analyzeVideo(file) {
  const body = new FormData();
  body.append('file', file);
  const response = await fetch(`${API_BASE}/videos/analyze`, { method: 'POST', body });
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || 'Video analysis failed.');
  return data;
}

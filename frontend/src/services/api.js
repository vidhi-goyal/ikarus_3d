// frontend/src/services/api.js
import axios from "axios";

const API_BASE = process.env.REACT_APP_API_BASE || "http://localhost:8000/api";

export async function recommendByText(prompt, top_k=6) {
  const res = await axios.post(`${API_BASE}/recommend`, { prompt, top_k });
  return res.data;
}

export async function getAnalytics() {
  const res = await axios.get(`${API_BASE}/analytics`);
  return res.data;
}

export async function cvPredict(image_url) {
  const res = await axios.post(`${API_BASE}/cv/predict`, { image_url });
  return res.data;
}

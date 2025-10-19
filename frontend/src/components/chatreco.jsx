// frontend/src/components/ChatReco.jsx
import React, {useState} from 'react';
import { recommendByText } from '../services/api';
import ProductCard from './ProductCard';

export default function ChatReco(){
  const [prompt, setPrompt] = useState("");
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);

  const onSubmit = async (e) => {
    e.preventDefault();
    if(!prompt) return;
    setLoading(true);
    try{
      const res = await recommendByText(prompt, 8);
      setResults(res.results || []);
    } catch (err){
      console.error(err);
      alert("Error fetching recommendations");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div style={{padding:20}}>
      <h2>Chat Recommender</h2>
      <form onSubmit={onSubmit} style={{display:'flex', gap:8, marginBottom:16}}>
        <input value={prompt} onChange={(e)=>setPrompt(e.target.value)} placeholder="Describe what you want (e.g., 'minimalist oak side table')" style={{flex:1, padding:8}} />
        <button disabled={loading} type="submit">{loading ? "Searching..." : "Search"}</button>
      </form>
      <div style={{display:'flex', flexWrap:'wrap'}}>
        {results.map(r => <ProductCard key={r.id} product={r} />)}
      </div>
    </div>
  )
}

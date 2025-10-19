// frontend/src/components/Analytics.jsx
import React, {useEffect, useState} from 'react';
import { getAnalytics } from '../services/api';

export default function Analytics(){
  const [stats, setStats] = useState(null);
  useEffect(()=> {
    getAnalytics().then(setStats).catch(err=>console.error(err));
  }, []);
  if(!stats) return <div>Loading analytics...</div>;
  return (
    <div style={{padding:20}}>
      <h2>Dataset Analytics</h2>
      <div style={{display:'grid', gridTemplateColumns:'repeat(4,1fr)', gap:12}}>
        <div style={{padding:12, border:'1px solid #eee'}}>Products <h3>{stats.num_products}</h3></div>
        <div style={{padding:12, border:'1px solid #eee'}}>Categories <h3>{stats.categories}</h3></div>
        <div style={{padding:12, border:'1px solid #eee'}}>Min Price <h3>{stats.price_min}</h3></div>
        <div style={{padding:12, border:'1px solid #eee'}}>Max Price <h3>{stats.price_max}</h3></div>
      </div>
    </div>
  )
}

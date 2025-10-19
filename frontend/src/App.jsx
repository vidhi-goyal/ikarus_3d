// frontend/src/App.jsx
import React from 'react';
import ChatReco from './components/ChatReco';
import Analytics from './components/Analytics';

function App(){
  return (
    <div>
      <header style={{padding:16, background:'#111', color:'#fff'}}>
        <h1>Product Recommender</h1>
      </header>
      <main style={{display:'flex', gap:24, padding:20}}>
        <div style={{flex:2}}>
          <ChatReco />
        </div>
        <aside style={{flex:1}}>
          <Analytics />
        </aside>
      </main>
    </div>
  )
}

export default App;

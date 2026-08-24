import { useState, useEffect } from 'react';
import { Settings, Sparkles } from 'lucide-react';
import SettingsSidebar from './components/SettingsSidebar';
import ChatInterface from './components/ChatInterface';

export interface AppSettings {
  llm_provider: string;
  openai_api_key: string;
  gemini_api_key: string;
  llm_model: string;
  embedding_model: string;
  lm_studio_base_url: string;
  llm_temperature: number;
  planner_temperature: number;
  writer_temperature: number;
  critic_temperature: number;
  dense_top_k: number;
  bm25_top_k: number;
  rerank_top_k: number;
  chunk_size: number;
  chunk_overlap: number;
  rrf_k: number;
  max_agent_iterations: number;
  max_writer_retries: number;
  critic_approval_threshold: number;
}

function App() {
  const [settings, setSettings] = useState<AppSettings | null>(null);
  const [isSidebarOpen, setSidebarOpen] = useState(true);

  // Fetch settings on mount
  useEffect(() => {
    fetch('http://localhost:8000/api/settings')
      .then(res => res.json())
      .then(data => setSettings(data))
      .catch(err => console.error("Failed to load settings", err));
  }, []);

  const handleSaveSettings = async (newSettings: AppSettings) => {
    try {
      const res = await fetch('http://localhost:8000/api/settings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(newSettings),
      });
      if (res.ok) {
        setSettings(newSettings);
      }
    } catch (err) {
      console.error("Failed to save settings", err);
    }
  };

  if (!settings) return <div className="app-container"><div className="glass-panel" style={{margin:'auto', padding:'2rem'}}>Loading...</div></div>;

  return (
    <>
    <div className="mesh-bg"></div>
    <div className="app-container">
      {isSidebarOpen && (
        <aside className="sidebar glass-panel">
          <h2><Settings size={20} className="text-accent" /> Settings</h2>
          <SettingsSidebar settings={settings} onSave={handleSaveSettings} />
        </aside>
      )}
      
      <main className="main-content">
        <header className="glass-panel" style={{padding: '1rem 2rem', display: 'flex', alignItems: 'center', gap: '1rem', marginBottom: '1rem', borderBottom: 'none'}}>
          <button onClick={() => setSidebarOpen(!isSidebarOpen)} className="btn" style={{padding: '0.5rem', border: '1px solid var(--glass-border)'}}>
            <Settings size={20} />
          </button>
          <div style={{display: 'flex', alignItems: 'center', gap: '0.5rem'}}>
            <Sparkles size={24} color="var(--accent)" />
            <h1 style={{fontSize: '1.25rem', fontWeight: 600}}>Research Assistant UI</h1>
          </div>
        </header>
        
        <ChatInterface />
      </main>
    </div>
    </>
  );
}

export default App;

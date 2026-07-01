import { useState } from 'react';
import type { AppSettings } from '../App';

interface Props {
  settings: AppSettings;
  onSave: (settings: AppSettings) => void;
}

export default function SettingsSidebar({ settings, onSave }: Props) {
  const [localSettings, setLocalSettings] = useState<AppSettings>(settings);
  const [isSaving, setIsSaving] = useState(false);

  const handleChange = (field: keyof AppSettings, value: any) => {
    setLocalSettings(prev => ({ ...prev, [field]: value }));
  };

  const handleSave = async () => {
    setIsSaving(true);
    await onSave(localSettings);
    setIsSaving(false);
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      
      <section>
        <h3>Provider Configuration</h3>
        <div className="setting-group">
          <label>LLM Provider</label>
          <select 
            value={localSettings.llm_provider}
            onChange={(e) => handleChange('llm_provider', e.target.value)}
          >
            <option value="lm_studio">LM Studio (Local)</option>
            <option value="openai">OpenAI API</option>
          </select>
        </div>
        {localSettings.llm_provider === 'openai' && (
          <div className="setting-group">
            <label>OpenAI API Key</label>
            <input 
              type="password" 
              value={localSettings.openai_api_key}
              onChange={(e) => handleChange('openai_api_key', e.target.value)}
              placeholder="sk-..."
            />
          </div>
        )}
      </section>

      <section>
        <h3>Temperatures</h3>
        <div className="setting-group">
          <label>Global / Fallback <span className="val-badge">{localSettings.llm_temperature}</span></label>
          <input 
            type="range" min="0" max="2" step="0.1" 
            value={localSettings.llm_temperature}
            onChange={(e) => handleChange('llm_temperature', parseFloat(e.target.value))}
          />
        </div>
        <div className="setting-group">
          <label>Planner <span className="val-badge">{localSettings.planner_temperature}</span></label>
          <input 
            type="range" min="0" max="2" step="0.1" 
            value={localSettings.planner_temperature}
            onChange={(e) => handleChange('planner_temperature', parseFloat(e.target.value))}
          />
        </div>
        <div className="setting-group">
          <label>Writer <span className="val-badge">{localSettings.writer_temperature}</span></label>
          <input 
            type="range" min="0" max="2" step="0.1" 
            value={localSettings.writer_temperature}
            onChange={(e) => handleChange('writer_temperature', parseFloat(e.target.value))}
          />
        </div>
        <div className="setting-group">
          <label>Critic <span className="val-badge">{localSettings.critic_temperature}</span></label>
          <input 
            type="range" min="0" max="2" step="0.1" 
            value={localSettings.critic_temperature}
            onChange={(e) => handleChange('critic_temperature', parseFloat(e.target.value))}
          />
        </div>
      </section>

      <section>
        <h3>Retrieval Params</h3>
        <div className="setting-group">
          <label>Chunk Size <span className="val-badge">{localSettings.chunk_size}</span></label>
          <input 
            type="number" min="100" max="4000"
            value={localSettings.chunk_size}
            onChange={(e) => handleChange('chunk_size', parseInt(e.target.value))}
          />
        </div>
        <div className="setting-group">
          <label>Chunk Overlap <span className="val-badge">{localSettings.chunk_overlap}</span></label>
          <input 
            type="number" min="0" max="1000"
            value={localSettings.chunk_overlap}
            onChange={(e) => handleChange('chunk_overlap', parseInt(e.target.value))}
          />
        </div>
        <div className="setting-group">
          <label>Dense Top-K</label>
          <input 
            type="number" min="1" max="100"
            value={localSettings.dense_top_k}
            onChange={(e) => handleChange('dense_top_k', parseInt(e.target.value))}
          />
        </div>
        <div className="setting-group">
          <label>BM25 Top-K</label>
          <input 
            type="number" min="1" max="100"
            value={localSettings.bm25_top_k}
            onChange={(e) => handleChange('bm25_top_k', parseInt(e.target.value))}
          />
        </div>
        <div className="setting-group">
          <label>Rerank Top-K (Final Context)</label>
          <input 
            type="number" min="1" max="20"
            value={localSettings.rerank_top_k}
            onChange={(e) => handleChange('rerank_top_k', parseInt(e.target.value))}
          />
        </div>
        <div className="setting-group">
          <label>RRF K (Hybrid Fusion) <span className="val-badge">{localSettings.rrf_k}</span></label>
          <input 
            type="number" min="1" max="100"
            value={localSettings.rrf_k}
            onChange={(e) => handleChange('rrf_k', parseInt(e.target.value))}
          />
        </div>
      </section>

      <section>
        <h3>Agentic Parameters</h3>
        <div className="setting-group">
          <label>Max Agent Iterations <span className="val-badge">{localSettings.max_agent_iterations}</span></label>
          <input 
            type="range" min="1" max="10" step="1" 
            value={localSettings.max_agent_iterations}
            onChange={(e) => handleChange('max_agent_iterations', parseInt(e.target.value))}
          />
        </div>
        <div className="setting-group">
          <label>Max Writer Retries <span className="val-badge">{localSettings.max_writer_retries}</span></label>
          <input 
            type="range" min="0" max="5" step="1" 
            value={localSettings.max_writer_retries}
            onChange={(e) => handleChange('max_writer_retries', parseInt(e.target.value))}
          />
        </div>
        <div className="setting-group">
          <label>Critic Approval Threshold <span className="val-badge">{localSettings.critic_approval_threshold}</span></label>
          <input 
            type="range" min="1" max="10" step="1" 
            value={localSettings.critic_approval_threshold}
            onChange={(e) => handleChange('critic_approval_threshold', parseInt(e.target.value))}
          />
        </div>
      </section>

      <button 
        className="btn btn-primary" 
        onClick={handleSave}
        disabled={isSaving}
        style={{ marginTop: 'auto' }}
      >
        {isSaving ? 'Saving...' : 'Apply & Save Settings'}
      </button>
    </div>
  );
}

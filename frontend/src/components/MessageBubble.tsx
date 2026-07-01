import { useState } from 'react';
import ReactMarkdown from 'react-markdown';
import { ChevronDown, ChevronUp, Cpu, User, CheckCircle, XCircle } from 'lucide-react';

export interface SourceDoc {
  source: string;
  page: number | null;
  rerank_score: number | null;
  content: string;
}

export interface MessagePayload {
  role: 'user' | 'ai';
  text: string;
  strategy?: string;
  sources?: SourceDoc[];
  critic_score?: number | null;
  critic_approved?: boolean | null;
  writer_confidence?: number | null;
  plan?: any;
}

export default function MessageBubble({ msg }: { msg: MessagePayload }) {
  const [showSources, setShowSources] = useState(false);

  const isAI = msg.role === 'ai';

  return (
    <div className={`message ${msg.role}`}>
      <div style={{display: 'flex', gap: '1.25rem', alignItems: 'flex-start'}}>
        
        {isAI ? (
          <div className="avatar ai">
            <Cpu size={20} color="white" />
          </div>
        ) : (
          <div className="avatar user">
            <User size={20} color="var(--text-muted)" />
          </div>
        )}

        <div className="message-content" style={{flex: 1, minWidth: 0}}>
          
          {/* Metadata Badges for AI */}
          {isAI && (
            <div className="badges">
              <span className="badge flag" style={{textTransform: 'capitalize'}}>
                Strategy: {msg.strategy}
              </span>
              
              {msg.plan && (
                <>
                  <span className="badge intent">Intent: {msg.plan.intent}</span>
                  {msg.plan.needs_decomposition && <span className="badge flag">Decomp</span>}
                  {msg.plan.needs_hyde && <span className="badge flag">HyDE</span>}
                  {msg.plan.needs_bm25 && <span className="badge flag">BM25</span>}
                </>
              )}

              {msg.critic_score !== undefined && msg.critic_score !== null && (
                <span className={`badge score ${msg.critic_approved ? '' : 'rejected'}`} style={{borderColor: msg.critic_approved ? '' : 'rgba(239, 68, 68, 0.3)', color: msg.critic_approved ? '' : '#fca5a5', background: msg.critic_approved ? '' : 'rgba(239, 68, 68, 0.2)'}}>
                  {msg.critic_approved ? <CheckCircle size={12}/> : <XCircle size={12}/>}
                  Critic: {msg.critic_score}/10
                </span>
              )}

              {msg.writer_confidence !== undefined && msg.writer_confidence !== null && (
                <span className="badge score" style={{background: 'rgba(255,255,255,0.05)', color: 'var(--text-muted)', border: '1px solid var(--border-color)'}}>
                  Confidence: {Math.round(msg.writer_confidence * 100)}%
                </span>
              )}
            </div>
          )}

          {/* Actual Message Text */}
          <div className="message-bubble">
            <div className="markdown">
              <ReactMarkdown>{msg.text}</ReactMarkdown>
            </div>
          </div>

          {/* Sources Drawer */}
          {isAI && msg.sources && msg.sources.length > 0 && (
            <div className="sources-drawer">
              <div className="sources-header" onClick={() => setShowSources(!showSources)}>
                <div style={{display:'flex', alignItems:'center', gap:'0.5rem'}}>
                  <span>Sources ({msg.sources.length})</span>
                </div>
                {showSources ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
              </div>
              
              {showSources && (
                <div className="sources-list">
                  {msg.sources.map((s, idx) => (
                    <div key={idx} className="source-item">
                      <div className="source-number">[{idx + 1}]</div>
                      <div>
                        <div style={{color: 'var(--text-main)', marginBottom: '0.25rem'}}>{s.source} {s.page ? `(Page ${s.page})` : ''}</div>
                        <div style={{fontSize: '0.75rem', lineHeight: 1.4}}>{s.content}</div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

        </div>
      </div>
    </div>
  );
}

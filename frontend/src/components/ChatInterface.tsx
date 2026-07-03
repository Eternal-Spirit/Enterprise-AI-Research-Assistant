import { useState, useRef, useEffect } from 'react';
import { Send, Cpu, Paperclip, Loader2, Square } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import MessageBubble, { type MessagePayload } from './MessageBubble';

const STAGE_LABELS: Record<string, { icon: string; text: string }> = {
  planning:   { icon: '🧠', text: 'Analyzing your question...' },
  retrieving: { icon: '🔍', text: 'Searching knowledge base...' },
  writing:    { icon: '✍️', text: 'Synthesizing answer...' },
  evaluating: { icon: '⚖️', text: 'Evaluating quality...' },
  revising:   { icon: '🔄', text: 'Improving answer...' },
};

export default function ChatInterface() {
  const [input, setInput] = useState('');
  const [messages, setMessages] = useState<MessagePayload[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [strategy, setStrategy] = useState('planner');
  const [thinkingStage, setThinkingStage] = useState<string | null>(null);
  const [streamingText, setStreamingText] = useState('');
  
  const endOfMessagesRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const abortControllerRef = useRef<AbortController | null>(null);

  // Auto-scroll to bottom
  useEffect(() => {
    endOfMessagesRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading, thinkingStage]);

  const handleSend = async () => {
    if (!input.trim() || isLoading) return;

    const query = input;
    const userMsg: MessagePayload = { role: 'user', text: query };
    setMessages(prev => [...prev, userMsg]);
    setInput('');
    setIsLoading(true);
    setThinkingStage('planning');
    setStreamingText('');

    abortControllerRef.current = new AbortController();

    try {
      const res = await fetch('http://localhost:8000/api/ask/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: query, strategy, top_k: 3 }),
        signal: abortControllerRef.current.signal
      });

      if (!res.ok || !res.body) throw new Error('API Error');

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';

        for (const line of lines) {
          if (!line.startsWith('data: ')) continue;
          const jsonStr = line.slice(6).trim();
          if (!jsonStr) continue;

          try {
            const event = JSON.parse(jsonStr);

            if (event.stage === 'done') {
              const aiMsg: MessagePayload = {
                role: 'ai',
                text: event.answer,
                strategy: event.strategy,
                sources: event.sources,
                critic_score: event.critic_score,
                critic_approved: event.critic_approved,
                writer_confidence: event.writer_confidence,
                plan: event.plan
              };
              setMessages(prev => [...prev, aiMsg]);
              setThinkingStage(null);
              setStreamingText('');
            } else if (event.stage === 'error') {
              setMessages(prev => [...prev, { role: 'ai', text: `❌ Error: ${event.message}` }]);
              setThinkingStage(null);
              setStreamingText('');
            } else if (event.stage === 'writing_chunk') {
              setStreamingText(prev => prev + event.chunk);
            } else if (event.stage === 'writing_clear') {
              setStreamingText('');
            } else {
              setThinkingStage(event.stage);
            }
          } catch {
            // ignore malformed JSON
          }
        }
      }
    } catch (err: any) {
      if (err.name === 'AbortError') {
        setMessages(prev => [
          ...prev, 
          { 
            role: 'ai', 
            text: streamingText ? (streamingText + '\n\n*(Stopped by user)*') : '*(Stopped by user)*' 
          }
        ]);
        setThinkingStage(null);
        setStreamingText('');
      } else {
        console.error(err);
        setMessages(prev => [...prev, { role: 'ai', text: 'Sorry, I encountered an error communicating with the backend.' }]);
      }
    } finally {
      setIsLoading(false);
      setThinkingStage(null);
      abortControllerRef.current = null;
    }
  };

  const handleStop = () => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;

    setIsUploading(true);
    const formData = new FormData();
    for (let i = 0; i < files.length; i++) {
      formData.append("files", files[i]);
    }

    try {
      const res = await fetch('http://localhost:8000/api/upload', {
        method: 'POST',
        body: formData
      });
      const data = await res.json();
      
      if (res.ok) {
        const text = `📁 **Uploaded ${data.uploaded?.length || 0} files**\n` + 
                     (data.skipped?.length ? `\n_Skipped ${data.skipped.length} existing files._\n` : '') +
                     `\n${data.message}`;
        setMessages(prev => [...prev, { role: 'ai', text }]);
      } else {
        throw new Error(data.detail || 'Upload failed');
      }
    } catch (err: any) {
      console.error(err);
      setMessages(prev => [...prev, { role: 'ai', text: `❌ Failed to upload PDF: ${err.message}` }]);
    } finally {
      setIsUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  return (
    <div style={{display: 'flex', flexDirection: 'column', height: '100%', overflow: 'hidden'}}>
      
      <div className="chat-messages">
        {messages.length === 0 && (
          <div style={{margin: 'auto', textAlign: 'center', color: 'var(--text-muted)', display:'flex', flexDirection:'column', alignItems:'center', gap:'1rem'}}>
            <Cpu size={48} style={{opacity: 0.2}} />
            <h2 style={{fontSize:'1.5rem'}}>Research Assistant</h2>
            <p>Ask a question based on your indexed PDFs.</p>
          </div>
        )}

        {messages.map((msg, i) => (
          <MessageBubble key={i} msg={msg} />
        ))}
        
        {isLoading && (
          <div className="message ai">
            <div style={{display: 'flex', gap: '1.25rem', alignItems: 'flex-start'}}>
              <div className="avatar ai">
                <Cpu size={20} color="white" />
              </div>
              <div className="message-content">
                <div className="thinking-status">
                  {thinkingStage && STAGE_LABELS[thinkingStage] && (
                    <div className="thinking-stage" style={{marginBottom: streamingText ? '1rem' : '0'}}>
                      <span className="thinking-icon">{STAGE_LABELS[thinkingStage].icon}</span>
                      <span className="thinking-text">{STAGE_LABELS[thinkingStage].text}</span>
                      <span className="thinking-pulse"></span>
                    </div>
                  )}
                  {!thinkingStage && !streamingText && (
                    <div className="message-bubble typing-indicator">
                      <span></span><span></span><span></span>
                    </div>
                  )}
                </div>
                {streamingText && (
                  <div className="message-bubble" style={{width: '100%', marginTop: '0.5rem'}}>
                    <div className="markdown">
                      <ReactMarkdown>{streamingText}</ReactMarkdown>
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}
        <div ref={endOfMessagesRef} />
      </div>

      <div className="input-area">
        <div style={{maxWidth: '900px', margin: '0 auto', display:'flex', justifyContent:'flex-end', marginBottom:'0.75rem'}}>
          <select 
            value={strategy}
            onChange={(e) => setStrategy(e.target.value)}
            className="strategy-select"
          >
            <option value="planner">Strategy: Planner (Auto)</option>
            <option value="agentic">Strategy: Agentic</option>
            <option value="decomposition">Strategy: Decomposition</option>
            <option value="hybrid">Strategy: Hybrid</option>
            <option value="contextual">Strategy: Contextual ⓘ</option>
          </select>
        </div>

        <div className="input-container">
          <input 
            type="file" 
            accept=".pdf" 
            multiple
            ref={fileInputRef} 
            style={{display: 'none'}} 
            onChange={handleFileUpload} 
          />
          <button 
            className="upload-btn" 
            onClick={() => fileInputRef.current?.click()}
            disabled={isUploading}
            title="Upload PDF"
          >
            {isUploading ? <Loader2 size={20} className="animate-spin" /> : <Paperclip size={20} />}
          </button>

          <textarea
            className="chat-input"
            placeholder="Ask a question or upload a PDF..."
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={e => e.key === 'Enter' && !e.shiftKey && !isLoading && input.trim() && (e.preventDefault(), handleSend())}
            disabled={isLoading}
            rows={1}
          />
          
          {isLoading ? (
            <button className="send-btn stop-btn" onClick={handleStop} title="Stop Generating">
              <Square size={18} fill="currentColor" />
            </button>
          ) : (
            <button 
              className="send-btn" 
              onClick={() => handleSend()} 
              disabled={!input.trim()}
            >
              <Send size={18} />
            </button>
          )}
        </div>
      </div>

    </div>
  );
}

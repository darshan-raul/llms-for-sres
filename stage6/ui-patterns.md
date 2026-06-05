---
title: "6C — UI Patterns for LLM Products"
description: Chat interfaces, copilot patterns, dashboard widgets, and embedding LLM capabilities into existing products
author: darshan
created: 2026-06-05
tags: [stage-6, llm-app, ui-patterns, chat-ui, copilot, dashboard, frontend]
---

# 6C — UI Patterns for LLM Products

**Module:** stage6/ui-patterns.md  
**Goal:** Implement effective UI patterns for LLM-powered products — from chat interfaces to embedded copilots.  
**Prerequisites:** stage6/api-design-and-ux.md

---

## 1. The LLM UI Spectrum

LLM products manifest in different UI forms:

```
┌─────────────────────────────────────────────────────────────┐
│                    LLM UI SPECTRUM                         │
│                                                             │
│  Chat Interface          → Conversational AI, assistants   │
│  Copilot / Inline       → AI suggestions embedded in apps  │
│  Dashboard Widget        → AI insights in existing UIs     │
│  Command Palette        → Developer tools, quick actions   │
│  API-First              → Programmatic access, no UI       │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Chat Interface Pattern

The most common LLM UI pattern:

```javascript
// React chat interface component
function ChatInterface({ sessionId }) {
    const [messages, setMessages] = useState([]);
    const [input, setInput] = useState('');
    const [isStreaming, setIsStreaming] = useState(false);
    const messagesEndRef = useRef(null);

    const scrollToBottom = () => {
        messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    };

    const sendMessage = async () => {
        if (!input.trim()) return;

        const userMessage = { role: 'user', content: input };
        setMessages(prev => [...prev, userMessage]);
        setInput('');
        setIsStreaming(true);

        // Stream response
        const response = await fetch('/api/chat/stream', {
            method: 'POST',
            body: JSON.stringify({ query: input, session_id: sessionId }),
        });

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let assistantMessage = { role: 'assistant', content: '' };

        setMessages(prev => [...prev, assistantMessage]);

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            const chunk = decoder.decode(value);
            assistantMessage.content += chunk;
            setMessages(prev => {
                const updated = [...prev];
                updated[updated.length - 1] = { ...assistantMessage };
                return updated;
            });
            scrollToBottom();
        }

        setIsStreaming(false);
    };

    return (
        <div className="chat-container">
            <div className="messages">
                {messages.map((m, i) => (
                    <Message key={i} role={m.role} content={m.content} />
                ))}
                <div ref={messagesEndRef} />
            </div>
            <div className="input-area">
                <input
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyPress={(e) => e.key === 'Enter' && sendMessage()}
                    placeholder="Ask me anything..."
                />
                <button onClick={sendMessage} disabled={isStreaming}>
                    {isStreaming ? 'Thinking...' : 'Send'}
                </button>
            </div>
        </div>
    );
}
```

---

## 3. Copilot / Inline Suggestion Pattern

AI suggestions embedded inline in existing workflows:

```javascript
// Inline suggestion component (like GitHub Copilot)
function InlineCopilot({ context, onAccept, onReject }) {
    const [suggestion, setSuggestion] = useState(null);
    const [loading, setLoading] = useState(false);

    useEffect(() => {
        // Fetch suggestion when context changes
        setLoading(true);
        fetch('/api/copilot/suggest', {
            method: 'POST',
            body: JSON.stringify({ context })
        }).then(res => res.json())
          .then(data => setSuggestion(data.suggestion))
          .finally(() => setLoading(false));
    }, [context]);

    if (!suggestion || loading) {
        return <span className="copilot-loading">AI thinking...</span>;
    }

    return (
        <span className="copilot-suggestion">
            <span className="suggestion-text">{suggestion.text}</span>
            <span className="copilot-actions">
                <button onClick={() => onAccept(suggestion)}>Accept</button>
                <button onClick={() => onReject()}>Dismiss</button>
            </span>
        </span>
    );
}
```

---

## 4. Dashboard Widget Pattern

AI insights embedded in operational dashboards:

```javascript
// Kubernetes dashboard with AI insights widget
function KubernetesDashboard({ clusterData }) {
    return (
        <div className="dashboard">
            {/* Standard metrics */}
            <PodStatusWidget pods={clusterData.pods} />
            <ResourceUsageWidget usage={clusterData.usage} />
            <EventLogWidget events={clusterData.events} />

            {/* AI Insights widget */}
            <AIInsightsWidget
                title="AI Analysis"
                insightType="kubernetes"
                data={clusterData}
                refreshInterval={30000}
            />
        </div>
    );
}

// AI Insights widget component
function AIInsightsWidget({ title, insightType, data, refreshInterval }) {
    const [insights, setInsights] = useState([]);
    const [loading, setLoading] = useState(true);

    useEffect(() => {
        const fetchInsights = async () => {
            const res = await fetch('/api/insights', {
                method: 'POST',
                body: JSON.stringify({ type: insightType, data })
            });
            const result = await res.json();
            setInsights(result.insights);
            setLoading(false);
        };

        fetchInsights();
        const interval = setInterval(fetchInsights, refreshInterval);
        return () => clearInterval(interval);
    }, [insightType, data, refreshInterval]);

    return (
        <div className="insights-widget">
            <h3>{title}</h3>
            {loading ? (
                <Skeleton lines={3} />
            ) : (
                <ul className="insights-list">
                    {insights.map((insight, i) => (
                        <li key={i} className={`insight severity-${insight.severity}`}>
                            <span className="insight-icon">{insight.icon}</span>
                            <span className="insight-text">{insight.message}</span>
                            <button className="insight-action">{insight.action}</button>
                        </li>
                    ))}
                </ul>
            )}
        </div>
    );
}
```

---

## 5. Command Palette Pattern

Quick-access command palette (like VS Code Command Palette):

```javascript
// Command palette for LLM-powered actions
function CommandPalette({ isOpen, onClose }) {
    const [query, setQuery] = useState('');
    const [results, setResults] = useState([]);
    const [selectedIndex, setSelectedIndex] = useState(0);

    useEffect(() => {
        if (!query) {
            setResults(getRecentCommands());
            return;
        }

        const search = async () => {
            const res = await fetch(`/api/commands/search?q=${encodeURIComponent(query)}`);
            const data = await res.json();
            setResults(data.results);
            setSelectedIndex(0);
        };

        debounce(search, 300)();
    }, [query]);

    const executeCommand = (command) => {
        onClose();
        command.execute();
    };

    if (!isOpen) return null;

    return (
        <div className="command-palette-overlay" onClick={onClose}>
            <div className="command-palette" onClick={e => e.stopPropagation()}>
                <input
                    autoFocus
                    value={query}
                    onChange={e => setQuery(e.target.value)}
                    placeholder="Type a command or search..."
                />
                <ul className="command-list">
                    {results.map((cmd, i) => (
                        <li
                            key={cmd.id}
                            className={i === selectedIndex ? 'selected' : ''}
                            onClick={() => executeCommand(cmd)}
                        >
                            <span className="cmd-icon">{cmd.icon}</span>
                            <span className="cmd-label">{cmd.label}</span>
                            <span className="cmd-shortcut">{cmd.shortcut}</span>
                        </li>
                    ))}
                </ul>
            </div>
        </div>
    );
}
```

---

## 6. Multi-Modal Interface

Supporting text, images, and file uploads:

```javascript
function MultimodalChat() {
    const [messages, setMessages] = useState([]);
    const [attachments, setAttachments] = useState([]);

    const handleFileUpload = async (files) => {
        const uploaded = await Promise.all(
            files.map(async (file) => {
                const formData = new FormData();
                formData.append('file', file);

                const res = await fetch('/api/upload', {
                    method: 'POST',
                    body: formData
                });
                return res.json();
            })
        );

        setAttachments(prev => [...prev, ...uploaded]);
    };

    return (
        <div className="multimodal-chat">
            {/* File preview area */}
            {attachments.length > 0 && (
                <div className="attachments-preview">
                    {attachments.map((att, i) => (
                        <div key={i} className="attachment">
                            {att.type.startsWith('image/') ? (
                                <img src={att.url} alt={att.name} />
                            ) : (
                                <FileIcon name={att.name} />
                            )}
                            <button onClick={() => removeAttachment(i)}>×</button>
                        </div>
                    ))}
                </div>
            )}

            {/* Message area */}
            <div className="messages">
                {messages.map((m, i) => (
                    <Message key={i} {...m} />
                ))}
            </div>

            {/* Input area */}
            <div className="input-area">
                <input
                    type="file"
                    multiple
                    onChange={e => handleFileUpload(Array.from(e.target.files))}
                    accept="image/*,.pdf,.txt,.md"
                />
                <textarea placeholder="Ask about these files..." />
                <button>Send</button>
            </div>
        </div>
    );
}
```

---

## Exercises

### Exercise 1: Chat UX

Design a chat interface for a Kubernetes incident response tool. What special features would it need compared to a general chatbot?

### Exercise 2: Progressive Disclosure

Design the information hierarchy for an LLM-powered log analyzer. What does the basic view show? What does the advanced view add?

### Exercise 3: Multi-Modal UX

A user uploads a Kubernetes manifest YAML and asks "Is this configured correctly?" How do you display the analysis results?

---

## Next Step

Continue to [multimodal-llm-apps.md](./multimodal-llm-apps.md) — building applications that see, hear, and understand beyond text.

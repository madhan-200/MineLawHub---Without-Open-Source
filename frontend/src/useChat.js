import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { ACTIVE, HISTORY, parseHistory, read, store, updateHistory } from './history'
import { getLaw, request } from './api'

function newId() {
  return Date.now().toString(36) + Math.random().toString(36).slice(2, 8)
}

export default function useChat() {
  const navigate = useNavigate()
  const [history, setHistory] = useState(() => parseHistory(read(HISTORY, '[]')))
  const [id, setId] = useState(() => read(ACTIVE, '') || newId())
  const active = history.find(h => h.id === id)
  const [scope, setScope] = useState(() => getLaw(active?.lawId)?.id || '')
  const [language, setLanguage] = useState(() => read('mlh-language', ''))
  useEffect(() => { store('mlh-language', language) }, [language])
  const [saved, setSaved] = useState(true)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const pending = useRef(null)
  // Keep an unsent question in memory when a reader follows a citation.
  const draft = useRef('')

  useEffect(() => { setSaved(store(HISTORY, JSON.stringify(history))) }, [history])
  useEffect(() => { store(ACTIVE, id) }, [id])

  function cancel() {
    pending.current?.abort()
    pending.current = null
    setLoading(false)
  }

  function open(thread, lawId = '') {
    cancel()
    setError('')
    if (thread?.id !== id) draft.current = ''
    setId(thread?.id || newId())
    setScope(getLaw(thread?.lawId)?.id || lawId)
    navigate('/chat')
  }

  function remove(threadId) {
    setHistory(prev => threadId ? prev.filter(h => h.id !== threadId) : [])
    if (!threadId || id === threadId) {
      cancel()
      setError('')
      draft.current = ''
      setId(newId())
      setScope('')
    }
  }

  async function send(text, { fresh = false, lawId = scope, answerLanguage, retry = false, replace = false } = {}) {
    const query = text.trim()
    if (!query || query.length > 600 || (pending.current && !fresh)) return
    if (fresh) {
      cancel()
      draft.current = ''
    }
    const controller = new AbortController()
    pending.current = controller
    const key = fresh ? newId() : id
    const earlier = fresh ? [] : active?.messages || []
    // Scope a follow-up to one answer only. Never send conversation text.
    const previous = earlier.at(retry ? -2 : -1)
    const context = previous?.scope === lawId ? previous.context : undefined
    const messages = retry ? earlier : [...earlier, { text: query, isUser: true, lawId }]
    const commit = rows => setHistory(prev => updateHistory(prev, key, rows, lawId))
    setId(key)
    setScope(lawId)
    setError('')
    setLoading(true)
    commit(messages)
    if (fresh) navigate('/chat', { replace })
    try {
      const data = await request('/chat', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, context, law_id: lawId || null, language: language || answerLanguage || null }),
        signal: AbortSignal.any([controller.signal, AbortSignal.timeout(75000)]),
      })
      if (pending.current !== controller) return
      if (typeof data.answer !== 'string') throw new Error('Invalid answer')
      commit([...messages, { text: data.answer, isUser: false, citations: data.citations,
        context: data.context, suggestions: data.suggestions, scope: lawId, statusLawId: data.status_law_id,
        intent: data.intent, cards: data.cards, language: data.language, choices: data.choices, extract: true }])
    } catch {
      if (pending.current === controller) setError('The research service didn’t respond. Check your connection and try again.')
    } finally {
      if (pending.current === controller) {
        pending.current = null
        setLoading(false)
      }
    }
  }

  return { id, draft, language, setLanguage, scope, setScope, history, messages: active?.messages || [], saved, loading,
    error, open, remove, send, cancel, ask: (query, lawId = '') => send(query, { fresh: true, lawId }) }
}

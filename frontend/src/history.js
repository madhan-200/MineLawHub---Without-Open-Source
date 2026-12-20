export const HISTORY = 'minelawhub_history'
export const ACTIVE = 'minelawhub_active'

export function read(key, fallback) {
  try { return localStorage.getItem(key) ?? fallback } catch { return fallback }
}

export function store(key, value) {
  try {
    localStorage.setItem(key, value)
    return true
  } catch { return false }
}

export function parseHistory(value) {
  try {
    const data = JSON.parse(value)
    if (!Array.isArray(data)) return []
    return data.filter(item =>
      typeof item?.id === 'string' && typeof item.title === 'string' &&
      Array.isArray(item.messages) && item.messages.every(m => typeof m?.text === 'string')
    ).slice(0, 20)
  } catch { return [] }
}

export function updateHistory(previous, id, messages, lawId) {
  const title = messages.find(m => m.isUser)?.text.slice(0, 70) || 'New chat'
  const thread = { id, title, timestamp: Date.now(), messages, lawId }
  return [thread, ...previous.filter(h => h.id !== id)].slice(0, 20)
}

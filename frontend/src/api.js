import { useEffect, useState } from 'react'
import laws from '../../data/laws.json'

export { laws }
export const getLaw = id => laws.find(law => law.id === id)
export const pdf = (id, page) => (getLaw(id)?.external ? getLaw(id).source : __API_URL__ + '/laws/' + id + '/pdf') + '#page=' + (page || 1)
export const prompts = [
  ['Working hours', 'What are the working hours for underground mine workers?'],
  ['Mine safety', 'What are the duties of a safety officer in coal mines?'],
  ['Mining leases', 'What does the MMDR Act say about mining lease royalties?'],
]
export async function request(path, options) {
  const response = await fetch(__API_URL__ + path, options)
  if (!response.ok || !response.headers.get('content-type')?.includes('application/json')) {
    throw new Error('Could not reach the MineLawHub API.')
  }
  return response.json()
}

export function useResource(path) {
  const [result, setResult] = useState({})
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    if (!path) return
    const controller = new AbortController()
    const { signal } = controller
    setResult({ path })
    request(path, { signal: AbortSignal.any([signal, AbortSignal.timeout(45000)]) })
      .then(data => { if (!signal.aborted) setResult({ path, data }) })
      .catch(() => { if (!signal.aborted) setResult({ path, error: true }) })
    return () => controller.abort()
  }, [path, attempt])
  return { ...(path === result.path && result), retry: () => setAttempt(a => a + 1) }
}

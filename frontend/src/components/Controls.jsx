import { useLayoutEffect, useRef, useState } from 'react'
import { ArrowRight, ArrowUp, ArrowUpRight, BookOpenText, Sparkles, Square } from 'lucide-react'
import { Link, useLocation } from 'react-router-dom'
import { laws } from '../api'

export function Composer({ onSend, busy, cancel, home = false, draft }) {
  const [text, setText] = useState(() => draft?.current || '')
  const field = useRef()
  useLayoutEffect(() => {
    if (draft) draft.current = text
    const box = field.current
    box.style.height = 'auto'
    box.style.height = Math.min(box.scrollHeight, 114) + 'px'
  }, [text, draft])
  function submit(event) {
    event.preventDefault()
    if (busy || !text.trim()) return field.current.focus()
    onSend(text.trim())
    setText('')
    if (draft) draft.current = ''
  }
  return (
    <form className={'composer' + (home ? ' hero-form' : '')} onSubmit={submit}>
      {home && <Sparkles size={22} aria-hidden="true" />}
      <textarea ref={field} rows="1" aria-label="Ask a mining law question"
        placeholder={home ? 'Ask about mining law…' : 'Ask about a law, section or topic…'}
        maxLength={600} value={text}
        onChange={e => setText(e.target.value)}
        onKeyDown={e => {
          if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) submit(e)
        }} />
      {text.length > 500 && <small>{600 - text.length}</small>}
      {busy ? <button type="button" className="primary send" aria-label="Stop response" onClick={cancel}><Square size={16}/></button>
        : <button className="primary send" aria-label="Ask AI" type="submit" disabled={!home && !text.trim()}>
          {home ? <>Ask AI <ArrowRight size={18}/></> : <ArrowUp size={21}/>}
        </button>}
    </form>
  )
}

export function Illustration({ law }) {
  const n = law.icon ?? laws.indexOf(law)
  return <span aria-hidden="true" className="illustration"
    style={{ backgroundPosition: (n % 3) * 50 + '% ' + Math.floor(n / 3) * 100 + '%' }}/>
}

export function Card({ law }) {
  const { pathname, search } = useLocation()
  return <Link state={pathname === '/laws' ? { librarySearch: search } : null} className={'law-card ' + law.id} to={'/laws/' + law.id} aria-label={law.name}>
    <div className="tag"><span className="status-dot"/>{law.status} <span>·</span> {law.year}</div>
    <h3>{law.short}</h3>
    <p>{law.summary}</p>
    <span className="read-link">Explore <ArrowUpRight size={16}/></span>
    <Illustration law={law} />
  </Link>
}

export function OfficialLinks() {
  return <span className="official">
    <a href="https://www.dgms.gov.in/" target="_blank" rel="noreferrer">DGMS <ArrowUpRight size={14}/></a>
    <a href="https://mines.gov.in/acts-policies" target="_blank" rel="noreferrer">Ministry of Mines <ArrowUpRight size={14}/></a>
  </span>
}

export function Notice() {
  return <aside className="notice"><BookOpenText size={20}/>
    <div>Research editions only. Check later notifications and exceptions. <Link to="/about#sources">Source register</Link></div>
    <OfficialLinks/>
  </aside>
}

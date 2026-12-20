import { useEffect, useRef, useState } from 'react'
import { Link, NavLink, Routes, Route, useLocation, Navigate } from 'react-router-dom'
import { BookOpen, History, House, Info, Moon, Plus, Sparkles, Sun, Trash2, X, MessageSquare } from 'lucide-react'
import HomePage from './pages/HomePage'
import ChatPage from './pages/ChatPage'
import { LawsPage, LawPage } from './pages/LawsPage'
import AboutPage from './pages/AboutPage'
import useChat from './useChat'
import { read, store } from './history'

const pages = [
  ['/', 'Home', House],
  ['/chat', 'AI assistant', Sparkles],
  ['/laws', 'Law library', BookOpen],
  ['/about', 'About', Info],
]

function Navigation() {
  return <nav className="main-nav" aria-label="Main">
    {pages.map(([path, label, Icon]) =>
      <NavLink to={path} end={path === '/'} key={path} onClick={event => {
        if (event.currentTarget.getAttribute('aria-current') && window.location.pathname === path) {
          window.scrollTo(0, 0)
        }
      }}>
        <Icon size={18} aria-hidden="true"/><span>{label}</span>
      </NavLink>
    )}
  </nav>
}

function HistoryPanel({ chat, close }) {
  const dialog = useRef()
  const [confirm, setConfirm] = useState(false)
  useEffect(() => { dialog.current.showModal() }, [])
  return <dialog ref={dialog} aria-label="Chat history" onClose={close}
    onClick={e => { if (e.target === dialog.current) close() }}>
    <div className="drawer">
      <div className="row"><h2>Chat history</h2><button className="icon" aria-label="Close history" onClick={close}><X/></button></div>
      <button className="primary" onClick={() => { chat.open(); close() }}><Plus size={18}/>New chat</button>
      <div className="threads">
        {!chat.history.length && <p>Your recent conversations will appear here on this device.</p>}
        {chat.history.map(h => <div key={h.id} className={'thread' + (chat.id === h.id ? ' current' : '')}>
          <button aria-current={chat.id === h.id ? "true" : undefined} onClick={() => { chat.open(h); close() }}>
            <MessageSquare size={17}/><span>{h.title}
              {Number.isFinite(h.timestamp) && <small>{new Date(h.timestamp).toLocaleDateString(undefined, {day:'numeric',month:'short',year:'numeric'})}</small>}
            </span>
          </button>
          <button className="icon" aria-label={'Delete ' + h.title} onClick={() => chat.remove(h.id)}><Trash2 size={16}/></button>
        </div>)}
      </div>
      {chat.history.length > 0 && (confirm ? <div>
        <p>Delete all conversations from this device?</p>
        <div className="row"><button onClick={() => setConfirm(false)}>Cancel</button>
          <button className="danger" onClick={() => { chat.remove(); setConfirm(false) }}>Delete all</button></div>
      </div> : <button className="danger" onClick={() => setConfirm(true)}><Trash2 size={17}/>Clear history</button>)}
    </div>
  </dialog>
}

export default function App() {
  const chat = useChat()
  const location = useLocation()
  const [dark, setDark] = useState(() => read('minelawhub_theme', 'light') === 'dark')
  const main = useRef()
  const [history, setHistory] = useState(false)
  useEffect(() => {
    const mode = dark ? 'dark' : 'light'
    document.documentElement.dataset.theme = mode
    store('minelawhub_theme', mode)
  }, [dark])
  useEffect(() => {
    if (location.hash === '#sources') document.getElementById('sources')?.scrollIntoView()
    else {
      window.scrollTo(0, 0)
      main.current.focus({ preventScroll: true })
    }
    setHistory(false)
    const current = pages.find(([path]) => path === '/' ? location.pathname === path : location.pathname.startsWith(path))
    document.title = 'MineLawHub · ' + (current?.[1] || 'Research')
  }, [location.pathname, location.hash])

  return <>
    <a className="skip" href="#content">Skip to content</a>
    <header className="site-header">
      <div className="wrap topbar">
        <Link className="brand" to="/"><img src="/mark.svg" width="43" height="39" alt=""/>MineLawHub</Link>
        <Navigation/>
        <div className="tools">
          <button className="history" aria-label="Chat history" onClick={() => setHistory(true)}>
            <History size={19}/><span>History</span>
          </button>
          <button className="icon theme" aria-label={dark ? 'Use light mode' : 'Use dark mode'} onClick={() => setDark(!dark)}>
            {dark ? <Sun size={20}/> : <Moon size={20}/>}
          </button>
        </div>
      </div>
    </header>
    {history && <HistoryPanel chat={chat} close={() => setHistory(false)}/>}
    <main id="content" ref={main} tabIndex={-1}>
      <Routes>
        <Route path="/" element={<HomePage ask={chat.ask}/>}/>
        <Route path="/chat" element={<ChatPage chat={chat}/>}/>
        <Route path="/laws" element={<LawsPage/>}/>
        <Route path="/laws/:lawId" element={<LawPage key={location.pathname} chat={chat}/>}/>
        <Route path="/about" element={<AboutPage/>}/>
        <Route path="*" element={<Navigate to="/" replace/>}/>
      </Routes>
    </main>
  </>
}

import { useEffect, useRef, useState } from 'react'
import { Link, NavLink, Routes, Route, useLocation, Navigate } from 'react-router-dom'
import { History, Menu, Moon, Plus, Sun, Trash2, X, MessageSquare } from 'lucide-react'
import HomePage from './pages/HomePage'
import ChatPage from './pages/ChatPage'
import { LawsPage, LawPage } from './pages/LawsPage'
import AboutPage from './pages/AboutPage'
import useChat from './useChat'
import { read, store } from './history'

const pages = [['/', 'Home'], ['/chat', 'AI assistant'], ['/laws', 'Law library'], ['/about', 'About']]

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
          <button onClick={() => { chat.open(h); close() }}>
            <MessageSquare size={17}/><span>{h.title}</span>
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
  const [menu, setMenu] = useState(false)
  const [history, setHistory] = useState(false)
  useEffect(() => {
    const mode = dark ? 'dark' : 'light'
    document.documentElement.dataset.theme = mode
    store('minelawhub_theme', mode)
  }, [dark])
  useEffect(() => {
    if (location.hash === '#sources') document.getElementById('sources')?.scrollIntoView()
    else window.scrollTo(0, 0)
    setMenu(false)
    setHistory(false)
    const current = pages.find(([path]) => path === '/' ? location.pathname === path : location.pathname.startsWith(path))
    document.title = 'MineLawHub · ' + (current?.[1] || 'Research')
  }, [location.pathname, location.hash])

  return <>
    <header>
      <div className="wrap topbar">
        <Link className="brand" to="/" onClick={() => setMenu(false)}><img src="/mark.svg" width="43" height="39" alt=""/>MineLawHub</Link>
        <nav className={menu ? 'expanded' : ''} id="navigation" aria-label="Main">
          {pages.map(([path, label]) => <NavLink to={path} key={path} onClick={() => setMenu(false)}>{label}</NavLink>)}
        </nav>
        <div className="tools">
          <button className="history" aria-label="Chat history" onClick={() => { setMenu(false); setHistory(true) }}>
            <History size={19}/><span>History</span>
          </button>
          <button className="icon theme" aria-label={dark ? 'Use light mode' : 'Use dark mode'} onClick={() => setDark(!dark)}>
            {dark ? <Sun size={20}/> : <Moon size={20}/>}
          </button>
          <button className="icon mobile" aria-controls="navigation" aria-expanded={menu} aria-label="Toggle menu"
            onClick={() => setMenu(!menu)}>{menu ? <X/> : <Menu/>}</button>
        </div>
      </div>
    </header>
    {history && <HistoryPanel chat={chat} close={() => setHistory(false)}/>}
    <main>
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

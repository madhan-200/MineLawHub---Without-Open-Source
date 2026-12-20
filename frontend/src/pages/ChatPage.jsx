import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { ArrowUpRight, BookOpen, Check, Clock3, Copy, FileText, HardHat, Languages, Plus, RotateCcw, ScrollText, Sparkles } from 'lucide-react'
import { Link, useSearchParams } from 'react-router-dom'
import { Composer, OfficialLinks } from '../components/Controls'
import { getLaw, laws, pdf, prompts } from '../api'

import { Feedback, Research, StatusLinks } from '../components/Research'

const LegacyMarkdown = lazy(() => import('../components/LegacyMarkdown'))

const starters = [['Law overview', 'What is the Mines Act, 1952?'], ...prompts]
const starterIcons = [BookOpen, Clock3, HardHat, ScrollText]

function Message({ message, chat }) {
  const [copy, setCopy] = useState('')
  if (message.isUser) return <div className="question">{message.text}
    {message.lawId && <small>{getLaw(message.lawId)?.short}</small>}</div>
  const sources = Array.isArray(message.citations) ? message.citations.filter(c => getLaw(c?.law_id)) : []
  const [label, ...passage] = message.text.split('\n\n')
  async function copyAnswer() {
    try {
      await navigator.clipboard.writeText(message.text)
      setCopy('Copied')
    } catch { setCopy('Select text to copy') }
    setTimeout(() => setCopy(''), 2200)
  }
  return <article className="reply">
    <div className="byline"><img width="29" height="26" src="/mark.svg" alt=""/>MineLawHub</div>
    {message.cards?.length ? <Research message={message} sources={sources}/> : sources.length ? <>
      <h3>{label}</h3>
      <span className="edition">{getLaw(sources[0].law_id).edition || 'Extract from the archived edition'}</span>
      <blockquote className="extracted">{passage.join('\n\n').replace(/ (\(\d+\) )/g, '\n$1')}</blockquote>
      <div className="source-label">{sources.length === 1 ? 'Source' : 'Source and related provisions'}</div>
      {sources.map(c => <div className="citation" key={c.law_id + c.number}>
        <Link to={'/laws/' + c.law_id + '?section=' + c.number}>
          <FileText size={17}/>{getLaw(c.law_id).short} · {c.section}
        </Link>
        <a href={pdf(c.law_id, c.page)} target="_blank" rel="noreferrer">PDF p. {c.page}<ArrowUpRight size={15}/></a>
      </div>)}
    </> : message.extract ? <p>{message.text}</p> :
      <Suspense fallback={<p>{message.text}</p>}><LegacyMarkdown text={message.text}/></Suspense>}
    {message.choices?.length > 0 && <div className="examples choose-law">{message.choices.map(c =>
      <button key={c.law_id} onClick={() => chat.send(c.section, { lawId: c.law_id })} disabled={chat.loading}>
        {getLaw(c.law_id).short} · {c.title} ({c.status})<ArrowUpRight size={16}/>
      </button>)}</div>}
    {message.suggestions?.length > 0 && <div className="examples choose-law">
      {message.suggestions.map(getLaw).filter(Boolean).map(law =>
        <button key={law.id} onClick={() => chat.send(law.name, { lawId: '', answerLanguage: message.language })} disabled={chat.loading}>
          {law.short}, {law.year} · {law.summary}<ArrowUpRight size={16}/>
        </button>)}
    </div>}
    {message.statusLawId === 'mines-act' && <StatusLinks/>}
    {message.intent === 'current_law' && <><OfficialLinks/><Link className="register-link" to="/about#sources">Check the source register and pending circulars →</Link></>}
    <div className="response-tools">
    <button className="text-button copy" onClick={copyAnswer}>
      {copy === 'Copied' ? <Check size={15}/> : <Copy size={15}/>}{copy || 'Copy answer'}
    </button>
    {message.language && <Feedback message={message}/>}
    </div>
  </article>
}

export default function ChatPage({ chat }) {
  const [params] = useSearchParams()
  const list = useRef()
  const last = chat.messages.at(-1)
  const selected = getLaw(chat.scope)

  useEffect(() => {
    const query = params.get('q')?.trim()
    if (query && query.length <= 600) chat.send(query, { fresh: true, lawId: '', replace: true })
  }, [params.get('q')])
  useEffect(() => {
    const scroller = list.current
    if (!chat.messages.length) return
    const reply = scroller.querySelector('article:last-of-type')
    scroller.scrollTop = !last?.isUser && reply ? reply.offsetTop - 88 : scroller.scrollHeight
  }, [chat.id, chat.messages.length, chat.loading])

  return <section className="chat">
    <div className="chat-bar narrow">
      <label className="chat-filter"><BookOpen size={16} aria-hidden="true"/>
        <select aria-label="Search in" disabled={chat.loading} value={chat.scope} onChange={e => chat.setScope(e.target.value)}>
          <option value="">All documents</option>
          {laws.map(l => <option key={l.id} value={l.id}>{l.short}, {l.year}</option>)}
        </select>
      </label>
      <label className="chat-filter"><Languages size={17} aria-hidden="true"/>
        <select aria-label="Answer language" value={chat.language} onChange={e => chat.setLanguage(e.target.value)}>
          <option value="">Auto language</option><option value="en">English</option>
          <option value="ta">தமிழ்</option><option value="hi">हिन्दी</option><option value="ta-Latn">Tanglish</option>
        </select>
      </label>
      <button className="outline" aria-label="New chat" onClick={() => chat.open()}><Plus size={17}/><span>New chat</span></button>
    </div>
    <div className="chat-body" ref={list}>
      <div className="narrow" aria-live="polite">
        {!chat.messages.length && <div className="empty-chat">
          <span className="assistant-emblem"><Sparkles size={27}/></span>
          <h1>What would you like to know?</h1>
          <p>{selected ? selected.name : 'Ask about a law, section or topic in English, தமிழ், हिन्दी or Tanglish.'}</p>
          <div className={selected ? "examples" : "examples starters"}>
            {selected ? selected.topics.slice(0, 3).map(number => {
              const name = ({ Act: 'Section', Rules: 'Rule', Regulations: 'Regulation' })[selected.type] + ' ' + number
              return <button key={number} onClick={() => chat.send(name)}>{name}<ArrowUpRight size={17}/></button>
            }) : starters.map(([title, query], index) => {
              const Icon = starterIcons[index]
              return <button key={title} onClick={() => chat.send(query)}>
                <span className="starter-title"><Icon size={18}/>{title}<ArrowUpRight size={16}/></span>
                <span>{query}</span>
              </button>
            })}
          </div>
        </div>}
        {chat.messages.map((message, i) => <Message key={chat.id + '-' + i} message={message} chat={chat}/>)}
        {chat.loading && <p className="progress"><Sparkles size={19}/>Searching the library…</p>}
        {!chat.loading && last?.isUser && <div className="retry">
          <span>{chat.error || 'Response stopped.'}</span>
          <button className="outline" onClick={() => chat.send(last.text, { retry: true, lawId: last.lawId || '' })}>
            <RotateCcw size={15}/>Retry
          </button>
        </div>}
      </div>
    </div>
    <div className="narrow input-area">
      {!chat.saved && <p role="alert">Unable to save this conversation in this browser.</p>}
      <Composer key={chat.id} draft={chat.draft} onSend={chat.send} busy={chat.loading} cancel={chat.cancel}/>
      <small>Research only. Verify the PDF and current law. <Link to="/about">How answers work</Link></small>
    </div>
  </section>
}

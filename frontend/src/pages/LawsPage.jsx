import { useEffect, useRef, useState } from 'react'
import { Link, Navigate, useParams, useSearchParams } from 'react-router-dom'
import { ArrowLeft, ArrowUpRight, ChevronDown, FileText, Search, Sparkles } from 'lucide-react'
import { Card, Illustration, Notice } from '../components/Controls'
import { laws, getLaw, pdf, useResource } from '../api'

import { Edition } from '../components/Research'

function SearchBox({ value, set, placeholder }) {
  return <label className="search"><Search size={19}/><input type="search" aria-label={placeholder}
    placeholder={placeholder} value={value} onChange={e => set(e.target.value)}/></label>
}

export function LawsPage() {
  const [params, setParams] = useSearchParams()
  const filter = params.get('type') || 'All'
  const query = params.get('q') || ''
  function change(key, value) {
    const next = new URLSearchParams(params)
    if (value) next.set(key, value)
    else next.delete(key)
    setParams(next, { replace: true })
  }
  const status = params.get('status') || ''
  const visible = laws.filter(l => (!status || l.status === status) && (filter === 'All' || l.type === filter) &&
    [l.short, l.name, l.summary, ...l.aliases].join(' ').toLowerCase().includes(query.trim().toLowerCase()))
  return <div className="wrap page">
    <div className="eyebrow"><i/> Reference collection</div>
    <h1>Law library</h1>
    <p className="lead">Browse notified laws, earlier editions and transitional regulations. Each edition has a separate status and source.</p>
    <div className="filters">
      <SearchBox placeholder="Search by law, year or topic" value={query} set={value => change('q', value)}/>
      <div className="tabs">{['All', 'Act', 'Rules', 'Regulations'].map(type =>
        <button key={type} aria-pressed={filter === type} onClick={() => change('type', type)}>
          {type === 'Act' ? 'Acts' : type}
        </button>)}</div>
    </div>
    <div className="topics status-tabs">
      {['','Notified','Amended','Transitional','Repealed','Superseded'].map(value =>
        <button className="outline" key={value} aria-pressed={value === status} onClick={() => change('status', value)}>{value || 'All statuses'}</button>)}
    </div>
    {visible.length > 0 ? <div className="cards">{visible.map(law => <Card key={law.id} law={law}/>)}</div>
      : <div className="no-match"><p>No matching laws.</p><button className="outline" onClick={() => setParams({})}>Reset filters</button></div>}
    <Notice/>
  </div>
}

export function LawPage({ chat }) {
  const { lawId } = useParams()
  const law = getLaw(lawId)
  const [params, setParams] = useSearchParams()
  const [query, setQuery] = useState('')
  const selected = params.get('section')
  const focus = useRef()
  const { data, error, retry } = useResource(law && '/laws/' + law.id + '/provisions')
  useEffect(() => {
    if (selected && data) focus.current?.scrollIntoView({ block: 'start' })
  }, [selected, data])
  if (!law) return <Navigate to="/laws" replace/>
  const filtered = data?.filter(p => {
    const term = query.trim().toLowerCase()
    if (/^\d+[a-z]?$/.test(term)) return p.number.toLowerCase() === term
    return (p.section + ' ' + p.title + ' ' + p.text).toLowerCase().includes(term)
  })
  return <div className="wrap page reader">
    <Link to="/laws" className="text-button"><ArrowLeft size={17}/>Law library</Link>
    <section className={'law-head ' + law.id}>
      <Illustration law={law}/>
      <div className="tag">{law.type} · {law.year}</div>
      <h1>{law.name}</h1>
      <p>{law.summary}</p>
      <div className="actions">
        <button className="primary" onClick={() => chat.open(null, law.id)}><Sparkles size={17}/>Ask about this law</button>
        <a className="outline" href={pdf(law.id)} target="_blank" rel="noreferrer"><FileText size={17}/>Open PDF<ArrowUpRight size={15}/></a>
      </div>
    </section>
    <Edition law={law}/>
    <Notice/>
    <div className="reader-top">
      <h2>Provisions {data && <small>({filtered.length})</small>}</h2>
      <SearchBox value={query} set={setQuery} placeholder="Find by number or keyword"/>
    </div>
    {error ? <div role="alert"><p>Couldn’t load the document.</p><button onClick={retry} className="outline">Try again</button></div>
      : !data ? <p role="status">Loading provisions…</p>
      : <>
        {!query && <div className="topics">
          {data.filter(p => law.topics.includes(p.number)).map(p =>
            <button className="outline" key={p.number} onClick={() => setParams({ section: p.number })}>{p.section}</button>)}
        </div>}
        {!filtered.length && <p>No matching provisions. Try another keyword or check the full PDF.</p>}
        {filtered.map(p => {
          const open = selected === p.number
          return <article key={p.number} className="provision" ref={open ? focus : undefined}>
            <button className="provision-title" aria-expanded={open}
              onClick={() => setParams(open ? {} : { section: p.number }, { replace: true })}>
              <span>{p.section}</span>{p.title}<ChevronDown size={18}/>
            </button>
            {open && <div className="provision-text">
              <small>{law.status} · {law.short} · Checked {law.checked}</small>
              <p className="extracted">{p.text.replace(/ (\(\d+\) )/g, '\n$1')}</p>
              <div className="actions">
                <a className="text-button" href={pdf(law.id, p.page)} target="_blank" rel="noreferrer">PDF page {p.page}<ArrowUpRight size={16}/></a>
                <button className="text-button" onClick={() => chat.ask('What does ' + p.section + ' say?', law.id)}><Sparkles size={16}/>Ask about {p.section}</button>
              </div>
            </div>}
          </article>
        })}
      </>}
  </div>
}

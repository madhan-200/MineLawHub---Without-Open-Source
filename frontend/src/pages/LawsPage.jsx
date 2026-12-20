import { useEffect, useRef, useState } from 'react'
import { Link, Navigate, useLocation, useParams, useSearchParams } from 'react-router-dom'
import { ArrowUpRight, ChevronDown, ChevronRight, FileText, House, Search, SlidersHorizontal, Sparkles } from 'lucide-react'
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
  return <div className="wrap page library">
    <div className="eyebrow"><i/> {laws.length} research editions</div>
    <h1>Law library</h1>
    <p className="lead">Find an Act, rule or regulation. Check its status and read the original source.</p>
    <div className="library-tools">
      <div className="filters">
        <SearchBox placeholder="Search by law, year or topic" value={query} set={value => change('q', value)}/>
        <label className="status-select"><SlidersHorizontal size={16} aria-hidden="true"/>
          <select aria-label="Edition status" value={status} onChange={e => change('status', e.target.value)}>
            {['','Notified','Amended','Transitional','Repealed','Superseded'].map(value =>
              <option key={value} value={value}>{value || 'All statuses'}</option>)}
          </select>
        </label>
      </div>
      <div className="filter-row">
        <div className="tabs" role="group" aria-label="Document type">
          {['All', 'Act', 'Rules', 'Regulations'].map(type =>
            <button key={type} aria-pressed={filter === type} onClick={() => change('type', type === 'All' ? '' : type)}>
              {type === 'Act' ? 'Acts' : type}
            </button>)}
        </div>
        <span role="status">{visible.length} of {laws.length} editions</span>
      </div>
    </div>
    {visible.length > 0 ? <div className="cards">{visible.map(law => <Card key={law.id} law={law}/>)}</div>
      : <div className="no-match"><p>No matching laws.</p><button className="outline" onClick={() => setParams({})}>Reset filters</button></div>}
    <Notice/>
  </div>
}

export function LawPage({ chat }) {
  const { lawId } = useParams()
  const { state } = useLocation()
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
  const current = data?.find(p => p.number === selected)
  function selectProvision(number, replace = false) {
    setParams(number ? { section: number } : {}, { replace, state })
  }
  const filtered = data?.filter(p => {
    const term = query.trim().toLowerCase()
    if (/^\d+[a-z]?$/.test(term)) return p.number.toLowerCase() === term
    return (p.section + ' ' + p.title + ' ' + p.text).toLowerCase().includes(term)
  })
  return <div className="wrap page reader">
    <nav className="breadcrumbs" aria-label="Breadcrumb">
      <Link to="/" aria-label="Home"><House size={16} aria-hidden="true"/></Link>
      <ChevronRight size={14} aria-hidden="true"/>
      <Link to={{ pathname: '/laws', search: state?.librarySearch || '' }}>Law library</Link>
      <ChevronRight size={14} aria-hidden="true"/>
      {current ? <>
        <Link className="crumb-name" to={'/laws/' + law.id} state={state} onClick={() => {
          setQuery('')
          window.scrollTo(0, 0)
        }}>{law.short}</Link>
        <ChevronRight size={14} aria-hidden="true"/>
        <span aria-current="page">{current.section}</span>
      </> : <span className="crumb-name" aria-current="page">{law.short}</span>}
    </nav>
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
            <button className="outline" key={p.number} onClick={() => selectProvision(p.number)}>{p.section}</button>)}
        </div>}
        {!filtered.length && <p>No matching provisions. Try another keyword or check the full PDF.</p>}
        {filtered.map(p => {
          const open = selected === p.number
          return <article key={p.number} className="provision" ref={open ? focus : undefined}>
            <button className="provision-title" aria-expanded={open}
              onClick={() => selectProvision(open ? null : p.number, true)}>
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

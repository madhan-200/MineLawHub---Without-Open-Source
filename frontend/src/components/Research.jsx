import { useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowUpRight, FileText, ThumbsUp, Flag } from 'lucide-react'
import { getLaw, pdf, request } from '../api'

function Citation({ c }) {
  return <div className="citation">
    <Link to={'/laws/' + c.law_id + '?section=' + c.number}>
      <FileText size={16}/>{getLaw(c.law_id).short} · {c.section}
    </Link>
    <a href={pdf(c.law_id, c.page)} target="_blank" rel="noreferrer">PDF p. {c.page}<ArrowUpRight size={15}/></a>
  </div>
}

export function Edition({ law }) {
  const old = ['Repealed', 'Superseded'].includes(law.status)
  return <div className={'edition-note' + (old ? ' historic' : '')}>
    <strong>{law.status}</strong> · {law.effective_until ? 'Until ' + law.effective_until : law.effective_from ? 'From ' + law.effective_from : 'Commencement unconfirmed'}
    <div>{law.edition}</div>
    <a href={law.source} target="_blank" rel="noreferrer">{law.source_kind} ↗</a>
    {law.evidence !== law.source && <a href={law.evidence} target="_blank" rel="noreferrer">Status source ↗</a>}
    <span>Checked {law.checked}</span>
  </div>
}

export function StatusLinks() {
  return <span className="status-links">
    <Link to="/laws/osh?section=143">OSH Code · Section 143</Link>
    <a href={getLaw('mines-act').evidence} target="_blank" rel="noreferrer">DGMS · p. 4 ↗</a>
  </span>
}

export function Research({ message, sources }) {
  const labels = {
    en: ['Conditions', 'Read source excerpt', 'Related provisions'],
    ta: ['நிபந்தனைகள்', 'மூல உரை', 'தொடர்புடைய பிரிவுகள்'],
    hi: ['शर्तें', 'मूल अंश पढ़ें', 'संबंधित प्रावधान'],
    'ta-Latn': ['Nibanthanaigal', 'Original text paarunga', 'Thodarbudaiya provisions'],
  }[message.language] || ['Conditions','Read source excerpt','Related provisions']
  const related = sources.filter((_, i) => !message.cards.some(card => card.citation === i || card.points?.includes(i)))
  return <>
    {message.cards.map((card, index) => {
      const c = sources[card.citation]
      if (!c) return null
      const law = getLaw(c.law_id)
      const quote = <blockquote className="extracted" lang="en">{card.quote.replace(/ (\(\d+\) )/g, '\n$1')}</blockquote>
      return <section className="finding" key={index}>
        <h3>{card.title}</h3>
        {card.overview && <p className="plain" lang={message.language}>{card.summary}</p>}
        <div className={'edition-flag ' + law.status}>
          <b>{law.status}</b> · <span lang={message.language}>{card.warning}</span>
          {card.overview && law.id === 'mines-act' && <StatusLinks/>}
        </div>
        {card.overview && <ul className="overview-links" aria-label={labels[2]}>
          {card.points.map(i => {
            const item = sources[i]
            return item && <li key={i}>
              <Link to={'/laws/' + item.law_id + '?section=' + item.number}>
                <strong>{item.section}</strong><span>{item.title}</span>
              </Link>
            </li>
          })}
        </ul>}
        {card.summary ? <>
          {!card.overview && <p className="plain" lang={message.language}>{card.summary}</p>}
          {card.qualification && <p lang={message.language}><strong>{labels[0]}</strong> · {card.qualification}</p>}
          <details><summary>{labels[1]} · English</summary>{quote}</details>
        </> : <><p>{card.lead}</p>{quote}</>}
        <Citation c={c}/>
        <details className="source-info"><summary>Edition and dates · {law.year}</summary><Edition law={law}/></details>
      </section>
    })}
    {related.length > 0 && <details className="related"><summary>{labels[2]} ({related.length})</summary>
      {related.map(c => <Citation c={c} key={c.law_id + c.number}/>)}
    </details>}
  </>
}

export function Feedback({ message }) {
  const [state, setState] = useState('')
  const c = message.citations?.[0]
  async function submit(rating) {
    setState('sending')
    try {
      await request('/feedback', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ rating, language: message.language || 'en', law_id: c?.law_id, number: c?.number }) })
      setState(rating)
    } catch { setState('error') }
  }
  if (state === 'sending') return <small role="status">Sending…</small>
  if (state && !['flag','error'].includes(state)) {
    const title = 'Research feedback · ' + state + (c ? ' · ' + getLaw(c.law_id).short + ' ' + c.section : '')
    return <span role="status" className="reviewed">Feedback received.
      {state !== 'helpful' && <a href={'https://github.com/madhan-200/MineLawHub---Without-Open-Source/issues/new?title=' + encodeURIComponent(title)}
        target="_blank" rel="noreferrer">Add details on GitHub (public) ↗</a>}</span>
  }
  return <div className="feedback">
    {state === 'flag' ? <>
      <span>Send the issue type, language and reference only.</span>
      {['incorrect','outdated','unclear','incomplete','translation','missing'].map(reason => <button className="outline" key={reason} onClick={() => submit(reason)}>{reason}</button>)}
      <button onClick={() => setState('')}>Cancel</button>
    </> : <>
      <button className="text-button" title="Send rating, reference and language" onClick={() => submit('helpful')}><ThumbsUp size={15}/>Helpful</button>
      <button className="text-button" onClick={() => setState('flag')}><Flag size={15}/>Report issue</button>
      {state === 'error' && <small role="alert">Couldn’t send. Try again.</small>}
    </>}
  </div>
}

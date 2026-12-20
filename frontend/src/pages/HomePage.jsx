import { Link } from 'react-router-dom'
import { ArrowRight, Clock3, HardHat, ScrollText } from 'lucide-react'
import { Card, Composer, Notice } from '../components/Controls'
import { laws, prompts } from '../api'

const icons = [Clock3, HardHat, ScrollText]

export default function HomePage({ ask }) {
  return <>
    <section className="hero">
      <div className="wrap">
        <div className="hero-copy">
          <div className="eyebrow"><i/> AI research assistant</div>
          <h1>Indian mining law,<br/><em>made clear.</em></h1>
          <p>Search eight research editions in English, Tamil, Hindi or Tanglish. Check each provision against its source.</p>
          <Composer home onSend={ask}/>
          <div className="suggestions">
            <span>Try</span>
            {prompts.map(([name, text], i) => {
              const Icon = icons[i]
              return <button key={name} onClick={() => ask(text)}><Icon size={15}/>{name}</button>
            })}
          </div>
        </div>
      </div>
    </section>
    <section className="wrap featured">
      <div className="section-heading">
        <h2>Law library</h2>
        <Link to="/laws">View all laws <ArrowRight size={18}/></Link>
      </div>
      <div className="cards">{laws.filter(l => ['osh','central','coal'].includes(l.id)).reverse().map(law => <Card law={law} key={law.id}/>)}</div>
      <Notice/>
    </section>
  </>
}

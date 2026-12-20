import { Link } from 'react-router-dom'
import { ArrowRight } from 'lucide-react'
import { Notice } from '../components/Controls'
import { useResource, laws } from '../api'
import { Edition } from '../components/Research'
import registry from '../../../data/sources.json'

export default function AboutPage() {
  const { data, error, retry } = useResource('/stats')
  return <div className="wrap page about">
    <div className="eyebrow"><i/> About MineLawHub</div>
    <h1>How answers work</h1>
    <p className="lead">MineLawHub is a research library. Document dates apply to specific editions. Check later amendments and local applicability with the competent authority.</p>
    <div className="metrics">{error ? <button className="text-button" onClick={retry}>Service unavailable · Retry</button>
      : data ? <><strong>{data.mode === 'hybrid' ? 'Hybrid search' : 'Keyword search'}</strong>
        <span>{data.database.laws} documents</span><span>{data.database.total_documents} indexed provisions</span></>
        : 'Checking search service…'}</div>
    <h2>From question to source</h2>
    <ol>
      <li><strong>Find a provision.</strong> Ask in English, Tamil, Hindi or Tanglish, choose a document or enter an exact reference such as “MMDR Section 9”. Ask about a whole law without a section number. Short follow-ups can use the previous answer’s document, section and language. Name another law or start a new chat to change the subject.</li>
      <li><strong>Rank the results.</strong> Hybrid mode uses our custom BPE tokenizer, Transformer encoder and cross-encoder reranker alongside keyword and heading matches. Exact numbered references take priority. A classifier labels unmatched questions. Lightweight mode uses keywords alone.</li>
      <li><strong>Verify the answer.</strong> Common topics have written summaries in four languages. Other results show English extracts. Page links point to the start of the provision. The experimental decoder is kept separate from legal answers. Text extraction may introduce errors or miss provisions. Check the original for exceptions, footnotes and schedules.</li>
    </ol>
    <Notice/>
    <section id="sources"><h2>Source register</h2>
      <p>Last source check on {registry.checked}. A notified edition is a dated publication. Later amendments, commencement dates and exceptions can affect individual clauses. “Transitional” means a separate check is needed under OSH Code section 143(3).</p>
      <div className="official-directory">{Object.entries(registry.links).map(([name,url]) => <a href={url} target="_blank" rel="noreferrer" key={name}>{name} ↗</a>)}</div>
      <details className="register"><summary>Searchable editions ({laws.length})</summary>{laws.map(law => <div key={law.id}><h3><Link to={'/laws/'+law.id}>{law.name}</Link></h3><Edition law={law}/></div>)}</details>
      <details className="register"><summary>Awaiting review ({registry.pending.length})</summary>
        <p>These official links are for review only. They are excluded from chat and search. Proposals can change before notification.</p>
        <ol>{registry.pending.map(item => <li key={item.url}><a href={item.url} target="_blank" rel="noreferrer">{item.title} ↗</a></li>)}</ol>
      </details>
    </section>
    <h2>Privacy and history</h2>
    <p>The server receives your question, filter and language settings. For follow-ups it can also receive the previous document ID, section number, language and answer type. Earlier messages stay in this browser. The server runs the search models without third-party AI APIs. A local installation can work offline after setup. The last 20 conversations are saved in this browser. Use History to delete them. Feedback sends the rating, language and reference to the service logs. It excludes question and answer text. Detailed GitHub issues are optional and public.</p>
    <h2>Project team</h2>
    <p><strong>Madhankumar S</strong> · Backend, neural networks, search and system architecture</p>
    <p><strong>Jayatchana Aravind M</strong> · React frontend, data collection, law validation and testing</p>
    <Link className="primary" to="/chat">Open the assistant <ArrowRight size={18}/></Link>
  </div>
}

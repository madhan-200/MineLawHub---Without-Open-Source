import { Link } from 'react-router-dom'
import { ArrowRight } from 'lucide-react'
import { Notice } from '../components/Controls'
import { useResource } from '../api'

export default function AboutPage() {
  const { data, error, retry } = useResource('/stats')
  return <div className="wrap page about">
    <div className="eyebrow"><i/> About MineLawHub</div>
    <h1>How answers work</h1>
    <p className="lead">MineLawHub helps you find and read provisions from six archived Indian mining documents. It does not track amendments or provide legal advice.</p>
    <div className="metrics">{error ? <button className="text-button" onClick={retry}>Service unavailable · Retry</button>
      : data ? <><strong>{data.mode === 'hybrid' ? 'Hybrid search' : 'Keyword search'}</strong>
        <span>{data.database.laws} documents</span><span>{data.database.total_documents} indexed provisions</span></>
        : 'Checking search service…'}</div>
    <h2>From question to source</h2>
    <ol>
      <li><strong>Find a provision.</strong> Ask in English, choose a document or enter an exact reference such as “MMDR Section 9”. Each question is searched independently.</li>
      <li><strong>Rank the results.</strong> Hybrid mode uses our custom BPE tokenizer, Transformer encoder and cross-encoder reranker alongside keyword and heading matches. Exact numbered references take priority. A classifier labels unmatched questions. Lightweight mode uses keywords alone.</li>
      <li><strong>Verify the answer.</strong> The assistant quotes an extract, with links to the provision and its starting PDF page. The experimental decoder is kept separate from legal answers. Text extraction may introduce errors or miss provisions. Check the original for exceptions, footnotes and schedules.</li>
    </ol>
    <Notice/>
    <h2>Privacy and history</h2>
    <p>Questions go to the configured MineLawHub server. The search models run there without third-party AI APIs. A local installation can work offline after setup. The last 20 conversations are saved in this browser. Use History to delete them.</p>
    <h2>Project team</h2>
    <p><strong>Madhankumar S</strong> · Backend, neural networks, search and system architecture</p>
    <p><strong>Jayatchana Aravind M</strong> · React frontend, data collection, law validation and testing</p>
    <Link className="primary" to="/chat">Open the assistant <ArrowRight size={18}/></Link>
  </div>
}

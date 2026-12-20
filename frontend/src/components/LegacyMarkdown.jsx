import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

export default function LegacyMarkdown({ text }) {
  return <Markdown remarkPlugins={[remarkGfm]} disallowedElements={['img']}>{text}</Markdown>
}

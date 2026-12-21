// 轻量 Markdown → HTML，只覆盖问答回答与诊断报告里实际出现的写法：
// 标题、段落、有序/无序列表、引用块、表格、代码块、加粗、行内代码、分割线。
// 输入先整体转义再拼标签，因此内容里的原始 HTML 不会被执行。

const ESCAPE_MAP = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }

function escapeHtml(text) {
  return String(text === null || text === undefined ? '' : text)
    .replace(/[&<>"']/g, ch => ESCAPE_MAP[ch])
}

function renderInline(text) {
  return escapeHtml(text)
    .replace(/`([^`\n]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>')
}

function isTableSeparator(line) {
  return /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(line)
}

function splitRow(line) {
  return line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(cell => cell.trim())
}

export function mdToHtml(source) {
  const codeBlocks = []
  const text = String(source === null || source === undefined ? '' : source)
    .replace(/\r\n?/g, '\n')
    .replace(/```([^\n`]*)\n([\s\S]*?)```/g, (match, lang, code) => {
      codeBlocks.push(code.replace(/\n$/, ''))
      return '\n\n\u0000CODE' + (codeBlocks.length - 1) + '\u0000\n\n'
    })

  const lines = text.split('\n')
  const html = []
  let paragraph = []
  let listType = ''
  let quote = []
  let table = []

  const flushParagraph = () => {
    if (!paragraph.length) return
    html.push('<p>' + renderInline(paragraph.join('\n')).replace(/\n/g, '<br>') + '</p>')
    paragraph = []
  }
  const flushList = () => {
    if (!listType) return
    html.push('</' + listType + '>')
    listType = ''
  }
  const flushQuote = () => {
    if (!quote.length) return
    html.push('<blockquote>' + renderInline(quote.join('\n')).replace(/\n/g, '<br>') + '</blockquote>')
    quote = []
  }
  const flushTable = () => {
    if (!table.length) return
    const head = splitRow(table[0])
    const body = table.slice(1).map(splitRow)
    html.push('<div class="md-table-wrap"><table><thead><tr>' +
      head.map(cell => '<th>' + renderInline(cell) + '</th>').join('') +
      '</tr></thead><tbody>' +
      body.map(row => '<tr>' + row.map(cell => '<td>' + renderInline(cell) + '</td>').join('') + '</tr>').join('') +
      '</tbody></table></div>')
    table = []
  }
  const flushAll = () => {
    flushParagraph()
    flushList()
    flushQuote()
    flushTable()
  }

  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i]
    const trimmed = line.trim()

    const codeMatch = trimmed.match(/^\u0000CODE(\d+)\u0000$/)
    if (codeMatch) {
      flushAll()
      html.push('<pre class="md-pre"><code>' + escapeHtml(codeBlocks[Number(codeMatch[1])] || '') + '</code></pre>')
      continue
    }

    if (!trimmed) {
      flushAll()
      continue
    }

    if (/^#{1,6}\s+/.test(trimmed)) {
      flushAll()
      const level = Math.min(trimmed.match(/^#+/)[0].length, 6)
      html.push('<h' + level + '>' + renderInline(trimmed.replace(/^#{1,6}\s+/, '')) + '</h' + level + '>')
      continue
    }

    if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
      flushAll()
      html.push('<hr>')
      continue
    }

    // 表格：表头行 + 分隔行，其余 | 行都是数据行
    if (trimmed.startsWith('|') && isTableSeparator(lines[i + 1] || '')) {
      flushAll()
      table = [trimmed]
      i += 1
      while (i + 1 < lines.length && lines[i + 1].trim().startsWith('|')) {
        i += 1
        table.push(lines[i].trim())
      }
      flushTable()
      continue
    }

    if (/^>\s?/.test(trimmed)) {
      flushParagraph()
      flushList()
      quote.push(trimmed.replace(/^>\s?/, ''))
      continue
    }
    flushQuote()

    const ordered = trimmed.match(/^(\d+)[.)]\s+(.*)$/)
    const unordered = trimmed.match(/^[-*+]\s+(.*)$/)
    if (ordered || unordered) {
      flushParagraph()
      const type = ordered ? 'ol' : 'ul'
      if (listType !== type) {
        flushList()
        listType = type
        html.push('<' + type + '>')
      }
      html.push('<li>' + renderInline(ordered ? ordered[2] : unordered[1]) + '</li>')
      continue
    }
    flushList()

    paragraph.push(trimmed)
  }
  flushAll()
  return html.join('')
}

export default mdToHtml

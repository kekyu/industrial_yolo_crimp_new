<script setup>
import { onBeforeUnmount, onMounted, ref } from 'vue'
import { ElMessage } from 'element-plus'

const analyzing = ref(false)
const result = ref(null)        // {sample, image, measures, status, time_cost, error, outer, inner}
const errorMsg = ref('')
const imgsz = ref(640)
const origFile = ref(null)      // 原图 File, 编辑重测时随表单回传

// ---- 轮廓编辑状态 ----
const editing = ref(false)
const editOuter = ref(null)     // [[x,y],...] 图像像素坐标
const editInner = ref(null)
const lastGood = ref(null)      // 上次成功状态的快照, 重测失败时还原
const remeasuring = ref(false)
const imgDims = ref(null)       // 结果图原始尺寸 {w, h}(SVG viewBox)
const svgEl = ref(null)
const wrapEl = ref(null)
let drag = null                 // {poly: 'outer'|'inner', idx, moved} 拖顶点中
let panning = null              // {x, y, cx, cy} 平移中(按下空白处)
// 缩放/平移(仅作用于图片编辑区, 不影响页面其他元素)
const zoom = ref(1)
const pan = ref({ x: 0, y: 0 })
const MIN_ZOOM = 0.5
const MAX_ZOOM = 8
// 撤回栈: 每个手势提交前的 {outer, inner, result} 整包快照, 弹出即恢复, 零后端请求
const undoStack = ref([])
const UNDO_DEPTH = 50

const NAME_TEXT = { Ch: '压接高度 Ch', Cw: '可测压接宽度 Cw', αw: '支撑角 αw', La: '支撑间距 La', Bt: '基材厚度 Bt' }
const HIT_PX = 15    // 顶点命中半径(屏幕像素, 随缩放自适应)
const EDGE_TOL = 6   // 双击插点的边距容差(屏幕像素, 随缩放自适应)
const MIN_PTS = 3
const clone = p => p ? p.map(pt => [...pt]) : null

async function onFileChange(uploadFile) {
  const file = uploadFile.raw
  if (!file) return
  errorMsg.value = ''
  result.value = null
  analyzing.value = true
  origFile.value = file
  undoStack.value = []
  const form = new FormData()
  form.append('file', file)
  form.append('imgsz', String(imgsz.value))
  const ctrl = new AbortController()
  const timer = setTimeout(() => ctrl.abort(), 120000)   // spec: 请求超时 120s
  try {
    const res = await fetch('/api/analyze', { method: 'POST', body: form, signal: ctrl.signal })
    if (!res.ok) {
      if (res.status === 400) throw new Error('请上传 jpg/png/bmp 图片')
      if (res.status === 413) throw new Error('文件超过 20MB,请压缩后重试')
      if (res.status === 503) throw new Error('模型未就绪:models/best.onnx 不存在或加载失败')
      // 区分「后端真的报错(JSON {detail})」与「dev 代理连不上后端(非 JSON)」
      const ct = res.headers.get('content-type') || ''
      if (!ct.includes('json')) throw new Error('后端未启动,请双击 run_workbench.bat')
      const detail = await res.json().then(d => d && d.detail).catch(() => '')
      throw new Error(detail || ('后端错误(' + res.status + '),请查看后端窗口日志'))
    }
    const data = await res.json()
    result.value = data
    if (data.status === 'no_detection') {
      ElMessage.warning('未检出端子轮廓,可切换 imgsz=1024 重试')
    }
  } catch (e) {
    if (e.name === 'AbortError') {
      errorMsg.value = '检测超时(120s),请重试'
    } else if (e instanceof TypeError) {
      errorMsg.value = '后端未启动,请双击 run_workbench.bat'
    } else {
      errorMsg.value = e.message || '请求失败'
    }
    ElMessage.error(errorMsg.value)
  } finally {
    clearTimeout(timer)
    analyzing.value = false
  }
}

function fmtValue(m) {
  if (m.value === null || m.value === undefined) return 'N/A'
  return m.value + ' ' + m.unit
}

function exportCsv() {
  if (!result.value) return
  const m = Object.fromEntries(result.value.measures.map(x => [x.name, x]))
  const cal = result.value.calibration
  // 长度项只有在 BT 标定成功(单位 mm)时才进 mm 列, 否则留空, 避免 px 数字误入 mm 列
  const mmVal = name => (cal && m[name] && m[name].unit === 'mm' && m[name].value != null)
    ? m[name].value : ''
  const awVal = (m['αw'] && m['αw'].value != null) ? m['αw'].value : ''
  const rows = [
    ['sample', 'ch_mm', 'cw_mm', 'aw_deg', 'la_mm', 'bt_mm', 'bt_px', 'mm_per_pixel', 'status'],
    [result.value.sample, mmVal('Ch'), mmVal('Cw'), awVal, mmVal('La'), mmVal('Bt'),
     cal ? cal.bt_px : '', cal ? cal.mm_per_pixel : '',
     result.value.status === 'partial' ? 'ok_no_strands' : result.value.status]
  ]
  const csv = '\ufeff' + rows.map(r => r.join(',')).join('\r\n')
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = result.value.sample + '_measure.csv'
  a.click()
  URL.revokeObjectURL(a.href)
}

// ---- 轮廓编辑(拖点 / 双击插点 / 右键删点 / 撤回 / 缩放平移) ----

function toggleEdit() {
  if (editing.value) {
    editing.value = false
    // 复核某批次时(currentBatchId 已选, 比如从 AI 抽屉/批量复核调出的图),
    // 退出编辑自动把当前轮廓+数值写回该批次, 省得每次还要手动点"保存到批次"。
    // 没选批次(单张上传分析)时不自动存, 避免误存到错误批次。
    if (currentBatchId.value) saveToBatch()
    return
  }
  editOuter.value = clone(result.value.outer)
  editInner.value = clone(result.value.inner)
  lastGood.value = { outer: clone(editOuter.value), inner: clone(editInner.value) }
  undoStack.value = []
  zoomReset()
  loadImgDims()
  editing.value = true
}

function loadImgDims() {
  imgDims.value = null
  const img = new Image()
  img.onload = () => { imgDims.value = { w: img.naturalWidth, h: img.naturalHeight } }
  img.src = result.value.image
}

// 缩放(滚轮以鼠标位置为中心; 只作用于图片编辑区)
function zoomAt(cx, cy, newZoom) {
  newZoom = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, newZoom))
  const k = newZoom / zoom.value
  pan.value = { x: cx - (cx - pan.value.x) * k, y: cy - (cy - pan.value.y) * k }
  zoom.value = newZoom
}

function onWheel(e) {
  if (!imgDims.value) return
  const rect = wrapEl.value.getBoundingClientRect()
  const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15
  zoomAt(e.clientX - rect.left, e.clientY - rect.top, zoom.value * factor)
}

function zoomBy(d) {
  const rect = wrapEl.value.getBoundingClientRect()
  zoomAt(rect.width / 2, rect.height / 2, zoom.value * (d > 0 ? 1.25 : 1 / 1.25))
}

function zoomReset() {
  zoom.value = 1
  pan.value = { x: 0, y: 0 }
}

// 屏幕坐标 → 图像坐标(getScreenCTM 含 CSS transform, 任意缩放下命中都准)
function toImg(e) {
  const pt = svgEl.value.createSVGPoint()
  pt.x = e.clientX
  pt.y = e.clientY
  const p = pt.matrixTransform(svgEl.value.getScreenCTM().inverse())
  return [p.x, p.y]
}

function hitVertex(p) {
  const r = HIT_PX / Math.max(1, zoom.value)   // 屏幕上恒 ~15px, 高倍放大下更精准
  for (const [name, poly] of [['outer', editOuter.value], ['inner', editInner.value]]) {
    if (!poly) continue
    for (let i = 0; i < poly.length; i++) {
      if (Math.hypot(poly[i][0] - p[0], poly[i][1] - p[1]) <= r) return { poly: name, idx: i }
    }
  }
  return null
}

function onSvgPointerDown(e) {
  if (remeasuring.value || !imgDims.value) return
  const hit = hitVertex(toImg(e))
  e.preventDefault()
  svgEl.value.setPointerCapture(e.pointerId)
  if (hit) {
    drag = { poly: hit.poly, idx: hit.idx, moved: false }
  } else {
    panning = { x: pan.value.x, y: pan.value.y, cx: e.clientX, cy: e.clientY }
  }
}

function onSvgPointerMove(e) {
  if (!imgDims.value) return
  if (drag) {
    const p = toImg(e)
    p[0] = Math.min(Math.max(p[0], 0), imgDims.value.w)
    p[1] = Math.min(Math.max(p[1], 0), imgDims.value.h)
    const poly = drag.poly === 'outer' ? editOuter.value : editInner.value
    poly[drag.idx] = p
    drag.moved = true
  } else if (panning) {
    pan.value = { x: panning.x + (e.clientX - panning.cx), y: panning.y + (e.clientY - panning.cy) }
  }
}

function onSvgPointerUp() {
  if (drag) {
    const moved = drag.moved
    drag = null
    if (moved) commitEdit()
  }
  panning = null
}

function segHit(p, a, b) {
  const dx = b[0] - a[0]
  const dy = b[1] - a[1]
  const len2 = dx * dx + dy * dy
  let t = len2 ? ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2 : 0
  t = Math.max(0, Math.min(1, t))
  const q = [a[0] + t * dx, a[1] + t * dy]
  return { d: Math.hypot(p[0] - q[0], p[1] - q[1]), q }
}

function onSvgDblClick(e) {
  if (remeasuring.value || !imgDims.value) return
  const p = toImg(e)
  const tol = EDGE_TOL / Math.max(1, zoom.value)
  let best = null
  for (const poly of [editOuter.value, editInner.value]) {
    if (!poly) continue
    for (let i = 0; i < poly.length; i++) {
      const hit = segHit(p, poly[i], poly[(i + 1) % poly.length])
      if (hit.d <= tol && (!best || hit.d < best.d)) {
        best = { poly, idx: (i + 1) % poly.length, q: hit.q }
      }
    }
  }
  if (best) {
    best.poly.splice(best.idx, 0, best.q)
    commitEdit()
  }
}

function deleteVertex(polyName, idx) {
  const poly = polyName === 'outer' ? editOuter.value : editInner.value
  if (!poly || poly.length <= MIN_PTS) {
    ElMessage.warning('多边形至少保留 3 个点')
    return
  }
  poly.splice(idx, 1)
  commitEdit()
}

async function commitEdit() {
  lastGood.value = { outer: clone(editOuter.value), inner: clone(editInner.value) }
  const prevResult = result.value
  remeasuring.value = true
  const ctrl = new AbortController()
  const timer = setTimeout(() => ctrl.abort(), 30000)
  try {
    const form = new FormData()
    form.append('file', origFile.value)
    form.append('outer', JSON.stringify(editOuter.value))
    form.append('inner', editInner.value ? JSON.stringify(editInner.value) : '')
    const res = await fetch('/api/remeasure', { method: 'POST', body: form, signal: ctrl.signal })
    if (!res.ok) {
      const ct = res.headers.get('content-type') || ''
      if (!ct.includes('json')) throw new Error('后端未启动,请双击 run_workbench.bat')
      const detail = await res.json().then(d => d && d.detail).catch(() => '')
      throw new Error(detail || ('重测失败(' + res.status + ')'))
    }
    const data = await res.json()
    if (data.status === 'geometry_error') {
      throw new Error('轮廓无效:' + (data.error || '几何计算失败') + ',已还原')
    }
    data.time_cost.detect_s = prevResult ? prevResult.time_cost.detect_s : 0
    // 提交前的状态压栈 → 撤回一步即恢复当时的轮廓/数值/图
    undoStack.value.push({ outer: lastGood.value.outer, inner: lastGood.value.inner, result: prevResult })
    if (undoStack.value.length > UNDO_DEPTH) undoStack.value.shift()
    result.value = data
    editOuter.value = clone(data.outer)
    editInner.value = clone(data.inner)
  } catch (e) {
    editOuter.value = lastGood.value.outer
    editInner.value = lastGood.value.inner
    ElMessage.error(e.message || '重测失败,已还原')
  } finally {
    clearTimeout(timer)
    remeasuring.value = false
  }
}

function undo() {
  if (remeasuring.value || !undoStack.value.length) return
  const snap = undoStack.value.pop()
  editOuter.value = snap.outer
  editInner.value = snap.inner
  result.value = snap.result
  lastGood.value = { outer: clone(snap.outer), inner: clone(snap.inner) }
}

function onKeydown(e) {
  if (!editing.value) return
  if ((e.ctrlKey || e.metaKey) && String(e.key).toLowerCase() === 'z') {
    e.preventDefault()
    undo()
  }
}

// ---- 批量检测: 填文件夹路径 → 后台跑批 → 轮询进度 ----

const batchFolder = ref('')
const batch = ref(null)        // {batch_id, total, done, finished, current, output_dir}
const batchBusy = ref(false)
const batchError = ref('')
let batchTimer = null

// ---- 端子型号 / 规格书 Rule Card（按型号选限值判定）----
const ruleCards = ref([])          // [{article, card_path, limits_ready}]
const batchArticle = ref('')       // 本次批量检测选用的型号, '' = 用全局限值
const uploadingCard = ref(false)

// ---- 批量逐张复核 ----
const reviewOpen = ref(false)            // 复核对话框开关
const reviewList = ref([])              // 当前批量每张图概览 [{sample, status, ...}]
const reviewLoading = ref(false)
const reviewBatchId = ref('')            // 当前复核的 batch_id(内存态用)
const reviewDbBatchId = ref(null)       // 对应的 DB 批次 id, 改完写回用
const reviewMode = ref('memory')        // 'memory'=刚跑完的批量; 'db'=从 db 加载的历史批次

// localStorage 存最近一次 batch_id, 刷新页面后用它恢复 batch.value
// (前提: 后端 cmd 窗口没关, _BATCHES 字典还活着; 否则后端返 404 自动清掉)
const BATCH_LS_KEY = 'crimpvision.lastBatchId'

async function tryRestoreBatch() {
  const id = localStorage.getItem(BATCH_LS_KEY)
  if (!id) return
  try {
    const res = await fetch('/api/batch/' + id)
    if (!res.ok) {
      // 后端重启或批次状态已清, 清掉 localStorage 不打扰用户
      localStorage.removeItem(BATCH_LS_KEY)
      return
    }
    const data = await res.json()
    batch.value = data
    if (data.finished) {
      // 已完成的批量, 直接显示完成 alert; 不弹 success 避免每次刷新都弹
      ElMessage.info('已恢复上次批量任务: ' + (data.batch_name || data.batch_id.slice(0, 8)))
    } else {
      // 还在跑批中, 恢复轮询
      batchBusy.value = true
      batchTimer = setInterval(pollBatch, 1000)
    }
  } catch (e) { /* 忽略, 下次刷新再试 */ }
}

// ---- AI 报告 + 问答 ----
const aiDrawer = ref(false)           // 右侧抽屉开关
const batches = ref([])               // 批次列表
const currentBatchId = ref(null)      // 当前选中的批次
const savingBatch = ref(false)
const batchNameInput = ref('')
const chatInput = ref('')
const chatBusy = ref(false)
const chatMessages = ref([])          // [{role, content}]
const reportMd = ref('')              // 诊断报告 markdown
const reportLoading = ref(false)
const reportDialog = ref(false)
const aiConfigOk = ref(false)         // 有没有配 API key

async function loadBatches() {
  try {
    const res = await fetch('/api/batches')
    if (res.ok) {
      const data = await res.json()
      batches.value = data.batches || []
    }
  } catch (e) { /* 忽略 */ }
}

// 删除一个批次（含下属样本/指标/报告，后端级联删除）
async function deleteBatch(id, name) {
  try {
    const res = await fetch('/api/batches/' + id, { method: 'DELETE' })
    if (!res.ok) {
      const detail = await res.json().then(d => d && d.detail).catch(() => '')
      throw new Error(detail || ('删除失败(' + res.status + ')'))
    }
    ElMessage.success('已删除批次：' + name)
    if (currentBatchId.value === id) currentBatchId.value = null
    await loadBatches()
  } catch (e) {
    ElMessage.error(e.message || '删除批次失败')
  }
}

async function loadAiConfig() {
  try {
    const res = await fetch('/api/ai/config')
    if (res.ok) {
      const data = await res.json()
      aiConfigOk.value = data.has_api_key
    }
  } catch (e) { /* 忽略 */ }
}

// 把当前测量结果存为一个样本（新建或追加到批次）
async function saveToBatch() {
  if (!result.value || !result.value.measures.length) {
    ElMessage.warning('没有可保存的测量结果')
    return
  }
  savingBatch.value = true
  try {
    const body = {
      sample: result.value.sample,
      measures: result.value.measures,
      status: result.value.status === 'partial' ? 'ok_no_strands' : result.value.status,
      // 带上当前轮廓, 复核改轮廓后保存能更新 db 里的 outer_json/inner_json
      outer: result.value.outer || null,
      inner: result.value.inner || null,
    }
    if (currentBatchId.value) {
      body.batch_id = currentBatchId.value
    } else if (batchNameInput.value.trim()) {
      body.batch_name = batchNameInput.value.trim()
    }
    const res = await fetch('/api/ingest', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    })
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || '保存失败')
    const data = await res.json()
    currentBatchId.value = data.batch_id
    ElMessage.success('已保存到批次 ' + data.batch_name + '（样本 ' + data.sample_count + ' 个）')
    batchNameInput.value = ''
    await loadBatches()
  } catch (e) {
    ElMessage.error(e.message || '保存到批次失败')
  } finally {
    savingBatch.value = false
  }
}

// 生成诊断报告
async function generateReport() {
  if (!currentBatchId.value) {
    ElMessage.warning('请先选择或创建一个批次')
    return
  }
  reportLoading.value = true
  try {
    const res = await fetch('/api/report', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ batch_id: currentBatchId.value, use_llm: aiConfigOk.value }),
    })
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || '生成失败')
    const data = await res.json()
    reportMd.value = data.markdown || ''
    reportDialog.value = true
    ElMessage.success('诊断报告已生成' + (data.llm_used ? '（AI 分析）' : '（模板）'))
  } catch (e) {
    ElMessage.error(e.message || '生成报告失败')
  } finally {
    reportLoading.value = false
  }
}

// 批量检测完成后一键生成 AI 文档（直接用 worker 自动入库的 db_batch_id）
async function generateBatchReport() {
  if (!batch.value || !batch.value.db_batch_id) {
    ElMessage.warning('批次尚未入库,请等批量检测完成或重试')
    return
  }
  reportLoading.value = true
  try {
    const res = await fetch('/api/report', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ batch_id: batch.value.db_batch_id, use_llm: aiConfigOk.value }),
    })
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || '生成失败')
    const data = await res.json()
    reportMd.value = data.markdown || ''
    reportDialog.value = true
    ElMessage.success('诊断报告已生成' + (data.llm_used ? '（AI 分析）' : '（模板）'))
    await loadBatches()
  } catch (e) {
    ElMessage.error(e.message || '生成报告失败')
  } finally {
    reportLoading.value = false
  }
}

// 发送聊天消息
async function sendChat() {
  const q = chatInput.value.trim()
  if (!q) return
  chatMessages.value.push({ role: 'user', content: q })
  const history = chatMessages.value.slice(-6)
  chatInput.value = ''
  chatBusy.value = true
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: q, batch_id: currentBatchId.value,
                             history, use_llm: aiConfigOk.value }),
    })
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || '问答失败')
    const data = await res.json()
    chatMessages.value.push({ role: 'assistant', content: data.answer || '(无回答)' })
  } catch (e) {
    chatMessages.value.push({ role: 'assistant', content: '问答失败：' + (e.message || '') })
  } finally {
    chatBusy.value = false
  }
}

function downloadReport() {
  if (!reportMd.value) return
  const blob = new Blob([reportMd.value], { type: 'text/markdown;charset=utf-8' })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = 'ai_report.md'
  a.click()
  URL.revokeObjectURL(a.href)
}

onMounted(() => { window.addEventListener('keydown', onKeydown); loadBatches(); loadAiConfig(); loadRuleCards(); tryRestoreBatch() })
onBeforeUnmount(() => {
  window.removeEventListener('keydown', onKeydown)
  if (batchTimer) clearInterval(batchTimer)
})

// 拉取已有的规格书 Rule Card 清单（型号下拉框数据源）
async function loadRuleCards() {
  try {
    const res = await fetch('/api/rulecards')
    if (res.ok) {
      const data = await res.json()
      ruleCards.value = data.cards || []
    }
  } catch (e) { /* 忽略, 下次打开再试 */ }
}

// 上传规格书图片 → 后端调 Qwen 提取 → 存卡 + 生成该型号限值, 成功后自动选中
async function uploadRuleCard(option) {
  const file = option.file
  uploadingCard.value = true
  try {
    const form = new FormData()
    form.append('file', file)
    const ctrl = new AbortController()
    const timer = setTimeout(() => ctrl.abort(), 180000)   // 视觉模型较慢, 180s
    let res
    try {
      res = await fetch('/api/rulecard', { method: 'POST', body: form,
                                           signal: ctrl.signal })
    } catch (e) {
      if (e.name === 'AbortError') throw new Error('规格书识别超时(180s),请重试')
      throw e
    } finally { clearTimeout(timer) }
    const data = await res.json().catch(() => ({}))
    if (!res.ok) throw new Error(data.detail || ('规格书识别失败(' + res.status + ')'))
    await loadRuleCards()
    batchArticle.value = data.article
    ElMessage.success('规格书已识别：' + data.article + '，限值已生成并选中')
  } catch (e) {
    ElMessage.error(e.message || '规格书上传失败')
  } finally {
    uploadingCard.value = false
  }
}

async function startBatch() {
  const folder = batchFolder.value.trim()
  if (!folder) {
    ElMessage.warning('请先填写要检测的文件夹路径')
    return
  }
  batchError.value = ''
  batch.value = null
  batchBusy.value = true
  try {
    const res = await fetch('/api/batch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      // article 非空时后端按该型号限值文件判定并写进批次, 留空回退全局限值
      body: JSON.stringify({ folder, imgsz: imgsz.value,
                             article: batchArticle.value || undefined }),
    })
    if (!res.ok) {
      const ct = res.headers.get('content-type') || ''
      if (!ct.includes('json')) throw new Error('后端未启动,请双击 run_workbench.bat')
      const detail = await res.json().then(d => d && d.detail).catch(() => '')
      throw new Error(detail || ('批量检测失败(' + res.status + ')'))
    }
    const data = await res.json()
    batch.value = { ...data, done: 0, finished: false, current: '' }
    localStorage.setItem(BATCH_LS_KEY, data.batch_id)   // 刷新页面后用它恢复
    batchTimer = setInterval(pollBatch, 1000)
  } catch (e) {
    batchError.value = e.message || '批量检测失败'
    ElMessage.error(batchError.value)
    batchBusy.value = false
  }
}

async function pollBatch() {
  try {
    const res = await fetch('/api/batch/' + batch.value.batch_id)
    if (!res.ok) {
      clearInterval(batchTimer)
      batchTimer = null
      batchBusy.value = false
      batchError.value = '批量任务查询失败,请查看后端窗口日志'
      return
    }
    batch.value = await res.json()
    if (batch.value.finished) {
      clearInterval(batchTimer)
      batchTimer = null
      batchBusy.value = false
      ElMessage.success('批量检测完成 ' + batch.value.done + '/' + batch.value.total + ' 张')
    }
  } catch (e) {
    // 瞬时网络抖动忽略, 下个轮询周期再试
  }
}

// 打开批量逐张复核对话框: 直接拿 batch.value 里的 samples 列表(后端已带)
function openBatchReview() {
  if (!batch.value || !batch.value.finished) {
    ElMessage.warning('批量检测还没完成,无法复核')
    return
  }
  reviewMode.value = 'memory'
  reviewBatchId.value = batch.value.batch_id
  reviewDbBatchId.value = batch.value.db_batch_id || null
  reviewList.value = batch.value.samples || []
  reviewOpen.value = true
}

// 从 AI 抽屉的批次管理列表打开历史批次复核: 走 db 接口加载样本列表,
// 后端重启后 _BATCHES 没了也能复核。改完保存会写回该 db 批次。
async function openDbBatchReview(id, name) {
  reviewMode.value = 'db'
  reviewBatchId.value = ''
  reviewDbBatchId.value = id
  reviewList.value = []
  reviewLoading.value = true
  reviewOpen.value = true
  try {
    const res = await fetch('/api/batches/' + id + '/samples')
    if (!res.ok) {
      const detail = await res.json().then(d => d && d.detail).catch(() => '')
      throw new Error(detail || ('加载失败(' + res.status + ')'))
    }
    const data = await res.json()
    reviewList.value = data.samples || []
    if (!reviewList.value.length) ElMessage.info('该批次没有样本')
  } catch (e) {
    ElMessage.error(e.message || '加载历史批次失败')
  } finally {
    reviewLoading.value = false
  }
}

// 点某张图: 调后端拿到原图 bytes + outer/inner, 灌进 result/editOuter/editInner/origFile,
// 复用现有编辑器改轮廓 → 重测 → 保存到批次(走 batch_id 模式写回原批次)
async function pickReviewSample(name) {
  // memory 模式走 /api/batch/{id}/sample/{name}; db 模式走 /api/batches/{db_id}/sample/{name}
  const url = reviewMode.value === 'db'
    ? ('/api/batches/' + reviewDbBatchId.value + '/sample/' + encodeURIComponent(name))
    : ('/api/batch/' + reviewBatchId.value + '/sample/' + encodeURIComponent(name))
  if (reviewMode.value === 'memory' && !reviewBatchId.value) return
  reviewLoading.value = true
  try {
    const res = await fetch(url)
    if (!res.ok) {
      const detail = await res.json().then(d => d && d.detail).catch(() => '')
      throw new Error(detail || ('取图失败(' + res.status + ')'))
    }
    const data = await res.json()
    // 把原图 data URI 转成 File, remeasure 接口需要 UploadFile
    const blob = await (await fetch(data.image)).blob()
    const ext = (data.image.split('data:image/')[1] || 'jpeg').split(';')[0]
    origFile.value = new File([blob], data.sample + '.' + (ext === 'jpeg' ? 'jpg' : ext))
    // 灌进 result.value, 复用主区已有的轮廓编辑器
    result.value = {
      sample: data.sample, image: data.image,
      measures: data.measures || [], status: data.status,
      time_cost: { detect_s: 0, measure_s: 0 }, error: null,
      outer: data.outer, inner: data.inner,
    }
    editOuter.value = data.outer ? JSON.parse(JSON.stringify(data.outer)) : null
    editInner.value = data.inner ? JSON.parse(JSON.stringify(data.inner)) : null
    editing.value = false
    lastGood.value = null
    // 改完点"保存到批次"时自动走 batch_id 模式, 写回这个 DB 批次的同 sample
    currentBatchId.value = reviewDbBatchId.value
    batchNameInput.value = ''
    errorMsg.value = ''
    reviewOpen.value = false
    ElMessage.success('已调出 ' + data.sample + ', 点"编辑轮廓"修改后保存到批次')
  } catch (e) {
    ElMessage.error(e.message || '调出样本失败')
  } finally {
    reviewLoading.value = false
  }
}

const pts = p => p.map(pt => pt.join(',')).join(' ')

// 复核列表里 status → el-tag 的 type (ok=success/partial=warning/其他=info)
function reviewTagType(status) {
  if (status === 'ok') return 'success'
  if (status === 'partial') return 'warning'
  if (status === 'error' || status === 'geometry_error' || status === 'no_detection')
    return 'danger'
  return 'info'
}
</script>

<template>
  <div class="page">
    <header class="topbar">
      <h1>CrimpVision 压接智检工作台</h1>
      <div class="top-actions">
        <el-radio-group v-model="imgsz" size="small">
          <el-radio-button :value="640">快 (imgsz 640)</el-radio-button>
          <el-radio-button :value="1024">细 (imgsz 1024)</el-radio-button>
        </el-radio-group>
        <el-upload drag :auto-upload="false" :show-file-list="false"
                   accept=".jpg,.jpeg,.png,.bmp" :on-change="onFileChange"
                   :disabled="analyzing || editing">
          <el-button type="primary" :loading="analyzing">
            {{ analyzing ? '检测中…' : '上传图片检测' }}
          </el-button>
        </el-upload>
        <el-button type="success" @click="aiDrawer = true">
          AI 问答 / 报告
          <el-tag v-if="aiConfigOk" type="success" size="small" style="margin-left:4px">已配置</el-tag>
          <el-tag v-else type="info" size="small" style="margin-left:4px">无密钥</el-tag>
        </el-button>
      </div>
    </header>

    <el-alert v-if="errorMsg" :title="errorMsg" type="error" show-icon closable
              @close="errorMsg = ''" class="err" />

    <el-row :gutter="16" class="main">
      <el-col :span="16">
        <el-card shadow="never" class="img-card" v-loading="analyzing"
                 element-loading-text="检测中(约 10 秒)…">
          <!-- 编辑模式: 原图 + SVG 叠加层, 整体缩放(滚轮/按钮), 空白处拖动平移 -->
          <div v-if="editing && imgDims" ref="wrapEl" class="edit-wrap"
               v-loading="remeasuring" element-loading-text="重测中…" @wheel.prevent="onWheel">
            <div class="zoom-toolbar">
              <el-button size="small" circle @click="zoomBy(-0.25)">–</el-button>
              <span class="zoom-pct">{{ Math.round(zoom * 100) }}%</span>
              <el-button size="small" circle @click="zoomBy(0.25)">+</el-button>
              <el-button size="small" @click="zoomReset">1:1</el-button>
            </div>
            <div class="edit-zoom"
                 :style="{ transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})` }">
              <img :src="result.image" class="edit-img" @dragstart.prevent />
              <svg ref="svgEl" class="edit-svg" :viewBox="`0 0 ${imgDims.w} ${imgDims.h}`"
                   preserveAspectRatio="none" @contextmenu.prevent
                   @pointerdown="onSvgPointerDown" @pointermove="onSvgPointerMove"
                   @pointerup="onSvgPointerUp" @dblclick="onSvgDblClick">
                <polygon v-if="editOuter" :points="pts(editOuter)" class="poly outer" />
                <polygon v-if="editInner" :points="pts(editInner)" class="poly inner" />
                <circle v-for="(p, i) in editOuter" :key="'o' + i" :cx="p[0]" :cy="p[1]"
                        r="4.5" class="vtx outer-v"
                        @contextmenu.stop.prevent="deleteVertex('outer', i)" />
                <circle v-for="(p, i) in editInner" :key="'i' + i" :cx="p[0]" :cy="p[1]"
                        r="4.5" class="vtx inner-v"
                        @contextmenu.stop.prevent="deleteVertex('inner', i)" />
              </svg>
            </div>
          </div>
          <template v-else>
            <el-image v-if="result" :src="result.image" fit="contain" class="result-img" />
            <el-empty v-else description="上传一张压接截面原图开始检测" />
          </template>
        </el-card>
      </el-col>
      <el-col :span="8">
        <el-card shadow="never">
          <template #header>测量数据面板</template>
          <el-empty v-if="!result" description="暂无结果" :image-size="60" />
          <template v-else>
            <el-descriptions :column="1" border size="small">
              <el-descriptions-item label="样本号">{{ result.sample }}</el-descriptions-item>
              <el-descriptions-item v-for="m in result.measures" :key="m.name"
                                    :label="NAME_TEXT[m.name]">
                <b>{{ fmtValue(m) }}</b>
              </el-descriptions-item>
              <el-descriptions-item v-if="result.calibration" label="物理比例尺">
                <b>{{ result.calibration.mm_per_pixel }} mm/px</b>
                <span class="calib-hint">
                  (本图 Bt {{ result.calibration.bt_px }}px → {{ result.calibration.base_mm }}mm)
                </span>
              </el-descriptions-item>
              <el-descriptions-item v-else label="物理比例尺">
                <el-tag type="info" size="small">未标定, 长度项为像素</el-tag>
              </el-descriptions-item>
              <el-descriptions-item label="状态">
                <el-tag :type="result.status === 'ok' ? 'success' : 'warning'" size="small">
                  {{ result.status }}
                </el-tag>
              </el-descriptions-item>
              <el-descriptions-item label="耗时">
                检测 {{ result.time_cost.detect_s }}s · 测量 {{ result.time_cost.measure_s }}s
              </el-descriptions-item>
            </el-descriptions>
            <p v-if="result.status === 'geometry_error'" class="err-text">
              几何失败:{{ result.error }}
            </p>
            <el-button v-if="!editing && (result.status === 'ok' || result.status === 'partial')"
                       type="primary" plain class="edit-btn" @click="toggleEdit">编辑轮廓</el-button>
            <el-button v-if="editing" type="warning" plain class="edit-btn" @click="toggleEdit">
              完成编辑
            </el-button>
            <el-button v-if="editing" plain class="edit-btn"
                       :disabled="!undoStack.length || remeasuring" @click="undo">
              撤回 (Ctrl+Z)
            </el-button>
            <p v-if="editing" class="edit-hint">
              拖动顶点移动 · 双击边插点 · 右键顶点删除 · 滚轮缩放 · 空白处拖动平移
            </p>
            <el-button type="success" class="export" @click="exportCsv"
                       :disabled="result.measures.length === 0">导出 CSV</el-button>
            <div class="save-batch">
              <el-divider content-position="left">存入批次</el-divider>
              <el-select v-if="batches.length" v-model="currentBatchId" placeholder="选择已有批次"
                         clearable size="small" class="batch-select"
                         @change="batchNameInput = ''">
                <el-option v-for="b in batches" :key="b.id" :label="b.name + ' (' + b.sample_count + '样)'"
                           :value="b.id" />
              </el-select>
              <el-input v-else v-model="batchNameInput" placeholder="或输入新批次名" size="small"
                        class="batch-name-input" />
              <el-button type="primary" class="save-btn" :loading="savingBatch"
                         @click="saveToBatch"
                         :disabled="result.measures.length === 0">
                保存到批次
              </el-button>
            </div>
          </template>
        </el-card>
        <el-card shadow="never" class="batch-card">
          <template #header>批量检测</template>
          <el-input v-model="batchFolder" placeholder="文件夹路径, 如 C:\工业图片\样张"
                    clearable :disabled="batchBusy" />
          <div class="article-row">
            <el-select v-model="batchArticle" class="article-select"
                       placeholder="端子型号（按规格限值判定，可选）"
                       clearable filterable allow-create default-first-option
                       size="small" :disabled="batchBusy">
              <el-option v-for="c in ruleCards" :key="c.article"
                         :label="c.article + (c.limits_ready ? '' : '（限值未就绪）')"
                         :value="c.article" :disabled="!c.limits_ready" />
            </el-select>
            <el-upload :show-file-list="false" :auto-upload="true"
                       :http-request="uploadRuleCard"
                       accept=".jpg,.jpeg,.png,.bmp" :disabled="batchBusy">
              <el-button size="small" :loading="uploadingCard">上传规格书</el-button>
            </el-upload>
          </div>
          <el-button type="primary" class="batch-btn" :loading="batchBusy"
                     :disabled="batchBusy" @click="startBatch">批量检测</el-button>
          <el-progress v-if="batch" class="batch-progress"
                       :percentage="batch.total ? Math.round(batch.done / batch.total * 100) : 0"
                       :status="batch.finished ? 'success' : undefined" />
          <p v-if="batch && !batch.finished" class="edit-hint">
            当前:{{ batch.current }} · {{ batch.done }}/{{ batch.total }}
          </p>
          <el-alert v-if="batch && batch.finished" type="success" show-icon :closable="false"
                    class="batch-ok">
            <template #title>
              完成 {{ batch.done }}/{{ batch.total }} 张,结果已导出到新文件夹:
            </template>
            <p class="batch-path">{{ batch.output_dir }}</p>
            <p class="edit-hint">
              结果图 + 汇总 CSV({{ 'measure' }})都在该文件夹里 ·
              判定限值：{{ batch.article || '全局默认' }}
            </p>
            <el-button v-if="batch.db_batch_id" type="primary" :loading="reportLoading"
                       class="batch-report-btn" @click="generateBatchReport">
              一键生成 AI 文档
            </el-button>
            <div v-else class="edit-hint" style="color:#e6a23c">
              批次未入库,无法生成 AI 文档
              <div v-if="batch.db_error" class="db-error-detail">
                原因：{{ batch.db_error }}
              </div>
            </div>
            <el-button type="warning" plain class="batch-report-btn"
                       @click="openBatchReview">
              逐张复核（改轮廓）
            </el-button>
          </el-alert>
          <el-alert v-if="batchError" :title="batchError" type="error" show-icon closable
                    @close="batchError = ''" class="batch-err" />
        </el-card>
      </el-col>
    </el-row>

    <!-- AI 问答抽屉 -->
    <el-drawer v-model="aiDrawer" title="AI 质量问答 & 诊断报告" direction="rtl" size="460px">
      <div class="ai-panel">
        <div class="ai-section">
          <div class="ai-label">当前批次</div>
          <el-select v-model="currentBatchId" placeholder="选择批次" clearable size="small"
                     style="width:100%" @change="chatMessages = []">
            <el-option v-for="b in batches" :key="b.id"
                       :label="b.name + ' (' + b.sample_count + '样)'" :value="b.id" />
          </el-select>
          <el-button type="primary" size="small" class="report-btn"
                     :loading="reportLoading" @click="generateReport"
                     :disabled="!currentBatchId">
            生成诊断报告
          </el-button>
        </div>

        <div class="ai-section">
          <div class="ai-label">
            批次管理 <span class="batch-count">（{{ batches.length }} 批）</span>
          </div>
          <div v-if="!batches.length" class="empty-hint">尚无入库批次</div>
          <ul v-else class="batch-list">
            <li v-for="b in batches" :key="b.id" class="batch-item">
              <div class="batch-item-info">
                <div class="batch-item-name" :title="b.name">{{ b.name }}</div>
                <div class="batch-item-meta">{{ b.sample_count }} 样 · {{ b.created_at }}</div>
              </div>
              <el-button type="warning" size="small" plain
                         :disabled="!b.sample_count"
                         @click="openDbBatchReview(b.id, b.name)">复核</el-button>
              <el-popconfirm title="确认删除？该批次的样本/指标/报告都会一起删掉，不可恢复"
                             confirm-button-text="删除" cancel-button-text="取消"
                             confirm-button-type="danger" width="240"
                             @confirm="deleteBatch(b.id, b.name)">
                <template #reference>
                  <el-button type="danger" size="small" plain>删除</el-button>
                </template>
              </el-popconfirm>
            </li>
          </ul>
        </div>

        <el-divider />

        <div class="chat-area">
          <div v-for="(msg, i) in chatMessages" :key="i"
               :class="['chat-msg', msg.role]">
            <div class="chat-bubble">{{ msg.content }}</div>
          </div>
          <div v-if="chatBusy" class="chat-msg assistant">
            <div class="chat-bubble">思考中…</div>
          </div>
        </div>

        <div class="chat-input-row">
          <el-input v-model="chatInput" placeholder="问：这批哪些超标？/ CWM 中位数多少？"
                    size="large" @keyup.enter="sendChat" :disabled="chatBusy" />
          <el-button type="primary" size="large" @click="sendChat" :loading="chatBusy">
            发送
          </el-button>
        </div>
        <p class="ai-hint">
          数字由程序写入，AI 只做定性分析；无密钥时走关键词查询。
        </p>
      </div>
    </el-drawer>

    <!-- 逐张复核: 列出本批所有图, 点某张调出原图+轮廓到主区编辑 -->
    <el-dialog v-model="reviewOpen" title="逐张复核 — 点某张调出编辑" width="60%" top="8vh">
      <template #footer>
        <el-button @click="reviewOpen = false">关闭</el-button>
      </template>
      <div v-if="reviewLoading" class="empty-hint">加载中…</div>
      <div v-else-if="!reviewList.length" class="empty-hint">
        本批没有可复核的样本
      </div>
      <ul v-else class="review-list">
        <li v-for="s in reviewList" :key="s.sample"
            :class="['review-item', { 'review-item-disabled': !s.outer }]"
            @click="s.outer && pickReviewSample(s.sample)">
          <span class="review-name" :title="s.sample">{{ s.sample }}</span>
          <el-tag size="small" :type="reviewTagType(s.status)">{{ s.status }}</el-tag>
          <span v-if="!s.outer" class="review-hint">无轮廓,不可编辑(改代码前入的旧批次没存图)</span>
        </li>
      </ul>
      <p class="ai-hint">
        点某张调出原图+轮廓 → 拖动顶点改轮廓(改完会自动重测) → 点"完成编辑"
        会自动把新轮廓+数值写回这个批次, 不用再手动点保存。
      </p>
    </el-dialog>

    <!-- 诊断报告预览 -->
    <el-dialog v-model="reportDialog" title="压接质量诊断报告" width="70%" top="5vh">
      <template #footer>
        <el-button @click="downloadReport">下载 Markdown</el-button>
        <el-button type="primary" @click="reportDialog = false">关闭</el-button>
      </template>
      <pre class="report-md">{{ reportMd }}</pre>
    </el-dialog>
  </div>
</template>

<style scoped>
.page { padding: 16px 24px; background: #10141c; min-height: 100vh; }
.topbar { display: flex; justify-content: space-between; align-items: center; }
h1 { color: #e8ecf4; font-size: 20px; margin: 0; }
.top-actions { display: flex; gap: 12px; align-items: center; }
.err { margin: 12px 0; }
.main { margin-top: 12px; }
.img-card { min-height: 480px; }
.result-img { width: 100%; }
.export { width: 100%; margin-top: 12px; }
.err-text { color: #f56c6c; margin: 8px 0 0; font-size: 13px; }
.edit-wrap { position: relative; line-height: 0; overflow: hidden; }
.edit-zoom { position: relative; width: 100%; transform-origin: 0 0; }
.edit-img { width: 100%; display: block; }
.edit-svg {
  position: absolute; inset: 0; width: 100%; height: 100%;
  cursor: crosshair; touch-action: none;
}
.zoom-toolbar {
  position: absolute; top: 8px; right: 8px; z-index: 3;
  display: flex; gap: 4px; align-items: center;
  background: rgba(16, 20, 28, 0.75); padding: 4px 6px; border-radius: 6px;
}
.zoom-toolbar .el-button + .el-button { margin-left: 0; }
.zoom-pct { color: #e8ecf4; font-size: 12px; min-width: 44px; text-align: center; }
.poly { fill: none; stroke-width: 2; pointer-events: stroke; }
.poly.outer { stroke: #00b400; }
.poly.inner { stroke: #2a2aa5; }
.vtx { fill: #fff; stroke-width: 2; cursor: grab; }
.outer-v { stroke: #00b400; }
.inner-v { stroke: #2a2aa5; }
.edit-btn { width: 100%; margin-top: 12px; }
.edit-hint { color: #8b93a7; font-size: 12px; margin: 8px 0 0; }
.calib-hint { color: #8b93a7; font-size: 11px; margin-left: 6px; }
.batch-card { margin-top: 12px; }
.batch-btn { width: 100%; margin-top: 10px; }
.article-row { display: flex; gap: 8px; margin-top: 10px; align-items: center; }
.article-select { flex: 1; min-width: 0; }
.batch-progress { margin-top: 10px; }
.batch-ok, .batch-err { margin-top: 10px; }
.batch-path { color: #e8ecf4; word-break: break-all; margin: 4px 0 0; font-size: 12px; }
.batch-report-btn { margin-top: 10px; width: 100%; }

/* ---- 存入批次 ---- */
.save-batch { margin-top: 12px; }
.batch-select, .batch-name-input { width: 100%; margin-bottom: 8px; }
.save-btn { width: 100%; }

/* ---- AI 抽屉 ---- */
.ai-panel { display: flex; flex-direction: column; height: 100%; }
.ai-label { font-size: 12px; color: #8b93a7; margin-bottom: 6px; }
.report-btn { width: 100%; margin-top: 8px; }
.chat-area {
  flex: 1; overflow-y: auto; padding: 8px 0;
  display: flex; flex-direction: column; gap: 10px;
}
.chat-msg { display: flex; }
.chat-msg.user { justify-content: flex-end; }
.chat-msg.assistant { justify-content: flex-start; }
.chat-bubble {
  max-width: 85%; padding: 8px 12px; border-radius: 10px;
  font-size: 13px; line-height: 1.6; white-space: pre-wrap; word-break: break-word;
}
.chat-msg.user .chat-bubble { background: #409eff; color: #fff; }
.chat-msg.assistant .chat-bubble { background: #f0f2f5; color: #303133; }
.chat-input-row { display: flex; gap: 8px; margin-top: 12px; }
.ai-hint { color: #8b93a7; font-size: 12px; margin: 8px 0 0; }
.batch-count { color: #8b93a7; font-weight: normal; margin-left: 4px; }
.empty-hint { color: #8b93a7; font-size: 12px; padding: 8px 0; }
.batch-list {
  list-style: none; padding: 0; margin: 8px 0 0;
  max-height: 280px; overflow-y: auto;
}
.batch-item {
  display: flex; align-items: center; justify-content: space-between;
  padding: 8px 0; border-bottom: 1px solid rgba(255, 255, 255, 0.06);
}
.batch-item-info { flex: 1; min-width: 0; margin-right: 8px; }
.batch-item-name {
  color: #e8ecf4; font-size: 13px;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.batch-item-meta { color: #8b93a7; font-size: 11px; margin-top: 2px; }
.db-error-detail {
  color: #909399; font-size: 12px; margin-top: 4px;
  word-break: break-all;
}
.review-list {
  list-style: none; padding: 0; margin: 0;
  max-height: 50vh; overflow-y: auto;
}
.review-item {
  display: flex; align-items: center; gap: 12px;
  padding: 10px 8px; border-bottom: 1px solid rgba(255, 255, 255, 0.06);
  cursor: pointer;
}
.review-item:hover { background: rgba(255, 255, 255, 0.04); }
.review-item-disabled { cursor: not-allowed; opacity: 0.5; }
.review-item-disabled:hover { background: transparent; }
.review-name {
  color: #e8ecf4; font-size: 13px; flex: 1; min-width: 0;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.review-hint { color: #8b93a7; font-size: 11px; }

/* ---- 报告预览 ---- */
.report-md {
  background: #fafafa; padding: 16px; border-radius: 6px;
  max-height: 70vh; overflow: auto; font-family: monospace; font-size: 13px;
  white-space: pre-wrap; word-break: break-word; line-height: 1.6;
}
</style>

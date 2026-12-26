<script setup>
import { computed, defineAsyncComponent, nextTick, onBeforeUnmount, onMounted, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { mdToHtml } from './utils/markdown.js'

// 数据面板图表组件：按需懒加载, echarts 单独分包, 不拖慢首屏
const StatsPanel = defineAsyncComponent(() => import('./components/StatsPanel.vue'))
// P5：判定卡 / 证据卡 / 追溯页 / 回归页（同样懒加载, 不进首屏包）
const JudgmentCard = defineAsyncComponent(() => import('./components/JudgmentCard.vue'))
const EvidenceCards = defineAsyncComponent(() => import('./components/EvidenceCards.vue'))
const TraceView = defineAsyncComponent(() => import('./components/TraceView.vue'))
const RegressionView = defineAsyncComponent(() => import('./components/RegressionView.vue'))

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
  soData.value = null
  analyzing.value = true
  origFile.value = file
  undoStack.value = []
  const form = new FormData()
  form.append('file', file)
  form.append('imgsz', String(imgsz.value))
  form.append('article', batchArticle.value || '')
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
    } else {
      if (data.reused) {
        ElMessage.info('已复用上次编辑保存的轮廓' +
          (data.reused.from_batch ? '（来自批次：' + data.reused.from_batch + '）' : ''))
      }
      maybeAutoSecondOpinion(data)   // 有 ✗ 自动出本地规则二诊（不阻塞）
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

// ---- B4 AI 复核二诊（红线：只展示建议，绝不回写 Pass/Fail）----
const soData = ref(null)          // {local, vlm, vlm_error}
const soLoading = ref(false)
const vlmEnabled = ref(false)     // 外部视觉 API 手动开关，默认关
const vlmServerOn = ref(false)    // 服务端总开关（/api/features 报）

async function loadFeatures() {
  try {
    const res = await fetch('/api/features')
    if (res.ok) vlmServerOn.value = (await res.json()).vlm_second_opinion === true
  } catch (_) { /* 按未启用处理 */ }
}

// ---- 仪器风三段式布局：侧边导航切换 + 顶栏状态灯 + 底部结果条 ----
const activeNav = ref('single')    // single | batch | history | stats | data | trace | regression | chat | report
const sysOnline = ref(false)
const statsData = ref(null)        // GET /api/stats/dashboard 聚合数据
// trace/regression 首次切到才挂载（v-if 控制）, 避免进页面就请求
const traceMounted = ref(false)
const regressionMounted = ref(false)
function switchNav(name) {
  activeNav.value = name
  if (name === 'history') loadRecords()
  if (name === 'stats') loadStats()
  if (name === 'trace') traceMounted.value = true
  if (name === 'regression') regressionMounted.value = true
  if (name === 'chat') { loadBatches(); loadAiConfig(); loadHealth() }
  if (name === 'report') loadReportCenter()
  if (name === 'data') loadRuleCards()
}
async function loadStats() {
  try {
    const res = await fetch('/api/stats/dashboard')
    if (res.ok) statsData.value = await res.json()
  } catch (_) { /* 面板保持旧数据或空 */ }
}
async function loadHealth() {
  try {
    const res = await fetch('/api/health')
    sysOnline.value = res.ok
  } catch (_) { sysOnline.value = false }
}
const mmap = computed(() =>
  Object.fromEntries((result.value?.measures || []).map(x => [x.name, x])))
const fmtVal = n => {
  const m = mmap.value[n]
  if (!m || m.value === null || m.value === undefined) return '–'
  return m.value + (m.unit || '')
}
const overallText = computed(() => {
  const ms = result.value?.measures || []
  if (!ms.length) return '–'
  return ms.some(x => x.pass === 'fail') ? 'NG'
       : ms.some(x => x.pass === 'pass') ? 'PASS' : '–'
})
const overallCls = computed(() =>
  (overallText.value === 'PASS' ? 'rb-ok'
   : overallText.value === 'NG' ? 'rb-ng' : ''))

function passMark(m) {
  if (!m || !m.pass) return null
  if (m.pass === 'pass') return { icon: '✔', cls: 'mk-pass', text: '合格' }
  if (m.pass === 'fail') return { icon: '✗', cls: 'mk-fail', text: '不合格' }
  return null
}

async function requestSecondOpinion(useVlm) {
  if (!result.value || !result.value.measures || !result.value.measures.length) return
  soLoading.value = true
  try {
    const form = new FormData()
    form.append('measures', JSON.stringify(result.value.measures))
    form.append('status', result.value.status === 'partial' ? 'ok_no_strands' : result.value.status)
    form.append('article', batchArticle.value || '')
    form.append('outer', result.value.outer ? JSON.stringify(result.value.outer) : '')
    form.append('inner', result.value.inner ? JSON.stringify(result.value.inner) : '')
    form.append('use_vlm', useVlm ? '1' : '')
    if (useVlm && origFile.value) form.append('file', origFile.value)
    const ctrl = new AbortController()
    const timer = setTimeout(() => ctrl.abort(), 180000)   // 视觉模型慢, 180s
    let data
    try {
      const res = await fetch('/api/second-opinion', { method: 'POST', body: form, signal: ctrl.signal })
      if (!res.ok) {
        const detail = await res.json().then(d => d && d.detail).catch(() => '')
        throw new Error(detail || ('二诊请求失败(' + res.status + ')'))
      }
      data = await res.json()
    } finally {
      clearTimeout(timer)
    }
    soData.value = data
    if (useVlm && data.vlm_error) {
      ElMessage.warning('视觉 AI 不可用：' + (data.vlm_error.detail || data.vlm_error.reason))
    }
  } catch (e) {
    ElMessage.error(e.name === 'AbortError' ? '二诊超时(180s)' : (e.message || '二诊失败'))
  } finally {
    soLoading.value = false
  }
}

// 出现 ✗ 自动跑本地规则二诊（不联网）；外部视觉 AI 必须用户手动开
async function maybeAutoSecondOpinion(data) {
  soData.value = null
  prefillHumanResult(data)
  if ((data.measures || []).some(m => m.pass === 'fail')) {
    await requestSecondOpinion(false)
  }
}

// ---- 人工确认入库（闭环最后一步：算法 + AI 意见 + 人工判定同一条留档）----
const humanResult = ref('ok')       // ok / ng，现场语言，不叫 true/false
const reviewSaving = ref(false)
const reviewSavedId = ref(0)        // >0 表示当前结果已入库（防重复提交）

// 预填跟随算法结果：有 ✗ 默认 NG，否则 OK；工程师可改
function prefillHumanResult(data) {
  reviewSavedId.value = 0
  humanResult.value = (data.measures || []).some(m => m.pass === 'fail') ? 'ng' : 'ok'
}

async function submitReview() {
  if (!result.value || !result.value.measures || !result.value.measures.length) return
  reviewSaving.value = true
  try {
    // 图片：优先上传原图；复核历史样本(无原图 File)时从结果图 dataURL 还原
    let file = origFile.value
    if (!file) {
      const blob = await (await fetch(result.value.image)).blob()
      file = new File([blob], (result.value.sample || 'review') + '.png',
                      { type: blob.type || 'image/png' })
    }
    const form = new FormData()
    form.append('file', file)
    form.append('measures', JSON.stringify(result.value.measures))
    form.append('article', batchArticle.value || '')
    form.append('status', result.value.status === 'partial' ? 'ok_no_strands' : result.value.status)
    form.append('ai_opinion', soData.value ? JSON.stringify(soData.value) : '')
    form.append('human_result', humanResult.value)
    const res = await fetch('/api/detection-records', { method: 'POST', body: form })
    if (!res.ok) {
      const detail = await res.json().then(d => d && d.detail).catch(() => '')
      throw new Error(detail || ('入库失败(' + res.status + ')'))
    }
    const data = await res.json()
    reviewSavedId.value = data.id
    ElMessage.success('人工判定已入库 #' + data.id +
      (data.algorithm_result !== humanResult.value ? '（与算法不一致，已标记留档）' : ''))
  } catch (e) {
    ElMessage.error(e.message || '人工判定入库失败')
  } finally {
    reviewSaving.value = false
    loadRecords()                    // 入库后立即刷新历史列表
  }
}

// ---- 历史确认记录（detection_records 表的可视化入口）----
const records = ref([])
const recStats = ref({ total: 0, ok: 0, ng: 0, mismatch: 0 })
const recLoading = ref(false)
const recDetailVisible = ref(false)
const recDetail = ref(null)

async function loadRecords() {
  recLoading.value = true
  try {
    const res = await fetch('/api/detection-records?limit=100')
    if (res.ok) {
      const data = await res.json()
      records.value = data.records || []
      recStats.value = data.stats || recStats.value
    }
  } catch (_) { /* 列表加载失败不吵用户, 下次刷新再试 */ }
  finally { recLoading.value = false }
}

async function openRecord(id) {
  recDetail.value = null
  try {
    const res = await fetch('/api/detection-records/' + id)
    if (!res.ok) throw new Error('not found')
    recDetail.value = await res.json()
    recDetailVisible.value = true
  } catch (_) {
    ElMessage.error('记录读取失败')
  }
}

const recordImageUrl = id => '/api/detection-records/' + id + '/image'
const verdictText = v => (v === 'agree' ? '同意' : v === 'doubt' ? '存疑' : (v || '-'))
const resultTagType = r => (r === 'ok' ? 'success' : r === 'ng' ? 'danger' : 'info')
const resultText = r => (r === 'ok' ? 'OK' : r === 'ng' ? 'NG' : '未判')
const cellOrDash = v => (v === '' || v === null || v === undefined ? '–' : v)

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
    form.append('article', batchArticle.value || '')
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
    maybeAutoSecondOpinion(data)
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
  // 复核对话框开着时, ← / → 快速翻页(跳过输入框)
  if (reviewOpen.value && e.target.tagName !== 'INPUT' && e.target.tagName !== 'TEXTAREA') {
    if (e.key === 'ArrowLeft') { e.preventDefault(); reviewPrev(); return }
    if (e.key === 'ArrowRight') { e.preventDefault(); reviewNext(); return }
  }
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
// 主画布翻页（批量检测完成后, 直接在主区 ◀ ▶ 切换每张结果图, 不用进对话框）
const mainBatchIdx = ref(-1)

const batchShowMainNav = computed(() =>
  batch.value?.finished &&
  Array.isArray(batch.value?.samples) &&
  batch.value.samples.length > 1
)
const batchMainProgress = computed(() => {
  const n = batch.value?.samples?.length || 0
  if (mainBatchIdx.value < 0 || !n) return ''
  return `${mainBatchIdx.value + 1} / ${n}`
})
const batchCurrentSampleName = computed(() => {
  if (!batch.value?.samples?.length) return ''
  return batch.value.samples[mainBatchIdx.value]?.sample || ''
})

// 主画布翻页: 直接从后端拉带指标线结果图灌进主区
async function batchMainGo(idx) {
  const samples = batch.value?.samples || []
  if (idx < 0 || idx >= samples.length) return
  mainBatchIdx.value = idx
  const name = samples[idx].sample
  const dbId = batch.value?.db_batch_id
  const memId = batch.value?.batch_id
  let url
  if (dbId) {
    url = '/api/batches/' + dbId + '/sample/' + encodeURIComponent(name)
  } else if (memId) {
    url = '/api/batch/' + memId + '/sample/' + encodeURIComponent(name)
  } else return
  try {
    const res = await fetch(url)
    if (!res.ok) return
    const data = await res.json()
    let blob = null, ext = 'jpg'
    if (data.image && data.image.startsWith('data:image/')) {
      blob = await (await fetch(data.image)).blob()
      ext = (data.image.split('data:image/')[1] || 'jpeg').split(';')[0]
      origFile.value = new File([blob], data.sample + '.' + (ext === 'jpeg' ? 'jpg' : ext))
    }
    result.value = {
      sample: data.sample, image: data.image || result.value?.image,
      measures: data.measures || [], status: data.status,
      time_cost: { detect_s: 0, measure_s: 0 }, error: null,
      outer: data.outer, inner: data.inner,
      calibration: data.calibration || null,
      structured_judgment: data.structured_judgment || null,
      evidence: data.evidence || [],
      // 复核页调出的样本也要带上原图路径与指纹, 否则再保存到批次时报告没有缩略图
      file_path: data.file_path || data.image_path || '',
      image_hash: data.image_hash || '',
    }
    editOuter.value = data.outer ? JSON.parse(JSON.stringify(data.outer)) : null
    editInner.value = data.inner ? JSON.parse(JSON.stringify(data.inner)) : null
    editing.value = false; lastGood.value = null
  } catch (e) { /* 翻页静默失败, 用户点下一张再试 */ }
}
function batchMainPrev() { if (mainBatchIdx.value > 0) batchMainGo(mainBatchIdx.value - 1) }
function batchMainNext() {
  const n = batch.value?.samples?.length || 0
  if (mainBatchIdx.value < n - 1) batchMainGo(mainBatchIdx.value + 1)
}

// ---- 端子型号 / 规格书 Rule Card（按型号选限值判定）----
const ruleCards = ref([])          // [{article, card_path, limits_ready, limits, unit}]
const batchArticle = ref('')       // 本次批量检测选用的型号, '' = 用全局限值
const uploadingCard = ref(false)
// 数据管理页：选中型号 → 看该型号的规格限值
const selectedCardArticle = ref('')
const LIMIT_LABEL = { CH: '压接高度 Ch', CWM: '可测压接宽度 Cw',
                      AW: '支撑角 αw', LA: '压接间距 La', BT: '基材厚度 Bt' }
const selectedCard = computed(() =>
  ruleCards.value.find(c => c.article === selectedCardArticle.value) || null)
const cardLimitRows = computed(() => {
  const card = selectedCard.value
  if (!card) return []
  return Object.keys(LIMIT_LABEL).map(key => {
    const block = (card.limits || {})[key] || {}
    const lower = block.lower
    const upper = block.upper
    return {
      key,
      label: LIMIT_LABEL[key],
      lower: lower === undefined || lower === null ? '—' : lower,
      upper: upper === undefined || upper === null ? '—' : upper,
      unit: block.unit || card.unit || '—',
    }
  })
})

// ---- 批量逐张复核 ----
const reviewOpen = ref(false)            // 复核对话框开关
const reviewList = ref([])              // 当前批量每张图概览 [{sample, status, ...}]
const reviewLoading = ref(false)
const reviewBatchId = ref('')            // 当前复核的 batch_id(内存态用)
const reviewDbBatchId = ref(null)       // 对应的 DB 批次 id, 改完写回用
const reviewMode = ref('memory')        // 'memory'=刚跑完的批量; 'db'=从 db 加载的历史批次
const reviewIndex = ref(-1)             // 当前选中的样本索引(-1=未选)

// 只对可编辑(有 outer)的样本编号, 翻页自动跳过不可编辑的
const reviewEditableIdxes = computed(() =>
  reviewList.value
    .map((s, i) => s.outer ? i : -1)
    .filter(i => i >= 0))
const reviewCurrentEditablePos = computed(() => {
  const curName = reviewList.value[reviewIndex.value]?.sample
  return reviewEditableIdxes.value.findIndex(
    i => reviewList.value[i].sample === curName)
})
const reviewProgressText = computed(() => {
  const total = reviewEditableIdxes.value.length
  if (reviewIndex.value < 0) return `— / ${total}`
  const curPos = reviewCurrentEditablePos.value + 1
  return `${curPos} / ${total}`
})

// 跳到指定索引(如果那个样本不可编辑, 自动找下一个可编辑的)
function reviewGoTo(idx) {
  const n = reviewList.value.length
  if (!n) return
  let realIdx = idx
  if (!reviewList.value[realIdx]?.outer) {
    // 优先往右找, 找不到再往左
    let next = reviewEditableIdxes.value.find(i => i > realIdx)
    if (next === undefined) next = reviewEditableIdxes.value.find(i => i < realIdx)
    if (next === undefined) { reviewIndex.value = -1; return }
    realIdx = next
  }
  reviewIndex.value = realIdx
  const name = reviewList.value[realIdx]?.sample
  if (name) pickReviewSample(name)
}
function reviewPrev() {
  if (reviewEditableIdxes.value.length < 2) return
  let pos = reviewCurrentEditablePos.value
  pos = pos <= 0 ? reviewEditableIdxes.value.length - 1 : pos - 1
  reviewGoTo(reviewEditableIdxes.value[pos])
}
function reviewNext() {
  if (reviewEditableIdxes.value.length < 2) return
  let pos = reviewCurrentEditablePos.value
  pos = pos >= reviewEditableIdxes.value.length - 1 ? 0 : pos + 1
  reviewGoTo(reviewEditableIdxes.value[pos])
}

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
const chatStreamEl = ref(null)        // 聊天记录滚动容器
const reportMd = ref('')              // 诊断报告 markdown
const reportPreviewBatchId = ref(null) // 批量检测页的 PDF 预览按批次取
const reportLoading = ref(false)
const reportDialog = ref(false)
const aiConfigOk = ref(false)         // 有没有配 API key

// 当前批次的简要检测信息（问答页顶部展示）
const chatBatchInfo = computed(() =>
  batches.value.find(b => b.id === currentBatchId.value) || null)

// 聊天记录滚到底：新消息/长回答渲染后都要贴底
async function scrollChatToBottom() {
  await nextTick()
  const el = chatStreamEl.value
  if (el) el.scrollTop = el.scrollHeight
}

// 切换问答批次：上下文跟着换，旧对话清掉（与原数据管理页行为一致）
function onChatBatchChange() {
  chatMessages.value = []
}

// 快捷提问：直接发出去，省得手打
function askQuick(question) {
  if (chatBusy.value) return
  chatInput.value = question
  sendChat()
}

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
      // 图片指纹: 存进库后, 同一张图再次上传会按它复用本次编辑的轮廓
      image_hash: result.value.image_hash || '',
      // 后端已把原图存档, 带上路径, 报告才能显示试样缩略图
      file_path: result.value.file_path || '',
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
    reportPreviewBatchId.value = data.batch_id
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
  if (!q || chatBusy.value) return
  chatMessages.value.push({ role: 'user', content: q })
  const history = chatMessages.value.slice(-6)
  chatInput.value = ''
  chatBusy.value = true
  scrollChatToBottom()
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
    scrollChatToBottom()
  }
}

// ---- 诊断报告页：批次报告 / 单图报告统一管理 ----
// 两类报告在后端分表存放（reports / single_reports），这里只按 kind 区分展示与操作。
const reportTab = ref('batch')            // 生成区：batch | single
const reportFilter = ref('all')           // 历史报告筛选：all | batch | single
const reportList = ref([])                // 历史报告清单
const reportCounts = ref({ all: 0, batch: 0, single: 0 })
const reportListLoading = ref(false)
const reportDetail = ref(null)            // 当前查看的报告详情
const reportDetailLoading = ref(false)
const reportBatchId = ref(null)           // 生成区选中的批次
const reportRecordId = ref(null)          // 生成区选中的单图记录
const reportGenLoading = ref(false)
const reportSingleLoading = ref(false)

const reportBatchInfo = computed(() =>
  batches.value.find(b => b.id === reportBatchId.value) || null)
const reportRecordInfo = computed(() =>
  records.value.find(r => r.id === reportRecordId.value) || null)
const filteredReports = computed(() =>
  reportFilter.value === 'all'
    ? reportList.value
    : reportList.value.filter(r => r.kind === reportFilter.value))

function loadReportCenter() {
  loadBatches()
  loadRecords()
  loadReports()
}

async function loadReports() {
  reportListLoading.value = true
  try {
    const res = await fetch('/api/reports?limit=200')
    if (!res.ok) throw new Error('加载失败')
    const data = await res.json()
    reportList.value = data.reports || []
    reportCounts.value = data.counts || { all: 0, batch: 0, single: 0 }
  } catch (e) {
    ElMessage.error('历史报告加载失败：' + (e.message || ''))
  } finally {
    reportListLoading.value = false
  }
}

function selectReportBatch(b) { reportBatchId.value = b.id }
function selectSingleRecord(r) { reportRecordId.value = r.id }

function onReportTabChange(tab) {
  if (tab === 'single') loadRecords()
  else loadBatches()
}

function reportRowKey(row) { return row ? row.kind + '-' + row.id : '' }

// 生成批次报告：复用原有 /api/report（报告入库，重复生成不会覆盖旧报告）
async function generateBatchReportFor(batchId) {
  if (!batchId) {
    ElMessage.warning('请先选择一个批次')
    return
  }
  reportGenLoading.value = true
  try {
    const res = await fetch('/api/report', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ batch_id: batchId, use_llm: aiConfigOk.value }),
    })
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || '生成失败')
    const data = await res.json()
    ElMessage.success('批次报告已生成' + (data.llm_used ? '（AI 分析）' : '（模板）'))
    await Promise.all([loadReports(), loadBatches()])
    if (data.report_id) await openReportDetail({ kind: 'batch', id: data.report_id })
  } catch (e) {
    ElMessage.error(e.message || '生成批次报告失败')
  } finally {
    reportGenLoading.value = false
  }
}

// 生成单张报告：只关联这条检测记录，不写进任何批次
async function generateSingleReportFor(recordId) {
  if (!recordId) {
    ElMessage.warning('请先选择一条单图检测记录')
    return
  }
  reportSingleLoading.value = true
  try {
    const res = await fetch('/api/reports/single', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ record_id: recordId, use_llm: aiConfigOk.value }),
    })
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || '生成失败')
    const data = await res.json()
    ElMessage.success('单张报告已生成' + (data.llm_used ? '（AI 分析）' : '（模板）'))
    await loadReports()
    await openReportDetail({ kind: 'single', id: data.report_id })
  } catch (e) {
    ElMessage.error(e.message || '生成单张报告失败')
  } finally {
    reportSingleLoading.value = false
  }
}

async function openReportDetail(row) {
  if (!row) return
  reportDetailLoading.value = true
  try {
    const res = await fetch('/api/reports/' + row.kind + '/' + row.id)
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || '报告不存在')
    reportDetail.value = await res.json()
  } catch (e) {
    reportDetail.value = null
    ElMessage.error(e.message || '报告读取失败')
  } finally {
    reportDetailLoading.value = false
  }
}

async function removeReport(row) {
  if (!row) return
  try {
    const res = await fetch('/api/reports/' + row.kind + '/' + row.id, { method: 'DELETE' })
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || '删除失败')
    ElMessage.success('已删除' + (row.kind === 'batch' ? '批次报告' : '单张报告'))
    if (reportDetail.value && reportDetail.value.kind === row.kind
        && reportDetail.value.id === row.id) {
      reportDetail.value = null
    }
    await loadReports()
  } catch (e) {
    ElMessage.error(e.message || '删除报告失败')
  }
}

function regenerateReport(row) {
  if (!row) return
  if (row.kind === 'batch') {
    reportBatchId.value = row.batch_id
    generateBatchReportFor(row.batch_id)
  } else {
    reportRecordId.value = row.record_id
    generateSingleReportFor(row.record_id)
  }
}

function openReportPdf(row) {
  if (!row) return
  window.open('/api/reports/' + row.kind + '/' + row.id + '/pdf', '_blank')
}

function downloadReportMd() {
  const row = reportDetail.value
  if (!row || !row.markdown) return
  const blob = new Blob([row.markdown], { type: 'text/markdown;charset=utf-8' })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = 'crimp_report_' + row.kind + '_' + row.id + '.md'
  a.click()
  URL.revokeObjectURL(a.href)
}

// 报告复核：批次报告 → 打开该批次逐张复核；单张报告 → 回看原始检测记录
function reviewReportBatch(row) {
  if (!row || !row.batch_id) return
  openDbBatchReview(row.batch_id, row.title)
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

// 导出 PDF：正文每样一行缩略图，离线也能看
function downloadReportPdf() {
  if (!reportPreviewBatchId.value) return
  const a = document.createElement('a')
  a.href = '/api/report/' + reportPreviewBatchId.value + '/pdf'
  a.download = 'crimp_report_' + reportPreviewBatchId.value + '.pdf'
  a.click()
}

onMounted(() => { window.addEventListener('keydown', onKeydown); loadBatches(); loadAiConfig(); loadRuleCards(); loadFeatures(); loadRecords(); loadHealth(); loadStats(); tryRestoreBatch() })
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
      // 默认选中第一个型号，右侧限值表直接有内容可看
      if (!ruleCards.value.some(c => c.article === selectedCardArticle.value)) {
        selectedCardArticle.value = ruleCards.value.length ? ruleCards.value[0].article : ''
      }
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
      // 自动把第一张灌进主画布, 方便直接 ◀ ▶ 翻页
      if (batch.value.samples?.length) {
        mainBatchIdx.value = -1
        batchMainGo(0)
      }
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
  reviewIndex.value = -1
  reviewOpen.value = true
  // 只高亮第一项, 不自动触发 pickReviewSample
  // (之前用 setTimeout 自动加载第一张会和用户手动点击并发冲突,
  //  造成一闪而过永远选第一张的 bug)
  if (reviewEditableIdxes.value.length) {
    reviewIndex.value = reviewEditableIdxes.value[0]
  }
}

// 从 AI 抽屉的批次管理列表打开历史批次复核: 走 db 接口加载样本列表,
// 后端重启后 _BATCHES 没了也能复核。改完保存会写回该 db 批次。
async function openDbBatchReview(id, name) {
  reviewMode.value = 'db'
  reviewBatchId.value = ''
  reviewDbBatchId.value = id
  reviewList.value = []
  reviewIndex.value = -1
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
    // 列表加载完只高亮第一项, 不自动触发 pick
    if (reviewEditableIdxes.value.length) {
      reviewIndex.value = reviewEditableIdxes.value[0]
    }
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
    // (后端没找到结果图/原图时 data.image 会是空串, 下面按空图处理, 不拿空串去 fetch)
    let blob = null
    let ext = 'jpg'
    if (data.image && data.image.startsWith('data:image/')) {
      blob = await (await fetch(data.image)).blob()
      ext = (data.image.split('data:image/')[1] || 'jpeg').split(';')[0]
      origFile.value = new File([blob], data.sample + '.' + (ext === 'jpeg' ? 'jpg' : ext))
    } else {
      origFile.value = null
    }
    // 灌进 result.value, 复用主区已有的轮廓编辑器。
    // 后端已返回带指标线的结果图 + 判定卡(含偏移倾向), 所以点进来就能看到线和结论,
    // 不必先点"编辑轮廓"再触发重测。
    result.value = {
      sample: data.sample, image: data.image,
      measures: data.measures || [], status: data.status,
      time_cost: { detect_s: 0, measure_s: 0 }, error: null,
      outer: data.outer, inner: data.inner,
      calibration: data.calibration || null,
      structured_judgment: data.structured_judgment || null,
      evidence: data.evidence || [],
      // 同 581 行: 复核调出的样本保存到批次时要带上原图, 报告才有缩略图
      file_path: data.file_path || data.image_path || '',
      image_hash: data.image_hash || '',
    }
    editOuter.value = data.outer ? JSON.parse(JSON.stringify(data.outer)) : null
    editInner.value = data.inner ? JSON.parse(JSON.stringify(data.inner)) : null
    editing.value = false
    lastGood.value = null
    // 改完点"保存到批次"时自动走 batch_id 模式, 写回这个 DB 批次的同 sample
    currentBatchId.value = reviewDbBatchId.value
    batchNameInput.value = ''
    errorMsg.value = ''
    // 同步当前索引, 高亮列表项
    const idx = reviewList.value.findIndex(s => s.sample === data.sample)
    if (idx >= 0) reviewIndex.value = idx
    reviewOpen.value = false
    ElMessage.success('已调出 ' + data.sample + ', 指标线与判定结果已显示; 需要改轮廓点"编辑轮廓"')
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
  <div class="page" :class="{ 'page-fill': activeNav === 'chat' || activeNav === 'report' }">
    <header class="topbar">
      <div class="brand">
        <div class="brand-main"><span class="brand-logo">◈</span>CrimpVision</div>
        <div class="brand-sub">PRECISION CRIMP INSPECTION SYSTEM</div>
      </div>
      <div class="status-cluster">
        <el-radio-group v-model="imgsz" size="small" class="imgsz-toggle">
          <el-radio-button :value="640">快</el-radio-button>
          <el-radio-button :value="1024">细</el-radio-button>
        </el-radio-group>
        <span class="status-chip" :class="sysOnline ? 'on' : 'off'">
          <i class="dot"></i>{{ sysOnline ? 'SYSTEM ONLINE' : 'SYSTEM OFFLINE' }}
        </span>
        <span class="status-chip"><i class="dot model"></i>YOLO SEG</span>
        <span class="status-chip" :class="aiConfigOk ? 'on' : 'off'">
          <i class="dot"></i>AI COPILOT{{ aiConfigOk ? '' : ' 无密钥' }}
        </span>
        <el-button type="primary" plain class="ai-quick" @click="switchNav('chat')">
          AI 智能问答
        </el-button>
      </div>
    </header>

    <el-alert v-if="errorMsg" :title="errorMsg" type="error" show-icon closable
              @close="errorMsg = ''" class="err" />

    <div class="layout">
      <aside class="sidebar">
        <div class="side-label">检测工作台</div>
        <div class="nav-item" :class="{ active: activeNav === 'single' }" @click="switchNav('single')">单图检测</div>
        <div class="nav-item" :class="{ active: activeNav === 'batch' }" @click="switchNav('batch')">批量检测</div>
        <div class="nav-item" :class="{ active: activeNav === 'history' }" @click="switchNav('history')">历史记录</div>
        <div class="nav-item" :class="{ active: activeNav === 'stats' }" @click="switchNav('stats')">数据面板</div>
        <div class="side-label">数据管理</div>
        <div class="nav-item" :class="{ active: activeNav === 'data' }" @click="switchNav('data')">规格书与限值</div>
        <div class="side-label">质量护栏</div>
        <div class="nav-item" :class="{ active: activeNav === 'trace' }" @click="switchNav('trace')">检测追溯</div>
        <div class="nav-item" :class="{ active: activeNav === 'regression' }" @click="switchNav('regression')">固定回归</div>
        <div class="side-label">AI 智能辅助</div>
        <div class="nav-item" :class="{ active: activeNav === 'chat' }" @click="switchNav('chat')">AI 智能问答</div>
        <div class="nav-item" :class="{ active: activeNav === 'report' }" @click="switchNav('report')">诊断报告</div>
      </aside>
      <main class="content">
        <section v-show="activeNav === 'single'" class="view">
          <div class="toolbar">
            <el-upload drag :auto-upload="false" :show-file-list="false"
                       accept=".jpg,.jpeg,.png,.bmp" :on-change="onFileChange"
                       :disabled="analyzing || editing">
              <el-button type="primary" :loading="analyzing">
                {{ analyzing ? '检测中…' : '上传图片检测' }}
              </el-button>
            </el-upload>
            <el-select v-model="batchArticle" class="single-article"
                       placeholder="端子型号（按规格限值判定）"
                       clearable filterable allow-create default-first-option
                       size="small" :disabled="analyzing || editing">
              <el-option v-for="c in ruleCards" :key="c.article"
                         :label="c.article + (c.limits_ready ? '' : '（限值未就绪）')"
                         :value="c.article" :disabled="!c.limits_ready" />
            </el-select>
            <span class="toolbar-hint">上传压接截面原图 → 自动完成 YOLO 检测、尺寸测量与 AI 复核；选型号按该规格（mm）判定，留空则用全局限值</span>
          </div>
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
            <div v-if="result" class="result-wrap"
                 :class="{ 'result-nav': batchShowMainNav }">
              <!-- 主画布翻页 ◀ (批量完成时显) -->
              <el-button v-if="batchShowMainNav"
                         class="nav-btn nav-prev" circle size="large"
                         :disabled="mainBatchIdx <= 0"
                         @click="batchMainPrev">
                ◀
              </el-button>
              <el-image :src="result.image" fit="contain" class="result-img" />
              <!-- 主画布翻页 ▶ -->
              <el-button v-if="batchShowMainNav"
                         class="nav-btn nav-next" circle size="large"
                         :disabled="mainBatchIdx >= (batch.samples?.length||1) - 1"
                         @click="batchMainNext">
                ▶
              </el-button>
              <!-- 进度小徽章 -->
              <div v-if="batchShowMainNav" class="nav-progress">
                {{ batchMainProgress }}
              </div>
              <div v-if="batchShowMainNav && batchCurrentSampleName" class="nav-sample">
                {{ batchCurrentSampleName }}
              </div>
            </div>
            <!-- 空态: 整块虚线拖拽区(可点击选图, 可拖图), 替代原来单薄的小 empty -->
            <el-upload v-else drag class="empty-drop" :auto-upload="false"
                       :show-file-list="false" accept=".jpg,.jpeg,.png,.bmp"
                       :on-change="onFileChange" :disabled="analyzing || editing">
              <div class="empty-inner">
                <svg class="empty-icon" viewBox="0 0 64 64" width="58" height="58" fill="none">
                  <path d="M32 10 L32 38 M22 27 L32 38 L42 27" stroke="#1d63e0" stroke-width="3.5"
                        stroke-linecap="round" stroke-linejoin="round" />
                  <rect x="10" y="42" width="44" height="10" rx="4" stroke="#1d63e0"
                        stroke-width="3" fill="#e8f0fe" />
                </svg>
                <div class="empty-title">拖拽压接截面原图到此处，或点击选择</div>
                <div class="empty-sub">支持 JPG / PNG / BMP · 自动完成 YOLO 检测 → 尺寸测量 → AI 复核</div>
                <div class="empty-steps">
                  <span class="empty-step">① 上传原图</span>
                  <span class="empty-step">② 轮廓检出</span>
                  <span class="empty-step">③ 尺寸测量</span>
                  <span class="empty-step">④ AI 复核 · 人工确认</span>
                </div>
              </div>
            </el-upload>
          </template>
        </el-card>
      </el-col>
      <el-col :span="8">
        <el-card shadow="never" class="measure-card">
          <template #header>
            <div class="measure-head">
              <span>测量结果</span>
              <span class="measure-sub">MEASUREMENT RESULT</span>
            </div>
          </template>
          <el-empty v-if="!result" description="暂无结果" :image-size="60" />
          <template v-else>
            <el-alert v-if="result.reused" type="success" :closable="false" show-icon
                      class="reuse-hint">
              已复用上次编辑保存的轮廓{{ result.reused.from_batch ? '（来自批次：' + result.reused.from_batch + '）' : '' }}，未重新跑检测
            </el-alert>
            <div class="m-head">
              <span class="sample-id">{{ result.sample }}</span>
              <el-tag :type="result.status === 'ok' ? 'success' : 'warning'" size="small">{{ result.status }}</el-tag>
            </div>
            <div class="m-grid">
              <div class="m-cell" v-for="n in ['Ch', 'Cw', 'αw', 'La', 'Bt']" :key="n">
                <span class="m-name">{{ NAME_TEXT[n] }}</span>
                <b class="m-val">{{ fmtVal(n) }}</b>
                <span v-if="passMark(mmap[n])" :class="['pass-mark', passMark(mmap[n]).cls]">
                  {{ passMark(mmap[n]).icon }} {{ passMark(mmap[n]).text }}
                </span>
              </div>
              <div class="m-cell m-status">
                <span class="m-name">状态</span>
                <b class="m-val" :class="overallCls">{{ overallText }}</b>
              </div>
            </div>
            <div class="m-meta">
              <span v-if="result.calibration">比例尺 {{ result.calibration.mm_per_pixel }} mm/px
                (本图 Bt {{ result.calibration.bt_px }}px → {{ result.calibration.base_mm }}mm)</span>
              <el-tag v-else type="info" size="small">未标定, 长度项为像素</el-tag>
              <span>耗时 检测 {{ result.time_cost.detect_s }}s · 测量 {{ result.time_cost.measure_s }}s</span>
            </div>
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
        <el-card v-if="result && result.measures && result.measures.length"
                 shadow="never" class="so-card">
          <template #header>
            <span>AI 复核（第二意见）</span>
            <el-tag size="small" type="info" class="so-head-tag">建议仅供参考</el-tag>
          </template>
          <el-alert type="warning" :closable="false" show-icon class="so-redline">
            AI 只提供参考建议，<b>不会自动修改 Pass/Fail</b>，最终结果由人工决定
          </el-alert>
          <div class="so-controls">
            <el-switch v-model="vlmEnabled" :disabled="!vlmServerOn" size="small" />
            <span class="so-switch-label">
              外部视觉 AI{{ vlmServerOn ? '（发送脱敏图，默认关闭）' : '（服务端未启用）' }}
            </span>
            <el-button type="primary" plain size="small" :loading="soLoading"
                       @click="requestSecondOpinion(vlmEnabled)">二诊</el-button>
          </div>
          <p v-if="vlmEnabled && !vlmServerOn" class="so-hint">
            需在后端 workbench/backend/ai/local.env 设置 CRIMP_VLM_SECOND_OPINION=1 并重启
          </p>
          <div v-if="soData" class="so-body">
            <div class="so-block">
              <div class="so-block-head">
                <el-tag :type="soData.local.verdict === 'agree' ? 'success' : 'warning'" size="small">
                  {{ soData.local.verdict === 'agree' ? '本地规则 · 同意' : '本地规则 · 存疑' }}
                </el-tag>
                <span class="so-summary">{{ soData.local.summary }}</span>
              </div>
              <ul v-if="soData.local.regions.length" class="so-regions">
                <li v-for="(r, i) in soData.local.regions" :key="'lr' + i"
                    :class="'so-r so-r-' + r.level">
                  <b>{{ r.label }}</b>：{{ r.reason }}
                </li>
              </ul>
              <ul v-if="soData.local.suggestions.length" class="so-sug">
                <li v-for="(s, i) in soData.local.suggestions" :key="'ls' + i">{{ s }}</li>
              </ul>
            </div>
            <div v-if="soData.vlm" class="so-block so-vlm">
              <div class="so-block-head">
                <el-tag :type="soData.vlm.verdict === 'agree' ? 'success' : 'warning'" size="small">
                  {{ soData.vlm.verdict === 'agree' ? '视觉 AI · 同意' : '视觉 AI · 存疑' }}
                </el-tag>
                <span class="so-summary">{{ soData.vlm.model }}</span>
              </div>
              <ul v-if="soData.vlm.regions.length" class="so-regions">
                <li v-for="(r, i) in soData.vlm.regions" :key="'vr' + i" class="so-r so-r-watch">
                  <b>{{ r.label }}</b>：{{ r.reason }}
                </li>
              </ul>
              <p v-else class="so-hint">模型未指出额外关注区域</p>
              <ul class="so-sug">
                <li v-for="(s, i) in soData.vlm.suggestions" :key="'vs' + i">{{ s }}</li>
              </ul>
            </div>
            <el-alert v-if="soData.vlm_error" type="error" :closable="false" show-icon>
              <template #title>视觉 AI 不可用：{{ soData.vlm_error.detail || soData.vlm_error.reason }}</template>
            </el-alert>
          </div>
          <p v-else class="so-hint">
            测量出现 ✗ 时自动出本地规则复核；也可随时点「二诊」。打开外部视觉 AI 会发送脱敏后的图片（无文字、无文件名）。
          </p>
          <el-divider content-position="left" class="rv-divider">人工确认结果</el-divider>
          <div class="rv-controls">
            <el-radio-group v-model="humanResult" size="small" :disabled="reviewSavedId > 0">
              <el-radio-button value="ok">OK 合格</el-radio-button>
              <el-radio-button value="ng">NG 不合格</el-radio-button>
            </el-radio-group>
            <el-button type="primary" size="small" :loading="reviewSaving"
                       :disabled="reviewSavedId > 0" @click="submitReview">
              {{ reviewSavedId > 0 ? '已入库 #' + reviewSavedId : '提交入库' }}
            </el-button>
          </div>
          <p class="so-hint">
            以人工判定为最终结果入库；算法判定与 AI 意见一并留档，供历史追溯与误判统计。
          </p>
        </el-card>
      </el-col>
    </el-row>
          <!-- P5：结构化判定卡 + E1–E5 证据卡（响应未带这两个字段时不渲染） -->
          <template v-if="result && (result.structured_judgment || (result.evidence && result.evidence.length))">
            <JudgmentCard v-if="result.structured_judgment" :judgment="result.structured_judgment"
                          :run-id="result.run_id || ''"
                          :fingerprint="result.condition_fingerprint || ''" />
            <EvidenceCards v-if="result.evidence && result.evidence.length"
                           :cards="result.evidence" />
          </template>
        </section>

        <!-- 批量检测 -->
        <section v-show="activeNav === 'batch'" class="view">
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
        </section>

        <!-- 历史记录 -->
        <section v-show="activeNav === 'history'" class="view">
    <el-card shadow="never" class="records-card">
      <template #header>
        <div class="records-head">
          <span>历史确认记录</span>
          <el-button size="small" plain :loading="recLoading" @click="loadRecords">刷新</el-button>
        </div>
      </template>
      <div class="rec-stats">
        <div class="rec-stat"><b>{{ recStats.total }}</b><span>总记录</span></div>
        <div class="rec-stat st-ok"><b>{{ recStats.ok }}</b><span>人工 OK</span></div>
        <div class="rec-stat st-ng"><b>{{ recStats.ng }}</b><span>人工 NG</span></div>
        <div class="rec-stat st-mis"><b>{{ recStats.mismatch }}</b><span>算法被改判</span></div>
      </div>
      <el-table :data="records" size="small" stripe v-loading="recLoading"
                empty-text="还没有人工确认记录" class="rec-table">
        <el-table-column label="图" width="70">
          <template #default="{ row }">
            <el-image v-if="row.has_image" :src="recordImageUrl(row.id)"
                      :preview-src-list="[recordImageUrl(row.id)]"
                      preview-teleported fit="cover"
                      class="rec-thumb" />
            <span v-else class="rec-no-img">无图</span>
          </template>
        </el-table-column>
        <el-table-column prop="id" label="#" width="52" />
        <el-table-column prop="created_at" label="确认时间" width="160" />
        <el-table-column prop="article" label="型号" width="110">
          <template #default="{ row }">{{ row.article || '–' }}</template>
        </el-table-column>
        <el-table-column label="Ch" width="72">
          <template #default="{ row }">{{ cellOrDash(row.ch) }}</template>
        </el-table-column>
        <el-table-column label="Cw" width="72">
          <template #default="{ row }">{{ cellOrDash(row.cw) }}</template>
        </el-table-column>
        <el-table-column label="αw" width="64">
          <template #default="{ row }">{{ cellOrDash(row.aw) }}</template>
        </el-table-column>
        <el-table-column label="算法" width="76">
          <template #default="{ row }">
            <el-tag :type="resultTagType(row.algorithm_result)" size="small">
              {{ resultText(row.algorithm_result) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column label="人工最终" width="84">
          <template #default="{ row }">
            <el-tag :type="resultTagType(row.human_result)" size="small" effect="dark">
              {{ resultText(row.human_result) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column label="改判" width="70">
          <template #default="{ row }">
            <el-tag v-if="row.mismatch" type="warning" size="small">不一致</el-tag>
            <span v-else class="rec-same">一致</span>
          </template>
        </el-table-column>
        <el-table-column label="操作" width="80">
          <template #default="{ row }">
            <el-button size="small" link type="primary" @click="openRecord(row.id)">详情</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>
        </section>

        <!-- 数据面板 -->
        <section v-show="activeNav === 'stats'" class="view">
          <div class="stats-title">
            <span class="stats-title-main">数据面板</span>
            <span class="stats-title-sub">DATA DASHBOARD</span>
            <el-button size="small" plain class="stats-refresh" @click="loadStats">
              刷新
            </el-button>
          </div>
          <StatsPanel v-if="statsData" :stats="statsData" />
          <el-empty v-else description="暂无统计数据，先跑一次检测并人工确认" />
        </section>

        <!-- 数据管理：只负责规格书与规格限值 -->
        <section v-show="activeNav === 'data'" class="view">
          <div class="stats-title">
            <span class="stats-title-main">数据管理</span>
            <span class="stats-title-sub">SPECIFICATION &amp; LIMITS</span>
          </div>
          <el-row :gutter="16">
            <el-col :span="10">
              <el-card shadow="never">
                <template #header>规格书管理</template>
                <el-upload :show-file-list="false" :auto-upload="true"
                           :http-request="uploadRuleCard"
                           accept=".jpg,.jpeg,.png,.bmp" :disabled="batchBusy">
                  <el-button :loading="uploadingCard">上传规格书（自动建档 + 生成限值）</el-button>
                </el-upload>
                <p class="ai-hint">支持 型号名.jpg/png；上传后自动识别限值，单图检测、批量检测与报告都按该型号限值判定</p>
                <ul v-if="ruleCards.length" class="rc-list">
                  <li v-for="c in ruleCards" :key="c.article"
                      :class="['rc-item', 'rc-selectable', { active: selectedCardArticle === c.article }]"
                      @click="selectedCardArticle = c.article">
                    <span class="rc-name">{{ c.article }}</span>
                    <el-tag :type="c.limits_ready ? 'success' : 'warning'" size="small">
                      {{ c.limits_ready ? '限值就绪' : '限值未就绪' }}
                    </el-tag>
                  </li>
                </ul>
                <p v-else class="empty-hint">还没有规格书卡片</p>
              </el-card>
            </el-col>
            <el-col :span="14">
              <el-card shadow="never">
                <template #header>
                  <div class="limits-head">
                    <span>规格限值管理</span>
                    <span class="measure-sub">SPEC LIMITS</span>
                  </div>
                </template>
                <template v-if="selectedCard">
                  <div class="limits-article">
                    <b>{{ selectedCard.article }}</b>
                    <el-tag size="small" effect="plain">{{ selectedCard.unit || '单位未记录' }}</el-tag>
                  </div>
                  <el-table :data="cardLimitRows" size="small" border class="limits-table">
                    <el-table-column prop="label" label="指标" width="150" />
                    <el-table-column prop="lower" label="下限" align="center" />
                    <el-table-column prop="upper" label="上限" align="center" />
                    <el-table-column prop="unit" label="单位" width="90" align="center" />
                  </el-table>
                  <p v-if="selectedCard.base_thickness_mm" class="ai-hint">
                    基材厚度标称值：{{ selectedCard.base_thickness_mm }} mm（用于长度项的像素→毫米标定）
                  </p>
                  <p class="ai-hint">
                    限值来自上传规格书的自动识别；判定始终在服务端按限值执行，页面只做展示。
                  </p>
                </template>
                <el-empty v-else description="选择左侧型号查看规格限值" :image-size="60" />
              </el-card>
            </el-col>
          </el-row>
        </section>

        <!-- AI 智能问答：独立整页，聊天区占满可用宽高 -->
        <section v-show="activeNav === 'chat'" class="view view-chat">
          <div class="chat-page">
            <el-card shadow="never" class="chat-head-card">
              <div class="chat-head">
                <div class="chat-head-left">
                  <div class="page-title">
                    <span class="page-title-main">AI 智能问答</span>
                    <span class="page-title-sub">AI QUALITY ASSISTANT</span>
                  </div>
                  <div class="chat-status">
                    <el-tag :type="aiConfigOk ? 'success' : 'info'" size="small" effect="light">
                      {{ aiConfigOk ? 'AI 助手在线 · 大模型已配置' : 'AI 助手在线 · 关键词模式（无密钥）' }}
                    </el-tag>
                    <el-tag :type="sysOnline ? 'success' : 'danger'" size="small" effect="plain">
                      {{ sysOnline ? '后端在线' : '后端离线' }}
                    </el-tag>
                  </div>
                </div>
                <div class="chat-batch-box">
                  <el-select v-model="currentBatchId" clearable size="small"
                             class="chat-batch-select" placeholder="选择检测批次（可选）"
                             @change="onChatBatchChange">
                    <el-option v-for="b in batches" :key="b.id"
                               :label="b.name + ' (' + b.sample_count + '样)'" :value="b.id" />
                  </el-select>
                  <div v-if="chatBatchInfo" class="chat-batch-meta">
                    批次时间 {{ chatBatchInfo.created_at }} · 样本 {{ chatBatchInfo.sample_count }} 个
                    · 超标 {{ chatBatchInfo.failed_samples }} 个
                  </div>
                  <div v-else class="chat-batch-meta">
                    未指定批次：AI 将基于全部历史检测记录回答
                  </div>
                </div>
              </div>
            </el-card>

            <div ref="chatStreamEl" class="chat-stream">
              <div v-if="!chatMessages.length" class="chat-empty">
                <div class="chat-empty-title">向 AI 提问当前批次的检测结果</div>
                <div class="chat-empty-sub">
                  回答基于数据库里的真实检测数据（不是模拟数据）；可指定批次，也可直接问全部历史记录。
                </div>
                <div class="chat-suggest">
                  <button class="chat-chip" @click="askQuick('这批哪些指标超标？')">这批哪些指标超标？</button>
                  <button class="chat-chip" @click="askQuick('CWM 的中位数是多少？')">CWM 的中位数是多少？</button>
                  <button class="chat-chip" @click="askQuick('这批的整体判定情况如何？')">这批整体判定如何？</button>
                </div>
              </div>
              <div v-for="(msg, i) in chatMessages" :key="i" :class="['chat-msg', msg.role]">
                <div v-if="msg.role === 'assistant'" class="chat-avatar">AI</div>
                <div class="chat-bubble">
                  <div v-if="msg.role === 'assistant'" class="md-body" v-html="mdToHtml(msg.content)"></div>
                  <template v-else>{{ msg.content }}</template>
                </div>
                <div v-if="msg.role === 'user'" class="chat-avatar user">我</div>
              </div>
              <div v-if="chatBusy" class="chat-msg assistant">
                <div class="chat-avatar">AI</div>
                <div class="chat-bubble chat-thinking">思考中…</div>
              </div>
            </div>

            <div class="chat-composer">
              <el-input v-model="chatInput" type="textarea" :rows="3" resize="none"
                        class="chat-input" :disabled="chatBusy"
                        placeholder="问：这批哪些指标超标？/ CWM 中位数多少？"
                        @keydown.enter.exact.prevent="sendChat" />
              <el-button type="primary" size="large" class="chat-send"
                         :loading="chatBusy" @click="sendChat">发送</el-button>
            </div>
            <p class="chat-composer-hint">
              Enter 发送 · Shift + Enter 换行 · 数字由程序写入，AI 只做定性分析
            </p>
          </div>
        </section>

        <!-- 诊断报告：批次报告 + 单张报告统一管理 -->
        <section v-show="activeNav === 'report'" class="view view-report">
          <div class="report-page">
            <el-card shadow="never" class="report-gen-card">
              <template #header>
                <div class="report-gen-head">
                  <div class="page-title">
                    <span class="page-title-main">诊断报告</span>
                    <span class="page-title-sub">DIAGNOSTIC REPORT CENTER</span>
                  </div>
                  <el-radio-group v-model="reportTab" size="small" @change="onReportTabChange">
                    <el-radio-button value="batch">批次报告</el-radio-button>
                    <el-radio-button value="single">单张报告</el-radio-button>
                  </el-radio-group>
                </div>
              </template>

              <div v-if="reportTab === 'batch'" class="gen-body">
                <div class="gen-list">
                  <div class="gen-list-head">
                    批次管理 <span class="gen-count">（{{ batches.length }} 批）</span>
                  </div>
                  <ul v-if="batches.length" class="batch-list gen-scroll">
                    <li v-for="b in batches" :key="b.id"
                        :class="['batch-item', 'gen-item', { active: reportBatchId === b.id }]"
                        @click="selectReportBatch(b)">
                      <div class="batch-item-info">
                        <div class="batch-item-name" :title="b.name">{{ b.name }}</div>
                        <div class="batch-item-meta">
                          {{ b.created_at }} · {{ b.sample_count }} 样 · 超标 {{ b.failed_samples }}
                        </div>
                      </div>
                      <el-button type="warning" size="small" plain
                                 :disabled="!b.sample_count"
                                 @click.stop="openDbBatchReview(b.id, b.name)">复核</el-button>
                      <el-popconfirm title="确认删除？该批次的样本/指标/报告都会一起删掉，不可恢复"
                                     confirm-button-text="删除" cancel-button-text="取消"
                                     confirm-button-type="danger" width="240"
                                     @confirm="deleteBatch(b.id, b.name)">
                        <template #reference>
                          <el-button type="danger" size="small" plain @click.stop>删除</el-button>
                        </template>
                      </el-popconfirm>
                    </li>
                  </ul>
                  <div v-else class="empty-hint">尚无入库批次；先在单图检测 / 批量检测里保存样本</div>
                </div>
                <div class="gen-action">
                  <div class="gen-action-title">批次诊断报告</div>
                  <template v-if="reportBatchInfo">
                    <div class="gen-kv"><span>批次</span><b>{{ reportBatchInfo.name }}</b></div>
                    <div class="gen-kv"><span>批次时间</span><b>{{ reportBatchInfo.created_at }}</b></div>
                    <div class="gen-kv"><span>样本数量</span><b>{{ reportBatchInfo.sample_count }} 个</b></div>
                    <div class="gen-kv"><span>超标样本</span><b>{{ reportBatchInfo.failed_samples }} 个</b></div>
                    <el-button type="primary" class="gen-btn" :loading="reportGenLoading"
                               :disabled="!reportBatchInfo.sample_count"
                               @click="generateBatchReportFor(reportBatchInfo.id)">
                      生成诊断报告
                    </el-button>
                    <p class="ai-hint">报告关联该批次及其全部检测记录；重复生成会新增一份，旧报告保留。</p>
                  </template>
                  <div v-else class="empty-hint">从左侧选择一个批次</div>
                </div>
              </div>

              <div v-else class="gen-body">
                <div class="gen-list">
                  <div class="gen-list-head">
                    单图检测记录 <span class="gen-count">（{{ records.length }} 条）</span>
                    <el-button size="small" plain :loading="recLoading" @click="loadRecords">刷新</el-button>
                  </div>
                  <ul v-if="records.length" class="batch-list gen-scroll">
                    <li v-for="r in records" :key="r.id"
                        :class="['batch-item', 'gen-item', { active: reportRecordId === r.id }]"
                        @click="selectSingleRecord(r)">
                      <el-image v-if="r.has_image" :src="recordImageUrl(r.id)" fit="cover"
                                class="gen-thumb">
                        <template #error>
                          <span class="gen-thumb-fallback">无图</span>
                        </template>
                      </el-image>
                      <span v-else class="gen-thumb gen-thumb-empty">无图</span>
                      <div class="batch-item-info">
                        <div class="batch-item-name">记录 #{{ r.id }} · {{ r.article || '未指定型号' }}</div>
                        <div class="batch-item-meta">
                          {{ r.created_at }} · 算法 {{ resultText(r.algorithm_result) }}
                          · 人工 {{ resultText(r.human_result) }}
                        </div>
                      </div>
                    </li>
                  </ul>
                  <div v-else class="empty-hint">还没有单图人工确认记录</div>
                </div>
                <div class="gen-action">
                  <div class="gen-action-title">单张诊断报告</div>
                  <template v-if="reportRecordInfo">
                    <div class="gen-kv"><span>记录编号</span><b>#{{ reportRecordInfo.id }}</b></div>
                    <div class="gen-kv"><span>检测时间</span><b>{{ reportRecordInfo.created_at }}</b></div>
                    <div class="gen-kv"><span>端子型号</span><b>{{ reportRecordInfo.article || '未指定（全局限值）' }}</b></div>
                    <div class="gen-kv"><span>人工判定</span><b>{{ resultText(reportRecordInfo.human_result) }}</b></div>
                    <el-button type="primary" class="gen-btn" :loading="reportSingleLoading"
                               @click="generateSingleReportFor(reportRecordInfo.id)">
                      生成单张报告
                    </el-button>
                    <p class="ai-hint">单张报告只关联这条检测记录，不会归入任何批次。</p>
                  </template>
                  <div v-else class="empty-hint">从左侧选择一条单图检测记录</div>
                </div>
              </div>
            </el-card>

            <div class="report-body">
              <el-card shadow="never" class="report-list-card">
                <template #header>
                  <div class="report-list-head">
                    <span>历史报告</span>
                    <el-button size="small" plain :loading="reportListLoading" @click="loadReports">刷新</el-button>
                  </div>
                </template>
                <el-radio-group v-model="reportFilter" size="small" class="report-filter">
                  <el-radio-button value="all">全部 {{ reportCounts.all }}</el-radio-button>
                  <el-radio-button value="batch">批次 {{ reportCounts.batch }}</el-radio-button>
                  <el-radio-button value="single">单张 {{ reportCounts.single }}</el-radio-button>
                </el-radio-group>
                <ul v-if="filteredReports.length" class="report-list">
                  <li v-for="r in filteredReports" :key="reportRowKey(r)"
                      :class="['report-item', { active: reportDetail && reportDetail.kind === r.kind && reportDetail.id === r.id }]"
                      @click="openReportDetail(r)">
                    <div class="report-item-top">
                      <span class="report-item-title" :title="r.title">{{ r.title }}</span>
                      <el-tag size="small" effect="plain"
                              :type="r.kind === 'batch' ? 'primary' : 'success'">
                        {{ r.type_label }}
                      </el-tag>
                    </div>
                    <div class="report-item-meta">
                      <span>检测 {{ r.detected_at || '—' }}</span>
                      <span> · 生成 {{ r.generated_at }}</span>
                    </div>
                    <div class="report-item-meta">
                      <span v-if="r.kind === 'batch'">样本 {{ r.sample_count }} 个</span>
                      <span v-else>型号 {{ r.article || '未指定' }}</span>
                    </div>
                    <div class="report-item-foot">
                      <span class="report-status">● {{ r.status }}</span>
                      <span>{{ r.llm_used ? 'AI 分析' : '模板生成' }}</span>
                    </div>
                  </li>
                </ul>
                <el-empty v-else description="暂无历史报告" :image-size="60" />
              </el-card>

              <el-card shadow="never" class="report-detail-card" v-loading="reportDetailLoading">
                <template #header>
                  <div class="report-detail-head">
                    <span class="report-detail-title">
                      {{ reportDetail ? reportDetail.title : '报告详情' }}
                    </span>
                    <div v-if="reportDetail" class="report-detail-actions">
                      <el-button size="small" @click="openReportPdf(reportDetail)">下载 PDF</el-button>
                      <el-button size="small" @click="downloadReportMd">下载 Markdown</el-button>
                      <el-button size="small" type="warning" plain
                                 @click="regenerateReport(reportDetail)">重新生成</el-button>
                      <el-button v-if="reportDetail.kind === 'batch'" size="small" plain
                                 @click="reviewReportBatch(reportDetail)">复核样本</el-button>
                      <el-button v-else size="small" plain
                                 @click="openRecord(reportDetail.record_id)">复核原始记录</el-button>
                      <el-popconfirm title="确认删除这份报告？不会影响批次与样本数据"
                                     confirm-button-text="删除" cancel-button-text="取消"
                                     confirm-button-type="danger" width="240"
                                     @confirm="removeReport(reportDetail)">
                        <template #reference>
                          <el-button size="small" type="danger" plain>删除</el-button>
                        </template>
                      </el-popconfirm>
                    </div>
                  </div>
                </template>
                <template v-if="reportDetail">
                  <div v-if="reportDetail.kind === 'single' && reportDetail.record
                              && reportDetail.record.has_image"
                       class="report-record-strip">
                    <el-image :src="recordImageUrl(reportDetail.record_id)" fit="contain"
                              class="report-record-img" preview-teleported
                              :preview-src-list="[recordImageUrl(reportDetail.record_id)]" />
                    <div class="report-record-meta">
                      <span>记录 #{{ reportDetail.record_id }}</span>
                      <span>检测时间 {{ reportDetail.record.created_at }}</span>
                      <span>端子型号 {{ reportDetail.record.article || '未指定' }}</span>
                    </div>
                  </div>
                  <div class="report-md md-body" v-html="mdToHtml(reportDetail.markdown)"></div>
                </template>
                <el-empty v-else description="从左侧选择一份报告查看详情" :image-size="80" />
              </el-card>
            </div>
          </div>
        </section>

        <!-- 检测追溯 -->
        <section v-show="activeNav === 'trace'" class="view">
          <TraceView v-if="traceMounted" />
        </section>

        <!-- 固定回归 -->
        <section v-show="activeNav === 'regression'" class="view">
          <RegressionView v-if="regressionMounted" />
        </section>
      </main>
    </div>

    <!-- 底部结果条（问答页/报告页占满整屏，不显示） -->
    <footer v-if="activeNav !== 'chat' && activeNav !== 'report'" class="result-bar">
      <div class="rb-label">检测结果</div>
      <div class="rb-cell" v-for="n in ['Ch', 'Cw', 'αw', 'La', 'Bt']" :key="n">
        <span class="rb-name">{{ n }}</span>
        <b class="rb-val">{{ fmtVal(n) }}</b>
        <span v-if="passMark(mmap[n])" :class="['pass-mark', passMark(mmap[n]).cls]">{{ passMark(mmap[n]).icon }}</span>
      </div>
      <div class="rb-cell rb-status">
        <span class="rb-name">状态</span>
        <b class="rb-val" :class="overallCls">{{ overallText }}</b>
      </div>
    </footer>

    <!-- 确认记录详情：测量值 + 当时的 AI 意见（只读回看，不可改判） -->
    <el-dialog v-model="recDetailVisible" title="确认记录详情" width="720px">
      <div v-if="recDetail" class="rec-detail">
        <div class="rec-detail-head">
          <el-image v-if="recDetail.has_image" :src="recordImageUrl(recDetail.id)"
                    :preview-src-list="[recordImageUrl(recDetail.id)]"
                    preview-teleported fit="contain" class="rec-detail-img" />
          <el-descriptions :column="1" border size="small" class="rec-detail-meta">
            <el-descriptions-item label="编号">#{{ recDetail.id }}</el-descriptions-item>
            <el-descriptions-item label="确认时间">{{ recDetail.created_at }}</el-descriptions-item>
            <el-descriptions-item label="型号">{{ recDetail.article || '–' }}</el-descriptions-item>
            <el-descriptions-item label="算法判定">
              <el-tag :type="resultTagType(recDetail.algorithm_result)" size="small">
                {{ resultText(recDetail.algorithm_result) }}
              </el-tag>
            </el-descriptions-item>
            <el-descriptions-item label="人工最终">
              <el-tag :type="resultTagType(recDetail.human_result)" size="small" effect="dark">
                {{ resultText(recDetail.human_result) }}
              </el-tag>
              <el-tag v-if="recDetail.mismatch" type="warning" size="small" class="rec-mis-tag">
                与算法不一致
              </el-tag>
            </el-descriptions-item>
          </el-descriptions>
        </div>
        <el-table :data="recDetail.measures" size="small" border class="rec-detail-table">
          <el-table-column prop="name" label="指标" width="90" />
          <el-table-column label="数值" width="120">
            <template #default="{ row }">
              {{ row.value === null || row.value === undefined ? 'N/A' : row.value + ' ' + row.unit }}
            </template>
          </el-table-column>
          <el-table-column label="当时判定">
            <template #default="{ row }">
              <el-tag v-if="row.pass === 'pass'" type="success" size="small">合格</el-tag>
              <el-tag v-else-if="row.pass === 'fail'" type="danger" size="small">不合格</el-tag>
              <span v-else>未判</span>
            </template>
          </el-table-column>
        </el-table>
        <template v-if="recDetail.ai_opinion_obj">
          <el-divider content-position="left">当时的 AI 复核意见（仅留档）</el-divider>
          <div v-if="recDetail.ai_opinion_obj.local" class="so-block">
            <div class="so-block-head">
              <el-tag :type="recDetail.ai_opinion_obj.local.verdict === 'agree' ? 'success' : 'warning'" size="small">
                本地规则 · {{ verdictText(recDetail.ai_opinion_obj.local.verdict) }}
              </el-tag>
              <span class="so-summary">{{ recDetail.ai_opinion_obj.local.summary }}</span>
            </div>
            <ul v-if="recDetail.ai_opinion_obj.local.regions && recDetail.ai_opinion_obj.local.regions.length"
                class="so-regions">
              <li v-for="(r, i) in recDetail.ai_opinion_obj.local.regions" :key="'r' + i"
                  :class="'so-r so-r-' + r.level"><b>{{ r.label }}</b>：{{ r.reason }}</li>
            </ul>
          </div>
          <div v-if="recDetail.ai_opinion_obj.vlm" class="so-block so-vlm">
            <div class="so-block-head">
              <el-tag :type="recDetail.ai_opinion_obj.vlm.verdict === 'agree' ? 'success' : 'warning'" size="small">
                视觉 AI · {{ verdictText(recDetail.ai_opinion_obj.vlm.verdict) }}
              </el-tag>
              <span class="so-summary">{{ recDetail.ai_opinion_obj.vlm.model }}</span>
            </div>
            <ul v-if="recDetail.ai_opinion_obj.vlm.regions && recDetail.ai_opinion_obj.vlm.regions.length"
                class="so-regions">
              <li v-for="(r, i) in recDetail.ai_opinion_obj.vlm.regions" :key="'v' + i" class="so-r so-r-watch">
                <b>{{ r.label }}</b>：{{ r.reason }}
              </li>
            </ul>
          </div>
        </template>
        <el-alert v-else type="info" :closable="false" show-icon class="rec-no-ai">
          确认时未运行 AI 二诊，无 AI 意见留档
        </el-alert>
      </div>
    </el-dialog>

    <!-- 逐张复核: 列出本批所有图, 点某张调出原图+轮廓到主区编辑 -->
    <el-dialog v-model="reviewOpen" title="逐张复核 — 点某张调出编辑 / 或用 ← → 翻页" width="60%" top="8vh">
      <template #footer>
        <div class="review-footer">
          <el-button :disabled="reviewEditableIdxes.length<2 || reviewLoading" @click="reviewPrev">
            ◀ 上一张
          </el-button>
          <span class="review-progress">{{ reviewProgressText }}</span>
          <el-button :disabled="reviewEditableIdxes.length<2 || reviewLoading" @click="reviewNext">
            下一张 ▶
          </el-button>
          <span class="review-keyhint" v-if="reviewEditableIdxes.length>=2">（键盘 ← → 也可翻）</span>
          <span style="flex:1"></span>
          <el-button @click="reviewOpen = false">关闭</el-button>
        </div>
      </template>
      <div v-if="reviewLoading" class="empty-hint">加载中…</div>
      <div v-else-if="!reviewList.length" class="empty-hint">
        本批没有可复核的样本
      </div>
      <ul v-else class="review-list">
        <li v-for="(s, i) in reviewList" :key="s.sample"
            :class="['review-item',
                     { 'review-item-disabled': !s.outer },
                     { 'review-item-active': i === reviewIndex }]"
            @click="s.outer && pickReviewSample(s.sample)">
          <span class="review-name" :title="s.sample">{{ s.sample }}</span>
          <el-tag size="small" :type="reviewTagType(s.status)">{{ s.status }}</el-tag>
          <span v-if="!s.outer" class="review-hint">无轮廓,不可编辑</span>
        </li>
      </ul>
      <p class="ai-hint">
        选某张 → 主区直接显示带指标线的结果图和判定卡; 需要改轮廓点"编辑轮廓" → 完成编辑后自动写回。
      </p>
    </el-dialog>

    <!-- 诊断报告预览（PDF：正文每样一行缩略图） -->
    <el-dialog v-model="reportDialog" title="压接质量诊断报告" width="82%" top="4vh">
      <template #footer>
        <el-button type="primary" @click="downloadReportPdf">下载 PDF</el-button>
        <el-button @click="downloadReport">下载 Markdown</el-button>
        <el-button @click="reportDialog = false">关闭</el-button>
      </template>
      <iframe v-if="reportPreviewBatchId" class="report-pdf"
              :src="'/api/report/' + reportPreviewBatchId + '/pdf'"></iframe>
    </el-dialog>
  </div>
</template>

<style>
/* 整屏页面（AI 问答 / 诊断报告）按 100vh 布局，先把浏览器默认外边距清掉 */
html, body, #app { margin: 0; padding: 0; height: 100%; }
</style>

<style scoped>
.page { padding: 14px 20px; background: #eef1f5; min-height: 100vh; box-sizing: border-box; }

/* ---- 顶栏：深蓝仪器面板 + 状态灯 ---- */
.topbar {
  display: flex; justify-content: space-between; align-items: center;
  background: linear-gradient(180deg, #12294d, #0e1f3d);
  color: #e8ecf4; padding: 12px 20px; border-radius: 8px;
  box-shadow: 0 2px 8px rgba(10, 25, 47, 0.35);
}
.brand { display: flex; flex-direction: column; gap: 2px; }
.brand-main { font-size: 22px; font-weight: 800; letter-spacing: 1px; color: #fff; }
.brand-logo { color: #4d8dff; margin-right: 6px; }
.brand-sub { font-size: 11px; color: #8fa8cc; letter-spacing: 2px; }
.status-cluster { display: flex; gap: 10px; align-items: center; }
.imgsz-toggle { margin-right: 4px; }
.status-chip {
  display: inline-flex; align-items: center; gap: 6px;
  font-size: 11px; letter-spacing: 1px; color: #b9c8e0;
  border: 1px solid #2a4370; border-radius: 20px; padding: 3px 10px;
  background: rgba(255, 255, 255, 0.04);
}
.status-chip .dot { width: 8px; height: 8px; border-radius: 50%; background: #f0563d; }
.status-chip.on .dot { background: #2ed573; box-shadow: 0 0 6px #2ed573; }
.status-chip .dot.model { background: #4d8dff; box-shadow: 0 0 6px #4d8dff; }
.ai-quick { margin-left: 6px; }
.err { margin: 12px 0; }

/* ---- 三段式布局：侧边导航 + 主内容 ---- */
.layout { display: flex; gap: 16px; margin-top: 14px; align-items: flex-start; }
.sidebar {
  width: 160px; flex: 0 0 160px; background: #fff;
  border: 1px solid #d9e0ea; border-radius: 8px; padding: 12px 8px;
  position: sticky; top: 14px;
}
.side-label { font-size: 11px; color: #8b93a7; letter-spacing: 2px; padding: 4px 10px 8px; }
.nav-item {
  padding: 9px 12px; margin: 2px 0; border-radius: 6px;
  font-size: 14px; color: #3b4250; cursor: pointer;
  border-left: 3px solid transparent;
  transition: all .15s;
}
.nav-item:hover { background: #f2f6fc; }
.nav-item.active { background: #e8f0fe; color: #1d63e0; border-left-color: #1d63e0; font-weight: 600; }
.content { flex: 1; min-width: 0; }
.view { min-height: 480px; }

/* ---- 整屏页（AI 问答 / 诊断报告）：页面占满可用宽高，禁止横向滚动 ---- */
.page-fill {
  height: 100vh; display: flex; flex-direction: column;
  overflow: hidden;
}
.page-fill .topbar { flex: 0 0 auto; }
.page-fill .layout { flex: 1; min-height: 0; align-items: stretch; }
.page-fill .sidebar { position: static; overflow-y: auto; }
.page-fill .content { min-height: 0; display: flex; flex-direction: column; }
.page-fill .view { flex: 1; min-height: 0; }
.page-fill .view-chat, .page-fill .view-report {
  display: flex; flex-direction: column; overflow: hidden;
}
.page-title { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
.page-title-main { font-size: 18px; font-weight: 700; color: #12294d; }
.page-title-sub { font-size: 11px; color: #9aa4b2; letter-spacing: 0.12em; }
.stats-title { display: flex; align-items: baseline; gap: 10px; margin-bottom: 12px; }
.stats-title-main { font-size: 18px; font-weight: 700; color: #12294d; }
.stats-title-sub { font-size: 11px; color: #9aa4b2; letter-spacing: 0.12em; }
.stats-refresh { margin-left: auto; }
.toolbar { display: flex; align-items: center; gap: 12px; margin-bottom: 12px; }
.single-article { width: 240px; flex: none; }
.toolbar-hint { font-size: 12px; color: #8b93a7; }
.main { margin-top: 0; }
.img-card { min-height: 480px; }
.result-img { width: 100%; }
.empty-drop { width: 100%; }
.empty-drop :deep(.el-upload-dragger) {
  display: flex; align-items: center; justify-content: center;
  width: 100%; min-height: 440px; padding: 20px;
  border: 2px dashed #a9c3ea; border-radius: 10px;
  background: linear-gradient(180deg, #f8fafd, #f0f4fa);
}
.empty-drop :deep(.el-upload-dragger:hover) {
  border-color: #1d63e0; background: #f2f7ff;
}
.empty-inner { display: flex; flex-direction: column; align-items: center; gap: 8px; }
.empty-icon { margin-bottom: 6px; }
.empty-title { font-size: 17px; font-weight: 600; color: #303133; }
.empty-sub { font-size: 13px; color: #8b93a7; }
.empty-steps { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 10px; justify-content: center; }
.empty-step {
  font-size: 12px; color: #1d63e0; background: #e8f0fe;
  border: 1px solid #cfe0f8; border-radius: 14px; padding: 3px 12px;
}
.export { width: 100%; margin-top: 12px; }
.err-text { color: #f56c6c; margin: 8px 0 0; font-size: 13px; }

/* ---- 测量结果 2×3 网格 ---- */
.measure-card { margin-bottom: 12px; }
.measure-head { display: flex; align-items: baseline; gap: 8px; }
.measure-sub { font-size: 11px; color: #8b93a7; letter-spacing: 1px; }
.m-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; }
.sample-id { font-weight: 600; font-size: 13px; color: #303133; }
.m-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }
.m-cell {
  border: 1px solid #dfe5ee; border-radius: 8px; padding: 10px 12px;
  display: flex; flex-direction: column; gap: 2px;
  background: #fafbfd;
}
.m-name { font-size: 11px; color: #8b93a7; letter-spacing: 1px; }
.m-val { font-size: 22px; font-weight: 700; color: #16233a; font-family: Consolas, monospace; }
.m-cell .pass-mark { margin: 0; }
.m-status { background: #f0f7ff; border-color: #c9defa; }
.m-meta {
  display: flex; gap: 10px; flex-wrap: wrap; font-size: 12px; color: #8b93a7;
  margin: 10px 0 2px;
}

/* ---- 底部结果条 ---- */
.result-bar {
  display: flex; align-items: stretch;
  margin-top: 14px; background: #fff; border: 1px solid #d9e0ea; border-radius: 8px;
  overflow: hidden;
}
.rb-label {
  padding: 10px 16px; font-size: 12px; letter-spacing: 2px; color: #fff;
  background: linear-gradient(180deg, #12294d, #0e1f3d);
  display: flex; align-items: center;
}
.rb-cell {
  flex: 1; padding: 8px 12px; border-left: 1px solid #eef1f5;
  display: flex; flex-direction: column; gap: 1px;
}
.rb-name { font-size: 10px; color: #8b93a7; letter-spacing: 1px; }
.rb-val { font-size: 17px; color: #16233a; font-family: Consolas, monospace; }
.rb-val.rb-ok { color: #23a55a; }
.rb-val.rb-ng { color: #e53935; }
.rb-status { background: #f7f9fc; }

/* ---- 数据管理：规格书卡片 / 规格限值表 ---- */
.rc-list { list-style: none; padding: 0; margin: 12px 0 0; }
.rc-item {
  display: flex; justify-content: space-between; align-items: center;
  padding: 8px 4px; border-bottom: 1px solid #eef1f5;
}
.rc-selectable { padding: 8px 10px; border-radius: 6px; cursor: pointer; }
.rc-selectable:hover { background: #f2f6fc; }
.rc-selectable.active { background: #e8f0fe; }
.rc-name { font-size: 13px; color: #303133; }
.limits-head { display: flex; align-items: baseline; gap: 8px; }
.limits-article {
  display: flex; align-items: center; gap: 10px;
  margin-bottom: 10px; color: #16233a; font-size: 14px;
}
.limits-table { width: 100%; margin-bottom: 10px; }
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

/* B4 二诊：测量值上的 ✔/✗ 与右侧 AI 复核区 */
.pass-mark { margin-left: 6px; font-size: 12px; font-weight: 600; white-space: nowrap; }
.pass-mark.mk-pass { color: #23a55a; }
.pass-mark.mk-fail { color: #e53935; }
.reuse-hint { margin-bottom: 10px; }
.so-card { margin-top: 12px; }
.so-head-tag { margin-left: 8px; }
.so-redline { margin-bottom: 10px; }
.so-controls { display: flex; align-items: center; gap: 8px; }
.so-switch-label { font-size: 12px; color: #606266; flex: 1; }
.so-hint { color: #909399; font-size: 12px; line-height: 1.6; margin: 8px 0 0; }
.so-body { margin-top: 10px; display: flex; flex-direction: column; gap: 10px; }
.so-block { border: 1px solid #ebeef5; border-radius: 6px; padding: 8px 10px; background: #fafbfc; }
.so-vlm { border-color: #d9ecff; background: #f4f9ff; }
.so-block-head { display: flex; align-items: center; gap: 8px; }
.so-summary { font-size: 12px; color: #303133; }
.so-regions { margin: 6px 0 0; padding-left: 18px; font-size: 12px; line-height: 1.7; color: #303133; }
.so-r-fail { color: #e53935; }
.so-r-watch { color: #b26a00; }
.so-r-missing { color: #909399; }
.so-sug { margin: 6px 0 0; padding-left: 18px; font-size: 12px; line-height: 1.7; color: #4c4d4f; }
/* 人工确认入库（B4 闭环最后一步） */
.rv-divider { margin: 14px 0 10px; }
.rv-controls { display: flex; align-items: center; gap: 10px; }
.batch-card { margin-top: 12px; }

/* ---- 历史确认记录 ---- */
.records-card { margin-top: 16px; }
.records-head { display: flex; align-items: center; justify-content: space-between; }
.rec-stats { display: flex; gap: 12px; margin-bottom: 12px; }
.rec-stat { flex: 1; border: 1px solid #ebeef5; border-radius: 8px; padding: 10px 14px;
            display: flex; flex-direction: column; gap: 2px; background: #fafbfc; }
.rec-stat b { font-size: 22px; line-height: 1.2; }
.rec-stat span { font-size: 12px; color: #909399; }
.rec-stat.st-ok b { color: #23a55a; }
.rec-stat.st-ng b { color: #e53935; }
.rec-stat.st-mis b { color: #b26a00; }
.rec-table { width: 100%; }
.rec-thumb { width: 54px; height: 40px; border-radius: 4px; cursor: zoom-in; }
.rec-no-img { color: #c0c4cc; font-size: 12px; }
.rec-same { color: #909399; font-size: 12px; }
.rec-detail-head { display: flex; gap: 14px; margin-bottom: 12px; }
.rec-detail-img { width: 320px; max-height: 240px; border-radius: 6px; border: 1px solid #ebeef5; }
.rec-detail-meta { flex: 1; }
.rec-mis-tag { margin-left: 8px; }
.rec-detail-table { margin-bottom: 4px; }
.rec-no-ai { margin-top: 8px; }
.batch-btn { width: 100%; margin-top: 10px; }
.article-row { display: flex; gap: 8px; margin-top: 10px; align-items: center; }
.article-select { flex: 1; min-width: 0; }
.batch-progress { margin-top: 10px; }
.batch-ok, .batch-err { margin-top: 10px; }
.batch-path { color: #4a5568; word-break: break-all; margin: 4px 0 0; font-size: 12px; }
.batch-report-btn { margin-top: 10px; width: 100%; }

/* ---- 存入批次 ---- */
.save-batch { margin-top: 12px; }
.batch-select, .batch-name-input { width: 100%; margin-bottom: 8px; }
.save-btn { width: 100%; }

/* ---- 通用提示文字 ---- */
.ai-hint { color: #8b93a7; font-size: 12px; margin: 8px 0 0; }

/* ---- AI 智能问答页 ---- */
.chat-page { flex: 1; min-height: 0; display: flex; flex-direction: column; gap: 12px; }
.chat-head-card { flex: 0 0 auto; }
.chat-head-card :deep(.el-card__body) { padding: 14px 18px; }
.chat-head { display: flex; align-items: center; justify-content: space-between; gap: 20px; flex-wrap: wrap; }
.chat-head-left { display: flex; flex-direction: column; gap: 8px; min-width: 0; }
.chat-status { display: flex; align-items: center; gap: 8px; }
.chat-batch-box { display: flex; flex-direction: column; gap: 6px; align-items: flex-end; min-width: 320px; }
.chat-batch-select { width: 320px; }
.chat-batch-meta { font-size: 12px; color: #8b93a7; text-align: right; }

/* 聊天记录：独立纵向滚动，只此一层滚动条 */
.chat-stream {
  flex: 1; min-height: 0; overflow-y: auto; overflow-x: hidden;
  background: #fff; border: 1px solid #d9e0ea; border-radius: 8px;
  padding: 18px 22px; display: flex; flex-direction: column; gap: 14px;
}
.chat-empty {
  margin: auto; max-width: 640px; text-align: center;
  display: flex; flex-direction: column; gap: 10px; align-items: center;
}
.chat-empty-title { font-size: 17px; font-weight: 600; color: #12294d; }
.chat-empty-sub { font-size: 13px; color: #8b93a7; line-height: 1.7; }
.chat-suggest { display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; margin-top: 6px; }
.chat-chip {
  border: 1px solid #cfe0f8; background: #e8f0fe; color: #1d63e0;
  border-radius: 16px; padding: 6px 14px; font-size: 12px; cursor: pointer;
}
.chat-chip:hover { background: #dbe8fd; }
.chat-msg { display: flex; gap: 10px; align-items: flex-start; }
.chat-msg.user { justify-content: flex-end; }
.chat-msg.assistant { justify-content: flex-start; }
.chat-avatar {
  flex: 0 0 30px; width: 30px; height: 30px; border-radius: 50%;
  display: flex; align-items: center; justify-content: center;
  font-size: 11px; font-weight: 700; letter-spacing: 0.5px;
  background: #12294d; color: #fff;
}
.chat-avatar.user { background: #1d63e0; }
.chat-bubble {
  max-width: min(920px, 82%); padding: 10px 14px; border-radius: 10px;
  font-size: 13px; line-height: 1.75; word-break: break-word;
}
.chat-msg.assistant .chat-bubble {
  background: #f4f6fa; color: #303133; border: 1px solid #e4e9f2;
}
.chat-msg.user .chat-bubble {
  background: #409eff; color: #fff; white-space: pre-wrap; max-width: 70%;
}
.chat-thinking { color: #8b93a7; }

/* 输入区固定在底部，不随聊天记录滚动 */
.chat-composer { flex-shrink: 0; display: flex; gap: 10px; align-items: stretch; }
.chat-input { flex: 1; min-width: 0; }
.chat-input :deep(.el-textarea__inner) { font-size: 14px; line-height: 1.6; }
.chat-send { flex: 0 0 100px; height: auto; }
.chat-composer-hint { flex-shrink: 0; font-size: 12px; color: #8b93a7; margin: 0; }

/* ---- Markdown 正文（问答回答 / 报告详情） ---- */
.md-body { font-size: 13px; line-height: 1.8; color: #303133; }
.md-body > :first-child { margin-top: 0; }
.md-body > :last-child { margin-bottom: 0; }
.md-body h1, .md-body h2, .md-body h3, .md-body h4 {
  margin: 14px 0 8px; color: #12294d; line-height: 1.5; font-weight: 700;
}
.md-body h1 { font-size: 19px; }
.md-body h2 { font-size: 16px; }
.md-body h3 { font-size: 14px; }
.md-body h4 { font-size: 13px; }
.md-body p { margin: 6px 0; }
.md-body ul, .md-body ol { margin: 6px 0; padding-left: 22px; }
.md-body li { margin: 2px 0; }
.md-body blockquote {
  margin: 8px 0; padding: 6px 12px; border-left: 3px solid #a9c3ea;
  background: #f7f9fc; color: #42526b;
}
.md-body code {
  background: #eef2f8; border-radius: 4px; padding: 1px 5px;
  font-family: Consolas, monospace; font-size: 12px;
}
.md-body .md-pre {
  background: #0e1f3d; color: #e8ecf4; border-radius: 6px;
  padding: 10px 12px; overflow-x: auto; margin: 8px 0;
}
.md-body .md-pre code { background: transparent; color: inherit; padding: 0; }
.md-body hr { border: none; border-top: 1px solid #e4e9f2; margin: 12px 0; }
.md-table-wrap { overflow-x: auto; margin: 8px 0; }
.md-body table { border-collapse: collapse; width: 100%; font-size: 12px; }
.md-body th, .md-body td { border: 1px solid #dfe5ee; padding: 6px 8px; text-align: left; }
.md-body th { background: #f2f5f9; color: #12294d; font-weight: 600; }

/* ---- 诊断报告页 ---- */
.report-page { flex: 1; min-height: 0; display: flex; flex-direction: column; gap: 12px; }
.report-gen-card { flex: 0 0 auto; }
.report-gen-head { display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap; }
.gen-body { display: flex; gap: 16px; align-items: stretch; }
.gen-list { flex: 1; min-width: 0; display: flex; flex-direction: column; }
.gen-list-head {
  display: flex; align-items: center; gap: 8px;
  font-size: 12px; color: #8b93a7; margin-bottom: 6px;
}
.gen-count { color: #8b93a7; }
.gen-scroll { max-height: 168px; overflow-y: auto; margin-top: 0; }
.gen-item { cursor: pointer; padding: 8px 10px; border-radius: 6px; }
.gen-item:hover { background: #f2f6fc; }
.gen-item.active { background: #e8f0fe; }
.gen-action {
  flex: 0 0 280px; border-left: 1px solid #eef1f5; padding-left: 16px;
  display: flex; flex-direction: column; gap: 6px;
}
.gen-action-title { font-size: 13px; font-weight: 600; color: #12294d; margin-bottom: 2px; }
.gen-kv { display: flex; justify-content: space-between; gap: 10px; font-size: 12px; color: #8b93a7; }
.gen-kv b { color: #303133; font-weight: 600; text-align: right; word-break: break-all; }
.gen-btn { margin-top: 8px; width: 100%; }
.gen-thumb { width: 54px; height: 40px; border-radius: 4px; flex: 0 0 54px; margin-right: 8px; }
.gen-thumb-empty {
  display: flex; align-items: center; justify-content: center;
  background: #f2f5f9; color: #c0c4cc; font-size: 11px;
}
.gen-thumb-fallback {
  display: flex; align-items: center; justify-content: center;
  width: 100%; height: 100%; background: #f2f5f9; color: #c0c4cc; font-size: 11px;
}
.report-body { flex: 1; min-height: 0; display: flex; gap: 12px; }
.report-list-card { flex: 0 0 360px; min-width: 0; display: flex; flex-direction: column; }
.report-list-card :deep(.el-card__body) {
  flex: 1; min-height: 0; overflow-y: auto; padding-top: 10px;
}
.report-list-head { display: flex; align-items: center; justify-content: space-between; }
.report-filter { margin-bottom: 8px; }
.report-list {
  list-style: none; margin: 0; padding: 0;
  display: flex; flex-direction: column; gap: 6px;
}
.report-item {
  border: 1px solid #e4e9f2; border-radius: 8px; padding: 9px 11px;
  cursor: pointer; background: #fff;
}
.report-item:hover { border-color: #a9c3ea; background: #f7faff; }
.report-item.active { border-color: #1d63e0; background: #eef4fe; }
.report-item-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.report-item-title {
  font-size: 13px; color: #16233a; font-weight: 600;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.report-item-meta { font-size: 11px; color: #8b93a7; margin-top: 4px; }
.report-item-foot { display: flex; gap: 12px; font-size: 11px; color: #8b93a7; margin-top: 4px; }
.report-status { color: #23a55a; }
.report-detail-card { flex: 1; min-width: 0; display: flex; flex-direction: column; }
.report-detail-card :deep(.el-card__body) {
  flex: 1; min-height: 0; overflow-y: auto; padding: 18px 24px;
}
.report-detail-head {
  display: flex; align-items: center; justify-content: space-between;
  gap: 12px; flex-wrap: wrap;
}
.report-detail-title {
  font-size: 14px; font-weight: 600; color: #12294d;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 46%;
}
.report-detail-actions { display: flex; gap: 6px; flex-wrap: wrap; }
.report-md { max-width: 100%; }
.report-record-strip {
  display: flex; gap: 14px; align-items: flex-start;
  margin-bottom: 14px; padding-bottom: 12px;
  border-bottom: 1px dashed #e4e9f2;
}
.report-record-img {
  width: 220px; max-height: 160px; border-radius: 6px;
  border: 1px solid #e4e9f2; background: #fafbfd;
}
.report-record-meta {
  display: flex; flex-direction: column; gap: 4px;
  font-size: 12px; color: #8b93a7;
}
.empty-hint { color: #8b93a7; font-size: 12px; padding: 8px 0; }
.batch-list {
  list-style: none; padding: 0; margin: 8px 0 0;
  max-height: 280px; overflow-y: auto;
}
.batch-item {
  display: flex; align-items: center; justify-content: space-between;
  padding: 8px 0; border-bottom: 1px solid #eef1f5;
}
.batch-item-info { flex: 1; min-width: 0; margin-right: 8px; }
.batch-item-name {
  color: #303133; font-size: 13px;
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
  padding: 10px 8px; border-bottom: 1px solid #eef1f5;
  cursor: pointer; border-radius: 4px;
}
.review-item:hover { background: #f2f6fc; }
.review-item-disabled { cursor: not-allowed; opacity: 0.45; }
.review-item-disabled:hover { background: transparent; }
.review-item-active {
  background: #e6f1ff !important;
  border-left: 3px solid #409eff;
  padding-left: 5px;
}
.review-footer {
  display: flex; align-items: center; gap: 8px; width: 100%;
}
.review-progress {
  font-size: 13px; color: #303133; font-weight: 500; min-width: 56px; text-align: center;
}
.review-keyhint { font-size: 12px; color: #8b93a7; }
.review-name {
  color: #303133; font-size: 13px; flex: 1; min-width: 0;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.review-hint { color: #8b93a7; font-size: 11px; }

/* ---- 报告预览（PDF） ---- */
.report-pdf {
  width: 100%; height: 72vh; border: 1px solid #d9e0ea; border-radius: 6px;
  background: #fff;
}

/* ---- 主画布批量翻页（批量检测完成后 ◀ ▶ 切换每张结果图） ---- */
.result-wrap { position: relative; width: 100%; height: 100%; }
.nav-btn {
  position: absolute; top: 50%;
  transform: translateY(-50%);
  z-index: 20;
  background: rgba(255,255,255,0.85) !important;
  backdrop-filter: blur(4px);
  box-shadow: 0 2px 8px rgba(0,0,0,0.2);
  border: 1px solid rgba(255,255,255,0.6) !important;
  color: #12294d !important;
  font-size: 20px;
}
.nav-btn:hover:not(:disabled) {
  background: #fff !important;
  color: #1d63e0 !important;
  transform: translateY(-50%) scale(1.08);
  transition: all 0.15s;
}
.nav-btn:disabled {
  background: rgba(255,255,255,0.4) !important;
  color: #aaa !important;
  cursor: not-allowed;
  opacity: 0.6;
}
.nav-prev { left: 12px; }
.nav-next { right: 12px; }
.nav-progress {
  position: absolute; bottom: 12px; right: 12px;
  background: rgba(0,0,0,0.55); color: #fff;
  padding: 4px 12px; border-radius: 12px;
  font-size: 13px; font-weight: 500;
  z-index: 15; letter-spacing: 0.5px;
}
.nav-sample {
  position: absolute; bottom: 12px; left: 12px;
  background: rgba(0,0,0,0.55); color: #fff;
  padding: 4px 12px; border-radius: 12px;
  font-size: 12px; max-width: 60%;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  z-index: 15;
}
</style>

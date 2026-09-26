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

const NAME_TEXT = { Ch: '压接高度 Ch', Cw: '可测压接宽度 Cw', αw: '支撑角 αw', La: '支撑间距 La' }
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
  const val = name => (m[name] && m[name].value != null) ? m[name].value : ''
  const rows = [
    ['sample', 'ch_px', 'cw_px', 'aw_deg', 'la_px', 'status'],
    [result.value.sample, val('Ch'), val('Cw'), val('αw'), val('La'),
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
      body: JSON.stringify({ folder, imgsz: imgsz.value }),
    })
    if (!res.ok) {
      const ct = res.headers.get('content-type') || ''
      if (!ct.includes('json')) throw new Error('后端未启动,请双击 run_workbench.bat')
      const detail = await res.json().then(d => d && d.detail).catch(() => '')
      throw new Error(detail || ('批量检测失败(' + res.status + ')'))
    }
    const data = await res.json()
    batch.value = { ...data, done: 0, finished: false, current: '' }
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

onMounted(() => window.addEventListener('keydown', onKeydown))
onBeforeUnmount(() => {
  window.removeEventListener('keydown', onKeydown)
  if (batchTimer) clearInterval(batchTimer)
})

const pts = p => p.map(pt => pt.join(',')).join(' ')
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
          </template>
        </el-card>
        <el-card shadow="never" class="batch-card">
          <template #header>批量检测</template>
          <el-input v-model="batchFolder" placeholder="文件夹路径, 如 C:\工业图片\样张"
                    clearable :disabled="batchBusy" />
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
            <p class="edit-hint">结果图 + 汇总 CSV({{ 'measure' }})都在该文件夹里</p>
          </el-alert>
          <el-alert v-if="batchError" :title="batchError" type="error" show-icon closable
                    @close="batchError = ''" class="batch-err" />
        </el-card>
      </el-col>
    </el-row>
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
.batch-card { margin-top: 12px; }
.batch-btn { width: 100%; margin-top: 10px; }
.batch-progress { margin-top: 10px; }
.batch-ok, .batch-err { margin-top: 10px; }
.batch-path { color: #e8ecf4; word-break: break-all; margin: 4px 0 0; font-size: 12px; }
</style>

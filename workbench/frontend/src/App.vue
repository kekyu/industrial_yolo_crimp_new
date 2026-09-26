<script setup>
import { ref } from 'vue'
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
let drag = null                 // {poly: 'outer'|'inner', idx, moved}

const NAME_TEXT = { Ch: '压接高度 Ch', Cw: '可测压接宽度 Cw', αw: '支撑角 αw', La: '支撑间距 La' }
const HIT_PX = 15    // 顶点命中半径(图像像素)
const EDGE_TOL = 6   // 双击插点的边距容差(图像像素)
const MIN_PTS = 3
const clone = p => p ? p.map(pt => [...pt]) : null

async function onFileChange(uploadFile) {
  const file = uploadFile.raw
  if (!file) return
  errorMsg.value = ''
  result.value = null
  analyzing.value = true
  origFile.value = file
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

// ---- 轮廓编辑(拖点 / 双击插点 / 右键删点, 手势后实时重测) ----

function toggleEdit() {
  if (editing.value) {
    editing.value = false
    return
  }
  editOuter.value = clone(result.value.outer)
  editInner.value = clone(result.value.inner)
  lastGood.value = { outer: clone(editOuter.value), inner: clone(editInner.value) }
  loadImgDims()
  editing.value = true
}

function loadImgDims() {
  imgDims.value = null
  const img = new Image()
  img.onload = () => { imgDims.value = { w: img.naturalWidth, h: img.naturalHeight } }
  img.src = result.value.image
}

function toImg(e) {
  const rect = svgEl.value.getBoundingClientRect()
  return [
    (e.clientX - rect.left) / rect.width * imgDims.value.w,
    (e.clientY - rect.top) / rect.height * imgDims.value.h,
  ]
}

function hitVertex(p) {
  for (const [name, poly] of [['outer', editOuter.value], ['inner', editInner.value]]) {
    if (!poly) continue
    for (let i = 0; i < poly.length; i++) {
      if (Math.hypot(poly[i][0] - p[0], poly[i][1] - p[1]) <= HIT_PX) return { poly: name, idx: i }
    }
  }
  return null
}

function onSvgPointerDown(e) {
  if (remeasuring.value || !imgDims.value) return
  const hit = hitVertex(toImg(e))
  if (!hit) return
  e.preventDefault()
  drag = { poly: hit.poly, idx: hit.idx, moved: false }
  svgEl.value.setPointerCapture(e.pointerId)
}

function onSvgPointerMove(e) {
  if (!drag || !imgDims.value) return
  const p = toImg(e)
  p[0] = Math.min(Math.max(p[0], 0), imgDims.value.w)
  p[1] = Math.min(Math.max(p[1], 0), imgDims.value.h)
  const poly = drag.poly === 'outer' ? editOuter.value : editInner.value
  poly[drag.idx] = p
  drag.moved = true
}

function onSvgPointerUp() {
  if (!drag) return
  const moved = drag.moved
  drag = null
  if (moved) commitEdit()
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
  let best = null
  for (const poly of [editOuter.value, editInner.value]) {
    if (!poly) continue
    for (let i = 0; i < poly.length; i++) {
      const hit = segHit(p, poly[i], poly[(i + 1) % poly.length])
      if (hit.d <= EDGE_TOL && (!best || hit.d < best.d)) {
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
    data.time_cost.detect_s = result.value ? result.value.time_cost.detect_s : 0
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
          <!-- 编辑模式: 原图 + SVG 顶点/边叠加层(同源同尺寸, 天然对齐) -->
          <div v-if="editing && imgDims" class="edit-wrap" v-loading="remeasuring"
               element-loading-text="重测中…">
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
            <p v-if="editing" class="edit-hint">拖动顶点移动 · 双击边插点 · 右键顶点删除</p>
            <el-button type="success" class="export" @click="exportCsv"
                       :disabled="result.measures.length === 0">导出 CSV</el-button>
          </template>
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
.edit-wrap { position: relative; line-height: 0; }
.edit-img { width: 100%; display: block; }
.edit-svg {
  position: absolute; inset: 0; width: 100%; height: 100%;
  cursor: crosshair; touch-action: none;
}
.poly { fill: none; stroke-width: 2; pointer-events: stroke; }
.poly.outer { stroke: #00b400; }
.poly.inner { stroke: #2a2aa5; }
.vtx { fill: #fff; stroke-width: 2; cursor: grab; }
.outer-v { stroke: #00b400; }
.inner-v { stroke: #2a2aa5; }
.edit-btn { width: 100%; margin-top: 12px; }
.edit-hint { color: #8b93a7; font-size: 12px; margin: 8px 0 0; }
</style>

<script setup>
import { ref } from 'vue'
import { ElMessage } from 'element-plus'

const analyzing = ref(false)
const result = ref(null)        // {sample, image, measures, status, time_cost, error}
const errorMsg = ref('')
const imgsz = ref(640)

const NAME_TEXT = { Ch: '压接高度 Ch', Cw: '可测压接宽度 Cw', αw: '支撑角 αw', La: '支撑间距 La' }

async function onFileChange(uploadFile) {
  const file = uploadFile.raw
  if (!file) return
  errorMsg.value = ''
  result.value = null
  analyzing.value = true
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
                   :disabled="analyzing">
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
          <el-image v-if="result" :src="result.image" fit="contain" class="result-img" />
          <el-empty v-else description="上传一张压接截面原图开始检测" />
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
</style>

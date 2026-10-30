<script setup>
// 结构化判定卡：verdict 原样展示后端返回，前端不推导结论
import { computed } from 'vue'
import { ElMessage } from 'element-plus'

const props = defineProps({
  judgment: { type: Object, default: null },
  runId: { type: String, default: '' },
  fingerprint: { type: String, default: '' },
})

const VERDICT_STYLE = {
  OK:      { color: '#67c23a', label: 'OK' },
  NG:      { color: '#f56c6c', label: 'NG' },
  UNKNOWN: { color: '#e6a23c', label: 'UNKNOWN' },
}
const verdictStyle = computed(() =>
  VERDICT_STYLE[props.judgment && props.judgment.verdict] ||
  { color: '#909399', label: (props.judgment && props.judgment.verdict) || '—' })

const RISK_TYPE = { low: 'success', medium: 'warning', high: 'danger' }
const RISK_TEXT = { low: '低风险', medium: '中风险', high: '高风险' }
const riskType = computed(() => RISK_TYPE[props.judgment && props.judgment.risk_level] || 'info')
const riskText = computed(() => RISK_TEXT[props.judgment && props.judgment.risk_level] || (props.judgment && props.judgment.risk_level) || '—')

const failedItems = computed(() => (props.judgment && props.judgment.failed_items) || [])
const limitations = computed(() => (props.judgment && props.judgment.limitations) || [])
const trend = computed(() => (props.judgment && props.judgment.trend) || null)
const limitsSrc = computed(() => (props.judgment && props.judgment.limits_source) || null)

const orDash = v => (v === null || v === undefined || v === '' ? '—' : v)
const fmtDev = v => (v === null || v === undefined ? '—' : (v > 0 ? '+' : '') + v)

function copyText(text) {
  if (!text) return
  const done = () => ElMessage.success('已复制')
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(done).catch(() => {})
  } else {
    const ta = document.createElement('textarea')
    ta.value = text
    document.body.appendChild(ta)
    ta.select()
    try { document.execCommand('copy'); done() } catch (_) { /* 忽略 */ }
    document.body.removeChild(ta)
  }
}
</script>

<template>
  <el-card shadow="never" class="jdg-card">
    <template #header>
      <div class="jdg-head">
        <span>结构化判定卡</span>
        <span class="jdg-head-sub">STRUCTURED JUDGMENT</span>
        <span v-if="judgment && judgment.schema" class="jdg-schema">{{ judgment.schema }}</span>
      </div>
    </template>
    <template v-if="judgment">
      <div class="jdg-top">
        <div class="verdict-block" :style="{ background: verdictStyle.color }">
          <div class="verdict-text">{{ verdictStyle.label }}</div>
          <div class="verdict-sub">VERDICT（规则引擎判定）</div>
        </div>
        <div class="jdg-meta">
          <div class="jdg-meta-row">
            <span class="jdg-meta-name">风险等级</span>
            <el-tag :type="riskType" size="small" effect="dark">{{ riskText }}</el-tag>
            <el-alert v-if="judgment.conflict" type="error" :closable="false" show-icon
                      class="conflict-alert" title="限值冲突：证据之间存在矛盾，结论仅供参考" />
          </div>
          <div v-if="limitsSrc" class="jdg-meta-row jdg-limits">
            <span class="jdg-meta-name">限值来源</span>
            <span class="jdg-meta-val">
              {{ limitsSrc.applied ? (limitsSrc.article || '规格书限值') : '未应用限值' }}
              <template v-if="limitsSrc.unit"> · 单位 {{ limitsSrc.unit }}</template>
              <template v-if="limitsSrc.limits_unit && limitsSrc.limits_unit !== limitsSrc.unit">
                / 限值单位 {{ limitsSrc.limits_unit }}
              </template>
              <template v-if="limitsSrc.reason"> · {{ limitsSrc.reason }}</template>
            </span>
          </div>
          <div v-if="trend && trend.status && trend.status !== 'unavailable'" class="jdg-meta-row">
            <span class="jdg-meta-name">趋势</span>
            <span :class="['trend-tag', trend.status === 'drifting' ? 'trend-drift' : 'trend-stable']">
              {{ trend.status === 'drifting' ? '⚠ 漂移中' : '稳定' }}
              <template v-if="trend.metric">（{{ trend.metric }} Δ{{ orDash(trend.delta) }} / 阈值 {{ orDash(trend.threshold) }}）</template>
            </span>
            <span v-if="trend.note" class="trend-note">{{ trend.note }}</span>
          </div>
        </div>
      </div>

      <el-table v-if="failedItems.length" :data="failedItems" size="small" border
                class="fail-table" :row-class-name="() => 'fail-row'">
        <el-table-column prop="name" label="指标" width="90" />
        <el-table-column label="实测值" width="110">
          <template #default="{ row }">{{ orDash(row.value) }} {{ row.unit || '' }}</template>
        </el-table-column>
        <el-table-column label="限值" width="140">
          <template #default="{ row }">{{ orDash(row.limit) }}</template>
        </el-table-column>
        <el-table-column label="偏差" width="100">
          <template #default="{ row }">{{ fmtDev(row.dev) }}</template>
        </el-table-column>
        <el-table-column label="违规类型" width="110">
          <template #default="{ row }">{{ orDash(row.kind) }}</template>
        </el-table-column>
        <el-table-column label="规则">
          <template #default="{ row }">{{ orDash(row.rule) }}</template>
        </el-table-column>
      </el-table>

      <ul v-if="limitations.length" class="jdg-limits-list">
        <li v-for="(t, i) in limitations" :key="i">{{ t }}</li>
      </ul>

      <div class="jdg-ids">
        <span class="id-cell">
          <span class="id-name">run_id</span>
          <code class="id-val">{{ runId || '—' }}</code>
          <el-button v-if="runId" size="small" link type="primary" @click="copyText(runId)">复制</el-button>
        </span>
        <span class="id-cell">
          <span class="id-name">condition_fingerprint</span>
          <code class="id-val">{{ fingerprint || '—' }}</code>
          <el-button v-if="fingerprint" size="small" link type="primary"
                     @click="copyText(fingerprint)">复制</el-button>
        </span>
        <span v-if="judgment.generated_by" class="id-cell">
          <span class="id-name">generated_by</span>
          <code class="id-val">{{ judgment.generated_by }}</code>
        </span>
      </div>
    </template>
    <el-empty v-else description="暂无判定卡（本次响应未携带 structured_judgment）" :image-size="60" />
  </el-card>
</template>

<style scoped>
.jdg-card { margin-bottom: 12px; }
.jdg-head { display: flex; align-items: baseline; gap: 8px; }
.jdg-head-sub { font-size: 11px; color: #8b93a7; letter-spacing: 1px; }
.jdg-schema { margin-left: auto; font-size: 11px; color: #9aa4b2; font-family: Consolas, monospace; }

.jdg-top { display: flex; gap: 16px; align-items: stretch; flex-wrap: wrap; }
.verdict-block {
  min-width: 180px; border-radius: 8px; padding: 18px 24px; color: #fff;
  display: flex; flex-direction: column; justify-content: center; align-items: center;
}
.verdict-text { font-size: 36px; font-weight: 800; letter-spacing: 2px; line-height: 1.1; }
.verdict-sub { font-size: 10px; opacity: 0.85; letter-spacing: 0.08em; margin-top: 6px; }

.jdg-meta { flex: 1; min-width: 260px; display: flex; flex-direction: column; gap: 8px; }
.jdg-meta-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.jdg-meta-name { font-size: 12px; color: #8b93a7; min-width: 56px; }
.jdg-meta-val { font-size: 13px; color: #303133; }
.jdg-limits { align-items: flex-start; }
.conflict-alert { flex: 1; min-width: 240px; padding: 4px 10px; }

.trend-tag { font-size: 12px; font-weight: 600; }
.trend-drift { color: #e6a23c; }
.trend-stable { color: #909399; }
.trend-note { font-size: 12px; color: #8b93a7; }

.fail-table { margin-top: 12px; }
.fail-table :deep(.fail-row) { background: #fef0f0; }
.fail-table :deep(.fail-row td) { color: #f56c6c; }

.jdg-limits-list {
  margin: 12px 0 0; padding-left: 18px;
  color: #e6a23c; font-size: 12px; line-height: 1.8;
}

.jdg-ids {
  margin-top: 12px; padding-top: 10px; border-top: 1px dashed #e4e9f0;
  display: flex; gap: 20px; flex-wrap: wrap; align-items: center;
}
.id-cell { display: inline-flex; align-items: center; gap: 6px; }
.id-name { font-size: 11px; color: #8b93a7; }
.id-val {
  font-family: Consolas, monospace; font-size: 12px; color: #16233a;
  background: #f4f6fa; border: 1px solid #e4e9f0; border-radius: 4px; padding: 1px 6px;
}
</style>

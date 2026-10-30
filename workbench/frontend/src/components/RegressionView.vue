<script setup>
// 固定回归页：跑 10 例固定回归 + 历史轮次详情 + verdict 护栏演示
import { onMounted, ref } from 'vue'
import { ElMessage } from 'element-plus'

const runs = ref([])
const loading = ref(false)
const running = ref(false)
const details = ref({})          // regression_id -> 完整记录
const detailLoading = ref({})

// ---- 护栏演示 ----
const guardLoading = ref(false)
const guardScenarios = ref(null)

async function loadRuns() {
  loading.value = true
  try {
    const res = await fetch('/api/regression/runs?limit=10')
    if (res.ok) {
      const data = await res.json()
      runs.value = data.runs || []
    }
  } catch (_) { /* 列表失败不吵用户 */ }
  finally { loading.value = false }
}

async function runRegression() {
  running.value = true
  try {
    const res = await fetch('/api/regression/run', { method: 'POST' })
    if (!res.ok) {
      const detail = await res.json().then(d => d && d.detail).catch(() => '')
      throw new Error(detail || ('回归失败(' + res.status + ')'))
    }
    const data = await res.json()
    if (data && data.regression_id) {
      details.value = { ...details.value, [data.regression_id]: data }
      ElMessage.success('回归完成：' + (data.passed_count ?? '—') + '/' +
        (data.case_count ?? '—') + ' 通过')
    }
    await loadRuns()
  } catch (e) {
    ElMessage.error(e.message || '固定回归运行失败')
  } finally {
    running.value = false
  }
}

async function onExpand(row) {
  const id = row.regression_id
  if (!id || details.value[id]) return
  detailLoading.value = { ...detailLoading.value, [id]: true }
  try {
    const res = await fetch('/api/regression/runs/' + encodeURIComponent(id))
    if (!res.ok) throw new Error('not found')
    const data = await res.json()
    details.value = { ...details.value, [id]: data }
  } catch (_) {
    ElMessage.error('回归详情读取失败：' + id)
  } finally {
    detailLoading.value = { ...detailLoading.value, [id]: false }
  }
}

async function runGuardDemo() {
  guardLoading.value = true
  try {
    const res = await fetch('/api/demo/verdict-guard', { method: 'POST' })
    if (!res.ok) {
      const detail = await res.json().then(d => d && d.detail).catch(() => '')
      throw new Error(detail || ('演示失败(' + res.status + ')'))
    }
    const data = await res.json()
    guardScenarios.value = data.scenarios || []
  } catch (e) {
    ElMessage.error(e.message || '护栏演示失败')
  } finally {
    guardLoading.value = false
  }
}

const orDash = v => (v === null || v === undefined || v === '' ? '—' : v)
const fmtVal = v => (typeof v === 'object' && v !== null ? JSON.stringify(v) : orDash(v))
const verdictTagType = v => (v === 'OK' ? 'success' : v === 'NG' ? 'danger' : v === 'UNKNOWN' ? 'warning' : 'info')

onMounted(loadRuns)
</script>

<template>
  <div>
    <el-card shadow="never" class="rg-card">
      <template #header>
        <div class="rg-head">
          <span>固定回归</span>
          <span class="rg-head-sub">FIXED REGRESSION</span>
          <el-button type="primary" size="small" class="rg-run" :loading="running"
                     @click="runRegression">运行固定回归（10 例）</el-button>
          <el-button size="small" plain :loading="loading" @click="loadRuns">刷新</el-button>
        </div>
      </template>
      <el-table :data="runs" size="small" stripe v-loading="loading"
                empty-text="还没有回归记录，点上方按钮跑一轮"
                @expand-change="onExpand">
        <el-table-column type="expand">
          <template #default="{ row }">
            <div v-if="detailLoading[row.regression_id]" class="rg-loading">加载中…</div>
            <div v-else-if="details[row.regression_id]" class="rg-detail">
              <div v-for="c in (details[row.regression_id].cases || [])" :key="c.case_id"
                   class="case-block">
                <div class="case-head">
                  <span :class="['case-pass', c.passed ? 'ok' : 'ng']">
                    {{ c.passed ? '✓' : '✗' }}
                  </span>
                  <code class="rg-mono case-id">{{ c.case_id }}</code>
                  <el-tag size="small" type="info">{{ c.group }}</el-tag>
                  <span class="case-label">{{ c.label }}</span>
                  <el-tag :type="verdictTagType(c.verdict)" size="small" effect="dark">
                    {{ orDash(c.verdict) }}
                  </el-tag>
                  <span class="case-status">{{ orDash(c.status) }}</span>
                  <span v-if="c.run_id" class="case-run">
                    run_id <code class="rg-mono">{{ c.run_id }}</code>
                  </span>
                </div>
                <div v-if="c.trend && c.trend.status && c.trend.status !== 'unavailable'"
                     class="case-trend">
                  趋势 {{ c.trend.status }}<template v-if="c.trend.metric">
                    （{{ c.trend.metric }} Δ{{ orDash(c.trend.delta) }}）
                  </template>
                </div>
                <div v-if="c.error" class="case-error">错误：{{ c.error }}</div>
                <el-table :data="c.checks || []" size="small" border class="check-table"
                          :row-class-name="({ row: r }) => r.ok ? '' : 'check-fail'">
                  <el-table-column prop="field" label="字段" width="160" />
                  <el-table-column label="期望" width="220">
                    <template #default="{ row: r }">
                      <code class="rg-mono">{{ fmtVal(r.expected) }}</code>
                    </template>
                  </el-table-column>
                  <el-table-column label="实际" width="220">
                    <template #default="{ row: r }">
                      <code class="rg-mono">{{ fmtVal(r.actual) }}</code>
                    </template>
                  </el-table-column>
                  <el-table-column label="一致" width="70">
                    <template #default="{ row: r }">
                      <span :class="['case-pass', r.ok ? 'ok' : 'ng']">{{ r.ok ? '✓' : '✗' }}</span>
                    </template>
                  </el-table-column>
                </el-table>
                <div v-if="c.condition_fingerprint" class="case-fp">
                  condition_fingerprint <code class="rg-mono">{{ c.condition_fingerprint }}</code>
                </div>
              </div>
              <el-empty v-if="!(details[row.regression_id].cases || []).length"
                        description="本轮没有案例明细" :image-size="50" />
            </div>
            <div v-else class="rg-loading">详情不可用</div>
          </template>
        </el-table-column>
        <el-table-column prop="created_at" label="时间" width="170">
          <template #default="{ row }">{{ orDash(row.created_at) }}</template>
        </el-table-column>
        <el-table-column label="regression_id" min-width="160">
          <template #default="{ row }">
            <code class="rg-mono">{{ orDash(row.regression_id) }}</code>
          </template>
        </el-table-column>
        <el-table-column label="案例数" width="80">
          <template #default="{ row }">{{ orDash(row.case_count) }}</template>
        </el-table-column>
        <el-table-column label="通过" width="70">
          <template #default="{ row }">
            <span class="cnt-ok">{{ orDash(row.passed_count) }}</span>
          </template>
        </el-table-column>
        <el-table-column label="失败" width="70">
          <template #default="{ row }">
            <span :class="row.failed_count ? 'cnt-ng' : ''">{{ orDash(row.failed_count) }}</span>
          </template>
        </el-table-column>
        <el-table-column label="app 版本" width="130">
          <template #default="{ row }">
            <code class="rg-mono">{{ orDash(row.app_version) }}</code>
          </template>
        </el-table-column>
        <el-table-column label="模型版本" min-width="150">
          <template #default="{ row }">
            <code class="rg-mono">{{ orDash(row.model_version) }}</code>
          </template>
        </el-table-column>
      </el-table>
    </el-card>

    <el-card shadow="never" class="rg-card">
      <template #header>
        <div class="rg-head">
          <span>护栏演示</span>
          <span class="rg-head-sub">VERDICT GUARD DEMO</span>
          <el-button type="warning" plain size="small" class="rg-run"
                     :loading="guardLoading" @click="runGuardDemo">注入错误解释</el-button>
        </div>
      </template>
      <p class="guard-hint">
        向 verdict 护栏注入与事实不符的「模型解释」，验证护栏能否拦截错误结论（不调真实 LLM，演示文本写死）。
      </p>
      <div v-if="guardScenarios" class="guard-list">
        <div v-for="s in guardScenarios" :key="s.id" class="guard-item">
          <div class="guard-label">{{ s.label }} <code class="rg-mono">{{ s.id }}</code></div>
          <blockquote class="guard-injected">{{ s.injected }}</blockquote>
          <template v-if="s.caught">
            <el-alert type="error" :closable="false" show-icon class="guard-caught"
                      :title="'已拦截：' + (s.reason_text || s.reason || '')" />
            <div class="guard-answer-head">降级后的回答（护栏重写，只陈述事实）：</div>
            <pre class="guard-answer">{{ s.answer }}</pre>
          </template>
          <el-alert v-else type="success" :closable="false" show-icon
                    title="放行（解释与事实一致）" />
        </div>
      </div>
      <el-empty v-else description="点「注入错误解释」查看护栏拦截过程" :image-size="60" />
    </el-card>
  </div>
</template>

<style scoped>
.rg-card { margin-bottom: 12px; }
.rg-head { display: flex; align-items: center; gap: 8px; }
.rg-head-sub { font-size: 11px; color: #8b93a7; letter-spacing: 1px; }
.rg-run { margin-left: auto; }
.rg-mono { font-family: Consolas, monospace; font-size: 12px; color: #16233a; }
.rg-loading { padding: 12px; color: #8b93a7; font-size: 13px; }
.cnt-ok { color: #67c23a; font-weight: 700; }
.cnt-ng { color: #f56c6c; font-weight: 700; }

.rg-detail { padding: 4px 8px 8px; }
.case-block {
  border: 1px solid #e4e9f0; border-radius: 8px; padding: 8px 10px; margin-bottom: 10px;
  background: #fafbfd;
}
.case-head { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 6px; }
.case-pass { font-weight: 800; font-size: 14px; }
.case-pass.ok { color: #67c23a; }
.case-pass.ng { color: #f56c6c; }
.case-id { font-weight: 700; }
.case-label { font-size: 13px; color: #303133; }
.case-status { font-size: 12px; color: #8b93a7; }
.case-run { margin-left: auto; font-size: 11px; color: #8b93a7; }
.case-trend { font-size: 12px; color: #e6a23c; margin-bottom: 6px; }
.case-error { font-size: 12px; color: #f56c6c; margin-bottom: 6px; }
.check-table { margin-bottom: 6px; }
.check-table :deep(.check-fail) { background: #fef0f0; }
.check-table :deep(.check-fail td) { color: #f56c6c; }
.case-fp { font-size: 11px; color: #8b93a7; }

.guard-hint { font-size: 12px; color: #8b93a7; margin: 0 0 12px; }
.guard-list { display: flex; flex-direction: column; gap: 14px; }
.guard-item {
  border: 1px solid #e4e9f0; border-radius: 8px; padding: 10px 12px; background: #fafbfd;
}
.guard-label { font-size: 13px; font-weight: 600; color: #12294d; margin-bottom: 6px; }
.guard-injected {
  margin: 0 0 8px; padding: 8px 12px; border-left: 3px solid #c0c4cc;
  background: #f4f4f5; color: #606266; font-size: 13px; border-radius: 0 6px 6px 0;
}
.guard-caught { margin-bottom: 8px; }
.guard-answer-head { font-size: 12px; color: #8b93a7; margin-bottom: 4px; }
.guard-answer {
  margin: 0; padding: 10px 12px; background: #fff; border: 1px solid #e4e9f0;
  border-radius: 6px; font-size: 12px; color: #303133; white-space: pre-wrap;
  font-family: inherit; line-height: 1.6;
}
</style>

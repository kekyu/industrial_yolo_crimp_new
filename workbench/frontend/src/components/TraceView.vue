<script setup>
// 检测追溯页：列表 + 行展开四视图（概览 / 证据 / 推理链 / 时间线）
import { onMounted, ref } from 'vue'
import { ElMessage } from 'element-plus'
import EvidenceCards from './EvidenceCards.vue'

const traces = ref([])
const loading = ref(false)
const details = ref({})          // run_id -> 完整记录
const detailLoading = ref({})    // run_id -> bool

async function loadTraces() {
  loading.value = true
  try {
    const res = await fetch('/api/traces?limit=50')
    if (res.ok) {
      const data = await res.json()
      traces.value = data.traces || []
    }
  } catch (_) { /* 列表失败不吵用户 */ }
  finally { loading.value = false }
}

async function onExpand(row) {
  const id = row.run_id
  if (!id || details.value[id]) return
  detailLoading.value = { ...detailLoading.value, [id]: true }
  try {
    const res = await fetch('/api/trace/' + encodeURIComponent(id))
    if (!res.ok) throw new Error('not found')
    const data = await res.json()
    details.value = { ...details.value, [id]: data }
  } catch (_) {
    ElMessage.error('追溯详情读取失败：' + id)
  } finally {
    detailLoading.value = { ...detailLoading.value, [id]: false }
  }
}

const orDash = v => (v === null || v === undefined || v === '' ? '—' : v)
const shortHash = v => (v ? String(v).slice(0, 8) : '—')
const verdictTagType = v => (v === 'OK' ? 'success' : v === 'NG' ? 'danger' : v === 'UNKNOWN' ? 'warning' : 'info')

onMounted(loadTraces)
</script>

<template>
  <div>
    <el-card shadow="never">
      <template #header>
        <div class="tv-head">
          <span>检测追溯</span>
          <span class="tv-head-sub">TRACE REPLAY</span>
          <el-button size="small" plain class="tv-refresh" :loading="loading"
                     @click="loadTraces">刷新</el-button>
        </div>
      </template>
      <el-table :data="traces" size="small" stripe v-loading="loading"
                empty-text="还没有追溯记录，先跑一次检测"
                @expand-change="onExpand">
        <el-table-column type="expand">
          <template #default="{ row }">
            <div v-if="detailLoading[row.run_id]" class="tv-loading">加载中…</div>
            <div v-else-if="details[row.run_id]" class="tv-detail">
              <div class="tv-detail-ids">
                <span class="id-cell">
                  <span class="id-name">run_id</span>
                  <code class="id-val">{{ details[row.run_id].run_id || row.run_id }}</code>
                </span>
                <span class="id-cell">
                  <span class="id-name">condition_fingerprint</span>
                  <code class="id-val">{{ details[row.run_id].condition_fingerprint || '—' }}</code>
                </span>
                <span class="id-cell">
                  <span class="id-name">app_version</span>
                  <code class="id-val">{{ details[row.run_id].app_version || '—' }}</code>
                </span>
                <span class="id-cell">
                  <span class="id-name">model_version</span>
                  <code class="id-val">{{ details[row.run_id].model_version || '—' }}</code>
                </span>
              </div>
              <el-tabs>
                <el-tab-pane label="概览">
                  <template v-if="details[row.run_id].views && details[row.run_id].views.overview">
                    <div class="ov-grid">
                      <div class="ov-cell">
                        <span class="ov-name">结论</span>
                        <el-tag :type="verdictTagType(details[row.run_id].views.overview.verdict)"
                                size="small" effect="dark">
                          {{ orDash(details[row.run_id].views.overview.verdict) }}
                        </el-tag>
                      </div>
                      <div class="ov-cell">
                        <span class="ov-name">风险等级</span>
                        <b>{{ orDash(details[row.run_id].views.overview.risk_level) }}</b>
                      </div>
                      <div class="ov-cell">
                        <span class="ov-name">冲突</span>
                        <el-tag v-if="details[row.run_id].views.overview.conflict"
                                type="danger" size="small">存在冲突</el-tag>
                        <span v-else>无</span>
                      </div>
                      <div class="ov-cell">
                        <span class="ov-name">证据可用</span>
                        <b>{{ orDash(details[row.run_id].views.overview.evidence_ok) }}</b>
                        <span v-if="(details[row.run_id].views.overview.unavailable || []).length"
                              class="ov-na">
                          不可用：{{ details[row.run_id].views.overview.unavailable.join('、') }}
                        </span>
                      </div>
                    </div>
                    <div v-if="(details[row.run_id].views.overview.failed_items || []).length"
                         class="ov-failed">
                      <div class="ov-sec">不通过项</div>
                      <el-tag v-for="(f, i) in details[row.run_id].views.overview.failed_items"
                              :key="i" type="danger" size="small" class="ov-fail-tag">
                        {{ f.name }}{{ f.value !== null && f.value !== undefined ? ' = ' + f.value + (f.unit || '') : '' }}
                      </el-tag>
                    </div>
                    <ul v-if="(details[row.run_id].views.overview.limitations || []).length"
                        class="ov-lims">
                      <li v-for="(t, i) in details[row.run_id].views.overview.limitations"
                          :key="i">{{ t }}</li>
                    </ul>
                  </template>
                  <el-empty v-else description="无概览数据" :image-size="50" />
                </el-tab-pane>
                <el-tab-pane label="证据">
                  <EvidenceCards
                    :cards="(details[row.run_id].views && details[row.run_id].views.evidence
                             && details[row.run_id].views.evidence.cards) || []" />
                </el-tab-pane>
                <el-tab-pane label="推理链">
                  <el-table
                    :data="(details[row.run_id].views && details[row.run_id].views.reasoning
                            && details[row.run_id].views.reasoning.steps) || []"
                    size="small" border empty-text="无推理步骤">
                    <el-table-column prop="no" label="#" width="52" />
                    <el-table-column prop="title" label="步骤" width="160">
                      <template #default="{ row: s }">{{ orDash(s.title) }}</template>
                    </el-table-column>
                    <el-table-column label="说明">
                      <template #default="{ row: s }">{{ orDash(s.desc) }}</template>
                    </el-table-column>
                    <el-table-column label="依据" width="120">
                      <template #default="{ row: s }">
                        <el-tag v-for="b in (s.basis || [])" :key="b" size="small"
                                type="info" class="tv-basis-tag">{{ b }}</el-tag>
                        <span v-if="!(s.basis || []).length">—</span>
                      </template>
                    </el-table-column>
                    <el-table-column label="结果" width="200">
                      <template #default="{ row: s }">{{ orDash(s.result) }}</template>
                    </el-table-column>
                  </el-table>
                </el-tab-pane>
                <el-tab-pane label="时间线">
                  <ul class="tl-list"
                      v-if="details[row.run_id].views && details[row.run_id].views.timeline
                            && (details[row.run_id].views.timeline.events || []).length">
                    <li v-for="ev in details[row.run_id].views.timeline.events" :key="ev.seq"
                        class="tl-item">
                      <span class="tl-seq">{{ ev.seq }}</span>
                      <span class="tl-stage">{{ orDash(ev.stage) }}</span>
                      <span class="tl-note">{{ orDash(ev.note) }}</span>
                    </li>
                  </ul>
                  <el-empty v-else description="无时间线事件" :image-size="50" />
                  <div v-if="details[row.run_id].views && details[row.run_id].views.timeline
                             && details[row.run_id].views.timeline.time_cost"
                       class="tl-cost">
                    耗时：{{ JSON.stringify(details[row.run_id].views.timeline.time_cost) }}
                  </div>
                </el-tab-pane>
              </el-tabs>
            </div>
            <div v-else class="tv-loading">详情不可用</div>
          </template>
        </el-table-column>
        <el-table-column prop="created_at" label="时间" width="170">
          <template #default="{ row }">{{ orDash(row.created_at) }}</template>
        </el-table-column>
        <el-table-column label="run_id" min-width="180">
          <template #default="{ row }">
            <code class="tv-mono">{{ orDash(row.run_id) }}</code>
          </template>
        </el-table-column>
        <el-table-column label="型号" width="110">
          <template #default="{ row }">{{ row.article || '—' }}</template>
        </el-table-column>
        <el-table-column label="结论" width="90">
          <template #default="{ row }">
            <el-tag :type="verdictTagType(row.verdict)" size="small" effect="dark">
              {{ orDash(row.verdict) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column label="状态" width="110">
          <template #default="{ row }">{{ orDash(row.status) }}</template>
        </el-table-column>
        <el-table-column label="指纹" width="100">
          <template #default="{ row }">
            <code class="tv-mono" :title="row.image_hash">{{ shortHash(row.image_hash) }}</code>
          </template>
        </el-table-column>
      </el-table>
    </el-card>
  </div>
</template>

<style scoped>
.tv-head { display: flex; align-items: baseline; gap: 8px; }
.tv-head-sub { font-size: 11px; color: #8b93a7; letter-spacing: 1px; }
.tv-refresh { margin-left: auto; }
.tv-mono { font-family: Consolas, monospace; font-size: 12px; color: #16233a; }
.tv-loading { padding: 12px; color: #8b93a7; font-size: 13px; }

.tv-detail { padding: 4px 8px 8px; }
.tv-detail-ids { display: flex; gap: 18px; flex-wrap: wrap; margin-bottom: 8px; }
.id-cell { display: inline-flex; align-items: center; gap: 6px; }
.id-name { font-size: 11px; color: #8b93a7; }
.id-val {
  font-family: Consolas, monospace; font-size: 12px; color: #16233a;
  background: #f4f6fa; border: 1px solid #e4e9f0; border-radius: 4px; padding: 1px 6px;
}

.ov-grid { display: flex; gap: 24px; flex-wrap: wrap; margin-bottom: 10px; }
.ov-cell { display: flex; align-items: center; gap: 8px; font-size: 13px; color: #303133; }
.ov-name { font-size: 12px; color: #8b93a7; }
.ov-na { font-size: 12px; color: #e6a23c; }
.ov-sec { font-size: 12px; color: #8b93a7; margin-bottom: 6px; }
.ov-failed { margin-bottom: 10px; }
.ov-fail-tag { margin-right: 6px; }
.ov-lims { margin: 0; padding-left: 18px; color: #e6a23c; font-size: 12px; line-height: 1.8; }

.tv-basis-tag { margin-right: 4px; }

.tl-list { margin: 0; padding: 0; list-style: none; }
.tl-item {
  display: flex; gap: 12px; align-items: baseline; padding: 6px 0;
  border-bottom: 1px dashed #eef1f5; font-size: 13px;
}
.tl-seq {
  font-family: Consolas, monospace; color: #9aa4b2; min-width: 24px; text-align: right;
}
.tl-stage { font-weight: 600; color: #12294d; min-width: 100px; }
.tl-note { color: #606266; }
.tl-cost {
  margin-top: 10px; font-size: 12px; color: #8b93a7; font-family: Consolas, monospace;
}
</style>

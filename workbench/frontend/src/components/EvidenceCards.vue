<script setup>
// E1–E5 证据卡：横排五张（窄屏纵排），防御 null/缺失字段
import { computed } from 'vue'

const props = defineProps({
  cards: { type: Array, default: () => [] },
})

const list = computed(() => props.cards || [])

const STANCE_MAP = {
  support:     { text: '支持结论', cls: 'st-support' },
  oppose:      { text: '反对结论', cls: 'st-oppose' },
  neutral:     { text: '中性', cls: 'st-neutral' },
  unavailable: { text: '不可用', cls: 'st-na' },
}
const stanceOf = s => STANCE_MAP[s] || { text: s || '—', cls: 'st-na' }

const orDash = v => (v === null || v === undefined || v === '' ? '—' : v)

// E2 等带 deltas 的卡额外显示一行增量（如 CH +0.12）
function deltaLine(card) {
  const d = card && card.payload && card.payload.deltas
  if (!d || typeof d !== 'object') return ''
  const parts = Object.entries(d).map(([k, v]) =>
    k + ' ' + (typeof v === 'number' ? (v > 0 ? '+' : '') + v : v))
  return parts.join('；')
}
</script>

<template>
  <el-card shadow="never" class="evd-wrap">
    <template #header>
      <div class="evd-head">
        <span>证据卡 E1–E5</span>
        <span class="evd-head-sub">EVIDENCE CARDS</span>
      </div>
    </template>
    <div v-if="list.length" class="evd-row">
      <div v-for="card in list" :key="card.id || card.title" class="evd-card">
        <div class="evd-card-head">
          <span class="evd-id">{{ card.id || '—' }}</span>
          <span class="evd-title" :title="card.title">{{ card.title || '—' }}</span>
          <span :class="['evd-status', card.status === 'ok' ? 'ok' : 'na']">
            {{ card.status === 'ok' ? 'ok' : (card.status || 'unavailable') }}
          </span>
        </div>
        <div class="evd-stance-row">
          <span :class="['evd-stance', stanceOf(card.stance).cls]">
            {{ stanceOf(card.stance).text }}
          </span>
          <span v-if="card.kind" class="evd-kind">{{ card.kind }}</span>
        </div>
        <div class="evd-provider" :title="card.provider">{{ orDash(card.provider) }}</div>
        <div class="evd-summary">{{ orDash(card.summary) }}</div>
        <div v-if="deltaLine(card)" class="evd-deltas">{{ deltaLine(card) }}</div>
        <ul v-if="card.limitations && card.limitations.length" class="evd-lims">
          <li v-for="(t, i) in card.limitations" :key="i">{{ t }}</li>
        </ul>
      </div>
    </div>
    <el-empty v-else description="暂无证据卡（本次响应未携带 evidence）" :image-size="60" />
  </el-card>
</template>

<style scoped>
.evd-wrap { margin-bottom: 12px; }
.evd-head { display: flex; align-items: baseline; gap: 8px; }
.evd-head-sub { font-size: 11px; color: #8b93a7; letter-spacing: 1px; }

.evd-row {
  display: grid; gap: 10px;
  grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
}
@media (max-width: 900px) {
  .evd-row { grid-template-columns: 1fr; }
}
.evd-card {
  border: 1px solid #e4e9f0; border-radius: 8px; padding: 10px 12px;
  background: #fafbfd; display: flex; flex-direction: column; gap: 6px;
  min-width: 0;
}
.evd-card-head { display: flex; align-items: center; gap: 6px; }
.evd-id { font-weight: 700; font-size: 13px; color: #12294d; font-family: Consolas, monospace; }
.evd-title {
  font-size: 12px; color: #303133; flex: 1; min-width: 0;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.evd-status {
  font-size: 10px; border-radius: 8px; padding: 1px 8px; font-weight: 600;
}
.evd-status.ok { color: #67c23a; background: #f0f9eb; border: 1px solid #c2e7b0; }
.evd-status.na { color: #909399; background: #f4f4f5; border: 1px solid #d3d4d6; }

.evd-stance-row { display: flex; align-items: center; gap: 6px; }
.evd-stance { font-size: 11px; border-radius: 4px; padding: 1px 8px; font-weight: 600; }
.st-support { color: #1d63e0; background: #e8f0fe; border: 1px solid #cfe0f8; }
.st-oppose  { color: #f56c6c; background: #fef0f0; border: 1px solid #fbc4c4; }
.st-neutral { color: #909399; background: #f4f4f5; border: 1px solid #d3d4d6; }
.st-na      { color: #909399; background: #f4f4f5; border: 1px solid #d3d4d6; }
.evd-kind { font-size: 10px; color: #9aa4b2; }

.evd-provider {
  font-size: 11px; color: #8b93a7; font-family: Consolas, monospace;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.evd-summary { font-size: 12px; color: #303133; line-height: 1.5; word-break: break-all; }
.evd-deltas {
  font-size: 11px; color: #1d63e0; font-family: Consolas, monospace;
  background: #eef4fd; border-radius: 4px; padding: 2px 6px;
}
.evd-lims { margin: 0; padding-left: 16px; color: #e6a23c; font-size: 11px; line-height: 1.6; }
</style>

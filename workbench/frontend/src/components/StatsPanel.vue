<script setup>
// 数据面板：ECharts 图表区（懒加载，切到"数据面板"才拉包）
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'
import * as echarts from 'echarts/core'
import { BarChart, LineChart, PieChart } from 'echarts/charts'
import {
  GridComponent, LegendComponent, TooltipComponent,
} from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'

echarts.use([BarChart, LineChart, PieChart, GridComponent,
             LegendComponent, TooltipComponent, CanvasRenderer])

const props = defineProps({ stats: { type: Object, default: null } })

const BLUE = '#1d63e0'
const GREEN = '#2ed573'
const RED = '#f0563d'
const AMBER = '#e6a23c'
const GRAY = '#c0c4cc'

const chartEls = {}
const charts = {}
let ro = null
let S = null   // 当前 stats 快照, 渲染函数共用

function initChart(name) {
  if (charts[name]) return charts[name]
  const el = chartEls[name]
  if (!el) return null
  charts[name] = echarts.init(el)
  return charts[name]
}

const shortName = name => (name || '').length > 12 ? name.slice(0, 12) + '…' : name

function renderOkNg() {
  const c = initChart('okng')
  if (!c) return
  const { ok = 0, ng = 0 } = S.stats || {}
  c.setOption({
    tooltip: { trigger: 'item', formatter: '{b}: {c} ({d}%)' },
    legend: { bottom: 0, icon: 'circle', textStyle: { fontSize: 12 } },
    series: [{
      type: 'pie', radius: ['45%', '70%'], center: ['50%', '44%'],
      label: { show: false },
      data: [
        { name: 'OK 合格', value: ok, itemStyle: { color: GREEN } },
        { name: 'NG 不合格', value: ng, itemStyle: { color: RED } },
      ],
      emphasis: { label: { show: true, fontWeight: 'bold' } },
    }],
  })
}

function renderTrend() {
  const c = initChart('trend')
  if (!c) return
  const trend = S.trend || []
  const series = [
    ['ch', '压接高度', BLUE, 0],
    ['cw', '压接宽度', '#3a9fe0', 0],
    ['la', '支撑间距', '#7d6fd8', 0],
    ['aw', '支撑角', AMBER, 1],
  ].map(([key, label, color, yIdx]) => ({
    name: label, type: 'line', smooth: true, showSymbol: false,
    yAxisIndex: yIdx, itemStyle: { color }, lineStyle: { width: 2 },
    data: trend.map(t => t[key]),
  }))
  c.setOption({
    tooltip: { trigger: 'axis' },
    legend: { top: 0, icon: 'circle', textStyle: { fontSize: 12 } },
    grid: { left: 40, right: 48, top: 30, bottom: 24 },
    xAxis: { type: 'category', data: trend.map(t => t.time),
             axisLabel: { fontSize: 11 } },
    yAxis: [
      { type: 'value', name: 'mm', axisLabel: { fontSize: 10 } },
      { type: 'value', name: 'deg', splitLine: { show: false },
        axisLabel: { fontSize: 10 } },
    ],
    series,
  })
}

function renderDefects() {
  const c = initChart('defects')
  if (!c) return
  const fails = S.metric_fails || []
  c.setOption({
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
    grid: { left: 40, right: 16, top: 24, bottom: 24 },
    xAxis: { type: 'category', data: fails.map(f => f.label),
             axisLabel: { fontSize: 11 } },
    yAxis: { type: 'value', minInterval: 1, axisLabel: { fontSize: 10 } },
    series: [{
      type: 'bar', data: fails.map(f => f.fails), barWidth: '45%',
      itemStyle: { color: RED, borderRadius: [3, 3, 0, 0] },
      label: { show: true, position: 'top', fontSize: 11, color: '#303133' },
    }],
  })
}

function renderAiVerdicts() {
  const c = initChart('aiv')
  if (!c) return
  const arr = S.ai_verdicts || []
  const colors = { 同意: GREEN, 存疑: AMBER, 未二诊: GRAY }
  c.setOption({
    tooltip: { trigger: 'item', formatter: '{b}: {c} ({d}%)' },
    legend: { bottom: 0, icon: 'circle', textStyle: { fontSize: 12 } },
    series: [{
      type: 'pie', radius: ['45%', '70%'], center: ['50%', '44%'],
      label: { show: false },
      data: arr.map(v => ({
        name: v.name, value: v.value,
        itemStyle: { color: colors[v.name] || BLUE },
      })),
      emphasis: { label: { show: true, fontWeight: 'bold' } },
    }],
  })
}

function renderBatches() {
  const c = initChart('batches')
  if (!c) return
  const bs = S.batches || []
  c.setOption({
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
    legend: { top: 0, icon: 'circle', textStyle: { fontSize: 12 } },
    grid: { left: 40, right: 16, top: 30, bottom: 46 },
    xAxis: { type: 'category', data: bs.map(b => shortName(b.name)),
             axisLabel: { fontSize: 10, rotate: 30 } },
    yAxis: { type: 'value', minInterval: 1, axisLabel: { fontSize: 10 } },
    series: [
      { name: 'OK', type: 'bar', stack: 's', data: bs.map(b => b.ok),
        itemStyle: { color: GREEN } },
      { name: 'NG', type: 'bar', stack: 's', data: bs.map(b => b.ng),
        itemStyle: { color: RED } },
      { name: '其他', type: 'bar', stack: 's', data: bs.map(b => b.other),
        itemStyle: { color: GRAY } },
    ],
  })
}

function render() {
  S = props.stats
  if (!S) return
  renderOkNg()
  renderTrend()
  renderDefects()
  renderAiVerdicts()
  renderBatches()
}

watch(() => props.stats, () => render())

onMounted(() => {
  render()
  ro = new ResizeObserver(() => Object.values(charts).forEach(c => c.resize()))
  Object.values(chartEls).forEach(el => el && ro.observe(el))
})

onBeforeUnmount(() => {
  if (ro) ro.disconnect()
  Object.values(charts).forEach(c => c.dispose())
})
</script>

<template>
  <div class="stats-panel">
    <div class="stat-row">
      <div class="stat-card stat-today">
        <div class="stat-num">{{ stats ? stats.today_count : 0 }}</div>
        <div class="stat-name">今日检测</div>
        <div class="stat-sub">SAMPLES TODAY</div>
      </div>
      <div class="stat-card">
        <div class="stat-num">{{ stats ? stats.stats.total : 0 }}</div>
        <div class="stat-name">累计确认</div>
        <div class="stat-sub">TOTAL RECORDS</div>
      </div>
      <div class="stat-card stat-ok">
        <div class="stat-num">{{ stats ? stats.stats.ok : 0 }}</div>
        <div class="stat-name">人工 OK</div>
        <div class="stat-sub">PASS</div>
      </div>
      <div class="stat-card stat-ng">
        <div class="stat-num">{{ stats ? stats.stats.ng : 0 }}</div>
        <div class="stat-name">人工 NG</div>
        <div class="stat-sub">FAIL</div>
      </div>
      <div class="stat-card stat-mis">
        <div class="stat-num">{{ stats ? stats.stats.mismatch : 0 }}</div>
        <div class="stat-name">算法/人工不一致</div>
        <div class="stat-sub">MISMATCH</div>
      </div>
    </div>

    <div class="chart-row">
      <div class="chart-card">
        <div class="chart-head">OK / NG 分布</div>
        <div class="chart-body" :ref="el => chartEls['okng'] = el"></div>
      </div>
      <div class="chart-card">
        <div class="chart-head">AI 复核意见分布</div>
        <div class="chart-body" :ref="el => chartEls['aiv'] = el"></div>
      </div>
    </div>

    <div class="chart-row">
      <div class="chart-card">
        <div class="chart-head">尺寸趋势（最近确认记录）</div>
        <div class="chart-body chart-trend" :ref="el => chartEls['trend'] = el"></div>
      </div>
    </div>

    <div class="chart-row">
      <div class="chart-card">
        <div class="chart-head">缺陷统计（各指标不合格次数）</div>
        <div class="chart-body" :ref="el => chartEls['defects'] = el"></div>
      </div>
      <div class="chart-card">
        <div class="chart-head">批次统计（样本 OK / NG）</div>
        <div class="chart-body" :ref="el => chartEls['batches'] = el"></div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.stats-panel { display: flex; flex-direction: column; gap: 12px; }

.stat-row {
  display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px;
}
.stat-card {
  background: #fff; border: 1px solid #e4e9f0; border-radius: 8px;
  padding: 14px 16px; box-shadow: 0 1px 2px rgba(31, 45, 61, 0.05);
}
.stat-today { border-top: 3px solid #1d63e0; }
.stat-ok    { border-top: 3px solid #2ed573; }
.stat-ng    { border-top: 3px solid #f0563d; }
.stat-mis   { border-top: 3px solid #e6a23c; }
.stat-num {
  font-size: 28px; font-weight: 700; color: #12294d;
  font-variant-numeric: tabular-nums; line-height: 1.1;
}
.stat-today .stat-num { color: #1d63e0; }
.stat-ok .stat-num { color: #27a85f; }
.stat-ng .stat-num { color: #f0563d; }
.stat-mis .stat-num { color: #e6a23c; }
.stat-name { font-size: 13px; color: #303133; margin-top: 4px; }
.stat-sub {
  font-size: 10px; color: #9aa4b2; letter-spacing: 0.08em;
  text-transform: uppercase; margin-top: 2px;
}

.chart-row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
.chart-row .chart-card { min-width: 0; }
.chart-card {
  background: #fff; border: 1px solid #e4e9f0; border-radius: 8px;
  box-shadow: 0 1px 2px rgba(31, 45, 61, 0.05); overflow: hidden;
}
.chart-head {
  font-size: 13px; font-weight: 600; color: #12294d;
  padding: 10px 14px; border-bottom: 1px solid #eef1f5;
  background: linear-gradient(180deg, #f7f9fc, #f0f3f8);
}
.chart-body { height: 220px; padding: 6px; }
.chart-body.chart-trend { height: 250px; }
</style>

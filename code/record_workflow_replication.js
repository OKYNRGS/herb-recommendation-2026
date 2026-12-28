export const meta = {
  name: 'herb-record-prescriptions-replication',
  description: '对每一组训练中从未出现过的症状组合，由大模型逐组推理一张最可能的中药处方（先辨证型、再想方剂、再汇总），结果分批写入 JSON；低并发运行，遇到限流自动降速重试',
  phases: [
    { title: '词表', detail: '读取候选药列表并核对指纹' },
    { title: '逐组处方', detail: '每批 20 组症状' },
  ],
}

const DIR = 'd:/VScode/course/WEB/.scratch_v8/knowledge'
const START_C = 3, MAX_C = 6, MAX_ATTEMPTS = 4, MAX_FAIL_STREAK = 10
const N = (args && args.nBatches) || 90
const FP = (args && args.fingerprint) || null
const pad = (i) => String(i).padStart(3, '0')
const fp = (arr) => arr.join('').split('').reduce((a, c) => (a * 31 + c.codePointAt(0)) >>> 0, 7)

const VOCAB = { type: 'object', properties: { herbs: { type: 'array', items: { type: 'string' } } }, required: ['herbs'] }
const SUMMARY = {
  type: 'object',
  properties: {
    written: { type: 'boolean' }, file: { type: 'string' }, n_rows: { type: 'integer' },
    rows: { type: 'array', items: { type: 'object', properties: { id: { type: 'integer' }, herbs: { type: 'array', items: { type: 'array', items: {} } } }, required: ['id', 'herbs'] } },
  },
  required: ['written'],
}

async function loadHerbs() {
  for (let attempt = 1; attempt <= 3; attempt++) {
    const v = await agent(`用 Read 工具读取文件 ${DIR}/vocab.json（UTF-8 编码的 JSON 对象，键为 symptoms、herbs、rareHerbs，值都是字符串数组）。只把 herbs 数组（805 味候选药的名称，按 item_id 升序）通过 StructuredOutput 原样返回：元素个数、顺序、每个字都不能改动。`, { label: `读取词表（第 ${attempt} 次）`, phase: '词表', schema: VOCAB, effort: 'low' })
    if (!v) continue
    if (fp(v.herbs) === FP) return v.herbs
    log(`词表与文件不一致（${v.herbs.length} 味），重读`)
  }
  return null
}

const HERB = await loadHerbs()
if (!HERB) return { error: '词表读取失败' }
const HERBSET = new Set(HERB)

function prompt(b) {
  return `你是中医师，精通方剂学与中医内、外、妇、儿各科，也熟悉现代中医门诊的处方习惯。只凭你自己的中医药知识作答，不要去读数据文件，也不要猜测数据集的规律。思考从简。

任务：文件 ${DIR}/rbatches2/batch_${pad(b)}.json 里有若干组症状（JSON：{"batch": 批号, "sets": [{"id": 编号, "symptoms": [症状, ...]}]}），每一组是一位患者记录的全部症状。对每一组：
(1) 判断最可能的 1–3 个证型及各自的可能性；
(2) 想到每个证型对应的代表方剂（古方或现代常用方）；
(3) 把这些方剂汇总，从候选药列表里选出 8–14 味最可能出现在这位患者处方中的中药，并给出把握 conf：3 = 很可能在处方里（要药或基础药）；2 = 可能；1 = 有一定可能（加减时才用）。
同一组症状可能来自不同证型时，按证型的可能性综合权衡，不要只给一个证型的方。

硬性规则：
1. 药名必须逐字取自候选药列表（共 ${HERB.length} 味），一个字都不能改；不在列表里的药一律不要输出。输出前逐个核对。
2. 每一组都要作答，id 原样照抄，rows 的顺序与文件一致。
3. 症状是古书术语时按本义理解（如“慢惊”指慢惊风、“阴挺”指子宫脱垂、“蟹睛”指黑睛溃破穿孔）。

候选药列表（${HERB.length} 味，逐字选用）：
${HERB.join('、')}

第一步：用 Read 工具读取 ${DIR}/rbatches2/batch_${pad(b)}.json。
第二步：用 Write 工具把结果保存为 JSON 文件 ${DIR}/record_rx2/batch_${pad(b)}.json，内容格式：{"batch": ${b}, "rows": [{"id": 编号, "herbs": [["药名", 把握], ...]}, ...]}。文件内容必须是合法的 JSON（键和字符串都用双引号）。
第三步：文件写成功后，通过 StructuredOutput 返回 {"written": true, "file": "${DIR}/record_rx2/batch_${pad(b)}.json", "n_rows": 组数}，不要重复返回 rows。
只有 Write 失败时，才通过 StructuredOutput 返回 {"written": false, "rows": [...与文件内容相同的 rows...]}。`
}

const state = { done: {}, givenUp: {}, attempts: {}, C: START_C, failStreak: 0 }
async function runJobs(jobs) {
  let pending = jobs.slice(), streak = 0
  while (pending.length && state.failStreak < MAX_FAIL_STREAK) {
    const ready = pending.filter((j) => j.deps.every((d) => d in state.done || d in state.givenUp))
    if (!ready.length) { for (const j of pending) state.givenUp[j.id] = '依赖的任务失败'; break }
    const wave = ready.slice(0, state.C)
    const res = await parallel(wave.map((j) => () => j.run(state.done)))
    let bad = 0
    wave.forEach((j, i) => {
      state.attempts[j.id] = (state.attempts[j.id] || 0) + 1
      if (res[i] === null || res[i] === undefined) {
        bad += 1
        state.failStreak += 1
        if (state.attempts[j.id] >= MAX_ATTEMPTS) { state.givenUp[j.id] = `重试 ${MAX_ATTEMPTS} 次仍失败`; log(`放弃：${j.label}`) }
        else log(`失败（第 ${state.attempts[j.id]} 次，多为限流）：${j.label}`)
      } else {
        state.done[j.id] = res[i]
      }
    })
    pending = pending.filter((j) => !(j.id in state.done) && !(j.id in state.givenUp))
    if (bad > 0) { state.C = Math.max(1, Math.floor(state.C / 2)); streak = 0; log(`并发降到 ${state.C}，稍后重试失败的任务`) }
    else { state.failStreak = 0; streak += 1; if (streak >= 3 && state.C < MAX_C) { state.C += 1; streak = 0; log(`连续顺利，并发升到 ${state.C}`) } }
  }
  return pending.filter((j) => !(j.id in state.done) && !(j.id in state.givenUp))
}

const jobs = Array.from({ length: N }, (_, b) => ({
  id: `R${pad(b)}`, label: `逐组处方 ${pad(b)}`, deps: [],
  run: () => agent(prompt(b), { label: `逐组处方 ${pad(b)}`, phase: '逐组处方', schema: SUMMARY, effort: 'medium' }).then((v) => {
    if (!v) return null
    const rows = Array.isArray(v.rows) ? v.rows : null
    if (!v.written && !rows) return null
    let kept = 0
    for (const r of rows || []) for (const pair of (r.herbs || [])) if (Array.isArray(pair) && HERBSET.has(String(pair[0] == null ? '' : pair[0]).trim().replace(/\s+/g, ''))) kept += 1
    if (rows) log(`${pad(b)}：${rows.length} 组，Write 未成功（结果随返回值带回）`)
    return { batch: b, written: !!v.written, n: v.n_rows == null ? (rows ? rows.length : null) : v.n_rows, kept: v.written ? null : kept, rows: v.written ? null : rows }
  }),
}))
const unfinished = await runJobs(jobs)
const fallbackRows = {}
let written = 0
for (const r of Object.values(state.done)) if (r) { if (r.written) written += 1; else fallbackRows[r.batch] = { rows: r.rows, kept: r.kept } }
return {
  batches: N, filesWritten: written,
  done: jobs.filter((j) => j.id in state.done).map((j) => j.id).length,
  failed: jobs.filter((j) => !(j.id in state.done)).map((j) => `${j.id}（${state.givenUp[j.id] || '未完成'}）`),
  finalConcurrency: state.C, fallbackRows,
}

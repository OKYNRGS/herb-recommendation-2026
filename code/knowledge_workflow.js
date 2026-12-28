export const meta = {
  name: 'herb-knowledge-table',
  description: '为 390 个症状写“症状 → 候选中药”表，并为 298 味训练中未出现或罕见的药反查“中药 → 所治症状”：多个独立视角生成、合并后交叉核对，结果分批写入 JSON 文件；低并发运行，遇到限流自动降速重试',
  phases: [
    { title: '词表', detail: '读取词表文件并核对指纹' },
    { title: '反向生成', detail: '298 味药分 15 批，每批 2 个独立视角' },
    { title: '反向核对', detail: '逐批删牵强、补遗漏，写入文件' },
    { title: '正向生成', detail: '390 个症状分 20 批，每批 3 个独立视角' },
    { title: '正向核对', detail: '逐批删不当、补遗漏，写入文件' },
    { title: '补查', detail: '核对后仍几乎没有适应症的未见药再查一遍' },
  ],
}

const DIR = 'd:/VScode/course/WEB/.scratch_v8/knowledge'
const START_C = 3, MAX_C = 6, MAX_ATTEMPTS = 4, MAX_FAIL_STREAK = 10
const EFFORT_GEN = 'medium', EFFORT_VERIFY = 'medium'       // 不设的话会继承主会话的 max：每个代理先深思一万多 token，总耗时翻倍
const UNSEEN_FROM = (args && args.unseenFrom) || 675
const FP = (args && args.fingerprints) || {}

const fp = (arr) => arr.join('').split('').reduce((a, c) => (a * 31 + c.codePointAt(0)) >>> 0, 7)
const chunk = (a, n) => Array.from({ length: Math.ceil(a.length / n) }, (_, i) => a.slice(i * n, i * n + n))
const pad = (i) => String(i).padStart(2, '0')
const tidy = (s) => String(s == null ? '' : s).trim().replace(/^[\d①-⑳]+[.、．)）]\s*/, '').replace(/\s+/g, '')
const clamp = (v) => Math.min(3, Math.max(1, Math.round(Number(v) || 1)))

const COMMON = '你是中医药专家（中药学、方剂学，兼通中医内、外、妇、儿各科）。只凭你自己的中医药知识作答，不要去读数据集文件，也不要猜测数据集的规律。思考从简，把精力放在准确回忆上，不要展开长篇推理。'
const LENS = [
  { key: '方剂', text: '视角：方剂学。先想治疗该症状的代表性方剂（如头痛的川芎茶调散、九味羌活汤），再从候选药里选出这些方剂中真正针对该症状的药。' },
  { key: '中药主治', text: '视角：中药学主治。逐类查看候选药列表（解表、清热、化痰止咳、安神、补虚……以及现代常用中药、地方习用药和食疗之品），凡功效主治与该症状吻合的都选出来，按吻合程度给 strength。' },
  { key: '门诊处方', text: '视角：门诊处方。你是中医师，病人在主症之外还带着这个症状，你在处方里会加哪些药来专门处理它（对药、经验用药、中成药里的常见成分）？按实际使用频率给 strength。' },
]
const RLENS = [
  { key: '本草', text: '视角：本草与中药学。按该药的传统功效（性味归经、功效主治）判断它对症哪些症状。' },
  { key: '现代临床', text: '视角：现代临床。按该药在现代中医门诊、中成药、经验方、地方民间用药中的实际用途判断它对症哪些症状；食疗之品按它的食疗作用判断。' },
]

const VOCAB = { type: 'object', properties: { symptoms: { type: 'array', items: { type: 'string' } }, herbs: { type: 'array', items: { type: 'string' } }, rareHerbs: { type: 'array', items: { type: 'string' } } }, required: ['symptoms', 'herbs', 'rareHerbs'] }
const PICK = { type: 'object', properties: { herb: { type: 'string' }, strength: { type: 'integer', minimum: 1, maximum: 3 } }, required: ['herb', 'strength'] }
const GEN = { type: 'object', properties: { rows: { type: 'array', items: { type: 'object', properties: { symptom: { type: 'string' }, herbs: { type: 'array', items: PICK } }, required: ['symptom', 'herbs'] } } }, required: ['rows'] }
const SPICK = { type: 'object', properties: { symptom: { type: 'string' }, strength: { type: 'integer', minimum: 1, maximum: 3 } }, required: ['symptom', 'strength'] }
const RGEN = { type: 'object', properties: { rows: { type: 'array', items: { type: 'object', properties: { herb: { type: 'string' }, symptoms: { type: 'array', items: SPICK } }, required: ['herb', 'symptoms'] } } }, required: ['rows'] }
const PAIR = { type: 'object', properties: { herb: { type: 'string' }, votes: { type: 'integer' }, strength: { type: 'integer' } }, required: ['herb', 'votes', 'strength'] }
const SPAIR = { type: 'object', properties: { symptom: { type: 'string' }, votes: { type: 'integer' }, strength: { type: 'integer' } }, required: ['symptom', 'votes', 'strength'] }
const VER = { type: 'object', properties: { written: { type: 'boolean' }, file: { type: 'string' }, n_rows: { type: 'integer' }, n_pairs: { type: 'integer' }, thin: { type: 'array', items: { type: 'string' } }, rows: { type: 'array', items: { type: 'object', properties: { symptom: { type: 'string' }, herbs: { type: 'array', items: PAIR }, herb: { type: 'string' }, symptoms: { type: 'array', items: SPAIR } } } } }, required: ['written'] }

function fwdPrompt(item, lens) {
  return `${COMMON}

任务：为下面 ${item.names.length} 个症状各写一行“症状 → 常用中药”。

硬性规则：
1. herb 必须逐字取自候选药列表（共 ${HERB.length} 味），一个字都不能改；不在列表里的药一律不要输出。输出前逐个核对。
2. 每个症状给 8–15 味：只选临床上确实常用于该症状的药，宁缺毋滥；把握不大的不要选。
3. strength：3 = 治疗该症状的要药或首选药；2 = 常用药；1 = 可用，多在加减或配合时使用。
4. 症状名（symptom）原样照抄，不要改写。

候选药列表（${HERB.length} 味，逐字选用）：
${HERB.join('、')}

${lens.text}

需要作答的症状（原样照抄）：
${item.names.map((s, i) => `${i + 1}. ${s}`).join('\n')}

通过 StructuredOutput 返回 rows：每个症状一个对象 {symptom, herbs:[{herb, strength}]}，顺序与上面一致，不要遗漏症状。`
}

function revPrompt(item, lens) {
  return `${COMMON}

任务：下面列出了若干味中药。对每一味，写出它能治疗的症状；症状名必须逐字取自后面的症状列表。

硬性规则：
1. symptom 必须逐字取自症状列表（共 ${SYM.length} 个），一个字都不能改；输出前逐个核对。
2. 每味药写 2–8 个症状，只写它确实主治或常用对症的；把握不大的不要写。
3. strength：3 = 该药的主要适应症，2 = 常用，1 = 偶尔用到或作辅助。

症状列表（${SYM.length} 个）：
${SYM.join('、')}

${lens.text}

需要作答的药：
${item.names.map((s, i) => `${i + 1}. ${s}`).join('\n')}

通过 StructuredOutput 返回 rows：每味药一个对象 {herb, symptoms:[{symptom, strength}]}，顺序与上面一致、不要遗漏。`
}

function fwdVerifyPrompt(item, merged) {
  const lines = merged.map((r, k) => `${k + 1}. ${r.symptom}：` + (r.herbs.length ? r.herbs.map((h) => `${h.herb}(${h.votes},${(h.sum / h.votes).toFixed(1)})`).join('、') : '（空）')).join('\n')
  return `${COMMON}

任务：严格审核一张合并后的“症状 → 常用中药”表。表中每个症状的药由三位专家独立给出后合并，括号里是（几位专家选了它，平均强度）。

要做的事：
(a) 删：主治与该症状不符、明显牵强的药要删掉。票数高不等于对，三位专家都选了但明显不对的也要删。
(b) 补：确实常用于该症状、表里却没有的药要补上，每个症状最多补 3 味。
(c) 每个症状最终保留 8–15 味（适应症很窄的症状可以少于 8 味），并给出 strength（整数 1–3：3 = 治疗该症状的要药或首选药，2 = 常用药，1 = 可用，多在加减或配合时使用）。

硬性规则：药名必须逐字取自候选药列表；症状名原样照抄；rows 的顺序与上表一致、不要遗漏症状；保留下来的药 votes 沿用括号里的票数，补上的药 votes 填 0。thin 里列出最终不足 3 味药的症状名（没有就给空数组）。

候选药列表（${HERB.length} 味）：
${HERB.join('、')}

待审核的表：
${lines}

第一步：用 Write 工具把结果保存为 JSON 文件 ${item.file}，内容格式：{"batch": ${item.id}, "kind": "${item.kind}", "rows": [{"symptom": "症状名", "herbs": [{"herb": "药名", "votes": 票数, "strength": 强度}]}]}。文件内容必须是合法的 JSON（键和字符串都用双引号）。
第二步：文件写成功后，通过 StructuredOutput 返回 {"written": true, "file": "${item.file}", "n_rows": 症状数, "n_pairs": 药味总数, "thin": []}，不要在返回值里重复 rows。
只有 Write 失败时，才通过 StructuredOutput 返回 {"written": false, "thin": [], "rows": [...与文件内容相同的 rows...]}。`
}

function revVerifyPrompt(item, merged) {
  const lines = merged.map((r, k) => `${k + 1}. ${r.herb}：` + (r.symptoms.length ? r.symptoms.map((s) => `${s.symptom}(${s.votes},${(s.sum / s.votes).toFixed(1)})`).join('、') : '（空）')).join('\n')
  return `${COMMON}

任务：严格审核一张合并后的“中药 → 所治症状”表（每味药的症状由两位专家独立给出后合并，括号里是（几位专家选了它，平均强度））。

要做的事：
(a) 删：该药并不主治、明显牵强的症状要删掉。票数高不等于对。
(b) 补：该药确实常用对症、表里却没有的症状要补上，每味药最多补 3 个。
(c) 每味药最终保留 2–8 个症状（最多不超过 10 个），并给出 strength（整数 1–3：3 = 该药的主要适应症，2 = 常用，1 = 偶尔用到或作辅助）。

硬性规则：症状名必须逐字取自症状列表；药名原样照抄；rows 的顺序与上表一致、不要遗漏；保留下来的症状 votes 沿用括号里的票数，补上的 votes 填 0。thin 里列出最终只剩 0–1 个症状的药名（没有就给空数组）。

症状列表（${SYM.length} 个）：
${SYM.join('、')}

待审核的表：
${lines}

第一步：用 Write 工具把结果保存为 JSON 文件 ${item.file}，内容格式：{"batch": ${item.id}, "kind": "${item.kind}", "rows": [{"herb": "药名", "symptoms": [{"symptom": "症状名", "votes": 票数, "strength": 强度}]}]}。文件内容必须是合法的 JSON（键和字符串都用双引号）。
第二步：文件写成功后，通过 StructuredOutput 返回 {"written": true, "file": "${item.file}", "n_rows": 药味数, "n_pairs": 症状总数, "thin": []}，不要在返回值里重复 rows。
只有 Write 失败时，才通过 StructuredOutput 返回 {"written": false, "thin": [], "rows": [...与文件内容相同的 rows...]}。`
}

function mergeForward(gens, names) {
  const rows = names.map((s) => ({ symptom: s, herbs: [] }))
  const at = new Map(names.map((s, i) => [s, i]))
  let droppedSym = 0, droppedHerb = 0
  const bad = []
  for (const g of gens) {
    if (!g || !Array.isArray(g.rows)) continue
    for (const r of g.rows) {
      const key = tidy(r && r.symptom)
      let i = at.get(key)
      if (i === undefined) i = names.findIndex((s) => key.includes(s))
      if (i === undefined || i < 0) { droppedSym += 1; continue }
      const m = new Map(rows[i].herbs.map((h) => [h.herb, h]))
      for (const p of (r.herbs || [])) {
        const name = tidy(p && p.herb)
        if (!HERBSET.has(name)) { droppedHerb += 1; if (bad.length < 8 && !bad.includes(name)) bad.push(name); continue }
        const st = clamp(p.strength)
        if (m.has(name)) { const h = m.get(name); h.votes += 1; h.sum += st } else { const h = { herb: name, votes: 1, sum: st }; rows[i].herbs.push(h); m.set(name, h) }
      }
    }
  }
  for (const r of rows) r.herbs.sort((a, b) => (b.votes - a.votes) || ((b.sum / b.votes) - (a.sum / a.votes)))
  return { merged: rows, droppedSym, droppedHerb, bad }
}

function mergeReverse(gens, names) {
  const rows = names.map((s) => ({ herb: s, symptoms: [] }))
  const at = new Map(names.map((s, i) => [s, i]))
  let droppedHerb = 0, droppedSym = 0
  const bad = []
  for (const g of gens) {
    if (!g || !Array.isArray(g.rows)) continue
    for (const r of g.rows) {
      const key = tidy(r && r.herb)
      let i = at.get(key)
      if (i === undefined) i = names.findIndex((s) => key.includes(s))
      if (i === undefined || i < 0) { droppedHerb += 1; continue }
      const m = new Map(rows[i].symptoms.map((s) => [s.symptom, s]))
      for (const p of (r.symptoms || [])) {
        const name = tidy(p && p.symptom)
        if (!SYMSET.has(name)) { droppedSym += 1; if (bad.length < 8 && !bad.includes(name)) bad.push(name); continue }
        const st = clamp(p.strength)
        if (m.has(name)) { const s = m.get(name); s.votes += 1; s.sum += st } else { const s = { symptom: name, votes: 1, sum: st }; rows[i].symptoms.push(s); m.set(name, s) }
      }
    }
  }
  for (const r of rows) r.symptoms.sort((a, b) => (b.votes - a.votes) || ((b.sum / b.votes) - (a.sum / a.votes)))
  return { merged: rows, droppedSym, droppedHerb, bad }
}

const countKept = (rows, kind) => rows.reduce((a, r) => a + ((kind === 'forward' ? r.herbs : r.symptoms) || []).filter((p) => p && (kind === 'forward' ? HERBSET.has(tidy(p.herb)) : SYMSET.has(tidy(p.symptom)))).length, 0)

function verifyJob(id, phase, label, deps, item, kind, build) {
  return {
    id, phase, label, deps,
    run: (done) => {
      const m = build(deps.map((d) => done[d]).filter(Boolean))
      const total = m.merged.reduce((a, r) => a + (kind === 'forward' ? r.herbs.length : r.symptoms.length), 0)
      const prompt = kind === 'forward' ? fwdVerifyPrompt(item, m.merged) : revVerifyPrompt(item, m.merged)
      return agent(prompt, { label, phase, schema: VER, effort: EFFORT_VERIFY }).then((v) => {
        if (!v) return null
        const rows = Array.isArray(v.rows) ? v.rows : null
        if (!v.written && !rows) return null
        const kept = rows ? countKept(rows, kind) : (Number.isFinite(v.n_pairs) ? v.n_pairs : null)
        const dropped = kind === 'forward' ? `，不在词表的药 ${m.droppedHerb} 个${m.bad.length ? '（如 ' + m.bad.slice(0, 4).join('、') + '）' : ''}` : `，不在词表的症状 ${m.droppedSym} 个`
        log(`${label}：合并 ${total} 对${dropped}，审核后保留 ${kept}，${v.written ? '文件已写' : '文件未写（结果随返回值带回）'}`)
        return { id, file: item.file, batch: item.id, kind: item.kind, merged: total, kept, written: !!v.written, thin: Array.isArray(v.thin) ? v.thin : [], rows: v.written ? null : rows }
      })
    },
  }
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

async function loadVocab() {
  for (let attempt = 1; attempt <= 3; attempt++) {
    const v = await agent(`用 Read 工具读取文件 ${DIR}/vocab.json（UTF-8 编码的 JSON 对象，键为 symptoms、herbs、rareHerbs，值都是字符串数组）。把这三个数组通过 StructuredOutput 原样返回：元素个数、顺序、每个字都不能改动，不要增删或改写任何名称。`, { label: `读取词表（第 ${attempt} 次）`, phase: '词表', schema: VOCAB })
    if (!v) { log(`读取词表第 ${attempt} 次失败`); continue }
    if (fp(v.symptoms) === FP.symptoms && fp(v.herbs) === FP.herbs && fp(v.rareHerbs) === FP.rareHerbs) return v
    log(`词表与文件不一致（症状 ${v.symptoms.length} 个、药 ${v.herbs.length} 个、稀有药 ${v.rareHerbs.length} 个），重读`)
  }
  return null
}

const vocab = await loadVocab()
if (!vocab) return { error: '词表读取失败' }
const SYM = vocab.symptoms, HERB = vocab.herbs
const HERBSET = new Set(HERB), SYMSET = new Set(SYM)
const RARE = vocab.rareHerbs.filter((h) => HERBSET.has(h))
const UNSEEN = HERB.slice(UNSEEN_FROM)
const UNSEENSET = new Set(UNSEEN)
log(`症状 ${SYM.length} 个，候选药 ${HERB.length} 味（其中训练中未出现 ${UNSEEN.length} 味），罕见药 ${RARE.length} 味`)

const fwdBatches = chunk(SYM, 20).map((names, i) => ({ id: i, names, file: `${DIR}/forward_${pad(i)}.json`, kind: 'forward' }))
const revBatches = chunk([...UNSEEN, ...RARE], 20).map((names, i) => ({ id: i, names, file: `${DIR}/reverse_${pad(i)}.json`, kind: 'reverse' }))
log(`正向 ${fwdBatches.length} 批 ×（3 个视角 + 核对）；反向 ${revBatches.length} 批 ×（2 个视角 + 核对），反向先做`)

function reverseJobs(batches, tag, fileOf) {
  const jobs = []
  for (const b of batches) {
    const gens = RLENS.map((l) => ({
      id: `${tag}${pad(b.id)}·${l.key}`, phase: '反向生成', label: `反向生成 ${tag}${pad(b.id)}·${l.key}`, deps: [],
      run: () => agent(revPrompt(b, l), { label: `反向生成 ${tag}${pad(b.id)}·${l.key}`, phase: '反向生成', schema: RGEN, effort: EFFORT_GEN }),
    }))
    jobs.push(...gens)
    const item = { id: b.id, names: b.names, file: fileOf(b), kind: b.kind }
    jobs.push(verifyJob(`${tag}${pad(b.id)}·核对`, tag ? '补查' : '反向核对', `${tag ? '补查' : '反向核对'} ${tag}${pad(b.id)}`, gens.map((j) => j.id), item, 'reverse', (dep) => mergeReverse(dep, b.names)))
  }
  return jobs
}

const revJobs = reverseJobs(revBatches, '', (b) => b.file)
const fwdJobs = []
for (const b of fwdBatches) {
  const gens = LENS.map((l) => ({
    id: `F${pad(b.id)}·${l.key}`, phase: '正向生成', label: `正向生成 ${pad(b.id)}·${l.key}`, deps: [],
    run: () => agent(fwdPrompt(b, l), { label: `正向生成 ${pad(b.id)}·${l.key}`, phase: '正向生成', schema: GEN, effort: EFFORT_GEN }),
  }))
  fwdJobs.push(...gens)
  fwdJobs.push(verifyJob(`F${pad(b.id)}·核对`, '正向核对', `正向核对 ${pad(b.id)}`, gens.map((j) => j.id), b, 'forward', (dep) => mergeForward(dep, b.names)))
}

const unfinished = await runJobs([...revJobs, ...fwdJobs])

const thin = new Set()
for (const r of Object.values(state.done)) if (r && r.kind && r.kind.startsWith('reverse')) for (const h of (r.thin || [])) { const name = tidy(h); if (UNSEENSET.has(name)) thin.add(name) }
log(`核对后仍几乎没有适应症的未见药 ${thin.size} 味${thin.size ? '：' + [...thin].join('、') : ''}`)
const extraBatches = chunk([...thin], 20).map((names, i) => ({ id: i, names, file: `${DIR}/reverse_x${pad(i)}.json`, kind: 'reverse-x' }))
const extraJobs = reverseJobs(extraBatches, 'X', (b) => b.file)
const unfinishedExtra = await runJobs(extraJobs)

const collect = (jobs) => ({
  done: jobs.filter((j) => j.id in state.done).map((j) => j.id),
  failed: jobs.filter((j) => !(j.id in state.done)).map((j) => `${j.id}（${state.givenUp[j.id] || '未完成'}）`),
})
const stats = (kind) => Object.values(state.done).filter((r) => r && r.kind === kind).reduce((a, r) => ({ merged: a.merged + r.merged, kept: a.kept + (r.kept || 0), filesWritten: a.filesWritten + (r.written ? 1 : 0) }), { merged: 0, kept: 0, filesWritten: 0 })
const fallbackRows = {}
for (const [id, r] of Object.entries(state.done)) if (r && r.kind && !r.written) fallbackRows[id] = { file: r.file, kind: r.kind, batch: r.batch, rows: r.rows }
return {
  vocab: { symptoms: SYM.length, herbs: HERB.length, rare: RARE.length, unseen: UNSEEN.length },
  finalConcurrency: state.C,
  forward: { ...stats('forward'), ...collect(fwdJobs) },
  reverse: { ...stats('reverse'), ...collect(revJobs) },
  extra: { herbs: thin.size, ...stats('reverse-x'), ...collect(extraJobs) },
  fallbackRows,
}

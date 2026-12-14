// HTTP 层测试。默认对假引擎跑：node engine/server/test_server.mjs http://127.0.0.1:8099
// 服务端启动：q4d_server_fake -m fake --port 8099 --ctx 4096 --max-queue 2
// 对真引擎加 --real，只跑不依赖假引擎内容的检查。需要 Node 18+。
import assert from 'node:assert/strict'

const base = process.argv[2] ?? 'http://127.0.0.1:8099'
const real = process.argv.includes('--real')
const tests = []
const test = (name, fn, { fakeOnly = false } = {}) => { if (!(fakeOnly && real)) tests.push([name, fn]) }

const post = (body, opts = {}) => fetch(`${base}/v1/chat/completions`, {
  method: 'POST', headers: { 'content-type': 'application/json' }, body: typeof body === 'string' ? body : JSON.stringify(body), ...opts,
})
const user = (content, extra = {}) => ({ messages: [{ role: 'user', content }], ...extra })
const off = { reasoning_effort: 'off' }

async function stream(body, opts) {
  const r = await post({ ...body, stream: true }, opts)
  assert.equal(r.status, 200)
  assert.match(r.headers.get('content-type'), /text\/event-stream/)
  const events = [], at = []
  let buf = '', done = false
  const dec = new TextDecoder('utf-8', { fatal: true })   // 半个 UTF-8 字符会在这里报错
  for await (const c of r.body) {
    buf += dec.decode(c, { stream: true })
    let i
    while ((i = buf.indexOf('\n\n')) >= 0) {
      const line = buf.slice(0, i); buf = buf.slice(i + 2)
      assert.ok(line.startsWith('data: '), line)
      if (line === 'data: [DONE]') { done = true; continue }
      assert.ok(!done, 'event after [DONE]')
      events.push(JSON.parse(line.slice(6))); at.push(performance.now())
    }
  }
  assert.ok(done, 'no [DONE]'); assert.equal(buf, '')
  const pick = k => events.map(e => e.choices[0]?.delta?.[k] ?? '').join('')
  const finish = events.map(e => e.choices[0]?.finish_reason).filter(Boolean)
  assert.equal(finish.length, 1)
  return { events, at, content: pick('content'), reasoning: pick('reasoning_content'), finish: finish[0], usage: events.at(-1).usage }
}

test('health and models', async () => {
  assert.equal((await (await fetch(`${base}/health`)).json()).status, 'ok')
  const m = await (await fetch(`${base}/v1/models`)).json()
  assert.equal(m.object, 'list'); assert.equal(m.data.length, 1); assert.ok(m.data[0].id)
})
test('unknown path is a JSON 404', async () => {
  const r = await fetch(`${base}/props`); assert.equal(r.status, 404); assert.ok((await r.json()).error)
})
test('stream and non-stream agree', async () => {
  const b = user('Write one sentence about the sea.', { max_tokens: 48, temperature: 0, ...off })
  const a = await stream({ ...b, stream_options: { include_usage: true } })
  const j = await (await post(b)).json()
  assert.equal(j.object, 'chat.completion')
  assert.equal(j.choices[0].message.content, a.content)
  assert.equal(j.choices[0].finish_reason, a.finish)
  assert.deepEqual(j.usage, a.usage)
  assert.ok(a.usage.completion_tokens <= 48 && a.usage.completion_tokens > 0)
  assert.equal(a.usage.total_tokens, a.usage.prompt_tokens + a.usage.completion_tokens)
  assert.deepEqual(a.events.at(-1).choices, [])
})
test('tokens arrive while generating', async () => {
  const a = await stream(user('Write a long story about a harbour.', { max_tokens: 200, ...off }))
  const spread = a.at.at(-1) - a.at[1]
  assert.ok(a.events.length > 10, `${a.events.length} events`); assert.ok(spread > 50, `all within ${spread} ms`)
})
test('usage only when asked', async () => {
  const a = await stream(user('hi', { max_tokens: 8, ...off }))
  assert.ok(a.events.every(e => !('usage' in e)))
})
test('length is enforced', async () => {
  for (const n of [1, 2, 17]) {
    const a = await stream(user('Count from one to one thousand in words.', { max_tokens: n, stream_options: { include_usage: true }, ...off }))
    assert.equal(a.usage.completion_tokens, n); assert.equal(a.finish, 'length')
  }
})
test('bad requests get 400', async () => {
  const bad = ['{', '[]', {}, { messages: [] }, { messages: [{ content: 'x' }] }, { messages: [{ role: 'alien', content: 'x' }] },
    user('x', { max_tokens: 0 }), user('x', { max_tokens: 'a' }), user('x', { n: 2 }), user('x', { tools: [{ type: 'function' }] }),
    user('x', { logprobs: true }), user('x', { response_format: { type: 'json_object' } }), user('x', { stop: 5 }), user('x', { stream: 'yes' }),
    user('x', { reasoning_effort: 'huge' }), user('x', { reasoning_effort: 'off', chat_template_kwargs: { enable_thinking: true } }),
    user([{ type: 'image_url', image_url: { url: 'data:' } }])]
  for (const b of bad) {
    const r = await post(b)
    assert.equal(r.status, 400, JSON.stringify(b)); assert.ok((await r.json()).error.message)
  }
})
test('prompt longer than the context is a 400, also when streaming', async () => {
  const m = await (await fetch(`${base}/v1/models`)).json()
  const r = await post(user('word '.repeat(m.data[0].meta.n_ctx * 2), { stream: true }))
  assert.equal(r.status, 400); assert.match((await r.json()).error.message, /context/)
})
test('client disconnect frees the slot', async () => {
  const c = new AbortController()
  const r = await post(user('Write a very long story.', { max_tokens: 3000, stream: true, ...off }), { signal: c.signal })
  await r.body.getReader().read(); c.abort()
  const t = performance.now()
  const j = await (await post(user('hi', { max_tokens: 4, ...off }))).json()
  assert.ok(j.choices); assert.ok(performance.now() - t < 2000)
})
test('concurrent requests are served one after another', async () => {
  const one = n => stream(user(`Say something about number ${n}.`, { max_tokens: 40, ...off }))
  const rs = await Promise.all([one(1), one(2), one(3)])
  for (const r of rs) assert.ok(r.content.length > 0)
})
test('utf-8 is never split', async () => {
  const a = await stream(user('SAY:春天的江南😀，水乡—ok', { max_tokens: 500, ...off }))
  assert.equal(a.content, '春天的江南😀，水乡—ok'); assert.equal(a.finish, 'stop')
}, { fakeOnly: true })
test('reasoning is separated from content', async () => {
  for (const extra of [{}, { reasoning_effort: 'low' }, { chat_template_kwargs: { enable_thinking: true } }]) {
    const a = await stream(user('SAY:let me think 思考</think>\n\nThe answer', { max_tokens: 500, ...extra }))
    assert.equal(a.reasoning, 'let me think 思考'); assert.equal(a.content, 'The answer')
  }
  const j = await (await post(user('SAY:aa</think>bb', { max_tokens: 500 }))).json()
  assert.equal(j.choices[0].message.reasoning_content, 'aa'); assert.equal(j.choices[0].message.content, 'bb')
}, { fakeOnly: true })
test('stop strings cut the text and end generation', async () => {
  const a = await stream(user('SAY:one two STOP three', { max_tokens: 500, stop: ['xx', 'STOP'], ...off }))
  assert.equal(a.content, 'one two '); assert.equal(a.finish, 'stop')
  const b = await stream(user('SAY:ends with STO', { max_tokens: 500, stop: 'STOP', ...off }))
  assert.equal(b.content, 'ends with STO')
}, { fakeOnly: true })
test('engine failure mid-stream is reported', async () => {
  const r = await post(user('SAY:FAIL', off)); assert.equal(r.status, 500)
}, { fakeOnly: true })
test('full queue answers 503', async () => {
  const rs = await Promise.all(Array.from({ length: 7 }, () => post(user('long', { max_tokens: 300, ...off }))))
  const codes = rs.map(r => r.status); await Promise.all(rs.map(r => r.text()))
  assert.ok(codes.includes(503), codes.join()); assert.ok(codes.filter(c => c === 200).length >= 3, codes.join())
}, { fakeOnly: true })
test('prompt follows the official template', async () => {
  // 假引擎一个字节一个 token、一个控制段一个 token，所以 token 数能验证模板长度
  const count = async b => (await (await post({ ...b, max_tokens: 1 })).json()).usage.prompt_tokens
  const sys = e => 1 + `system\nReasoning effort is set to ${e}.`.length + 1 + 1
  assert.equal(await count(user('abc', off)), sys('off') + 1 + 'user\nabc'.length + 1 + 1 + 1 + 'assistant\n'.length + 2)
  assert.equal(await count(user('abc')), sys('high') + 1 + 'user\nabc'.length + 1 + 1 + 1 + 'assistant\n'.length + 1)
}, { fakeOnly: true })

let failed = 0
for (const [name, fn] of tests) {
  try { await fn(); console.log(`ok   ${name}`) } catch (e) { failed++; console.log(`FAIL ${name}\n     ${e.message.split('\n').slice(0, 6).join('\n     ')}`) }
}
console.log(`${tests.length - failed} passed, ${failed} failed`)
process.exit(failed ? 1 : 0)

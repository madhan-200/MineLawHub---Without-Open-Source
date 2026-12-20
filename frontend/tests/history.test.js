import test from 'node:test'
import assert from 'node:assert/strict'
import { parseHistory, updateHistory } from '../src/history.js'

test('load an existing conversation and skip malformed records', () => {
  const old = { id: 'a', title: 'Hello', messages: [{ isUser: true, text: 'Hello' }] }
  assert.deepEqual(parseHistory(JSON.stringify([old, null, { messages: [{}] }])), [old])
  assert.deepEqual(parseHistory('invalid'), [])
})

test('resuming a chat replaces the entry and keeps its original title', () => {
  const message = { isUser: true, text: 'Section 40' }
  const first = updateHistory([], 'session', [message], 'mines-act')
  const next = updateHistory(first, 'session', [message, { text: 'Result' }], 'mines-act')
  assert.equal(next.length, 1)
  assert.equal(next[0].title, 'Section 40')
  assert.equal(next[0].messages.length, 2)
  assert.equal(next[0].lawId, 'mines-act')
  assert.equal(first[0].messages.length, 1)
})

test('retains the 20 most recently updated conversations', () => {
  let history = []
  for (let i = 0; i < 23; i++) history = updateHistory(history, String(i), [])
  assert.equal(history.length, 20)
  assert.equal(history[0].id, '22')
  assert.equal(history[19].id, '3')
})

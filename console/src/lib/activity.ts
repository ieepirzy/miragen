/** How a run's events read on screen. The classes and phases come from miragen/activity.py. */
import type { Component } from 'vue'
import {
  CircleCheck, CircleHelp, FilePen, FileText, FlaskConical, MessageSquare, Search, Terminal, TextCursorInput, Users, Wrench,
} from 'lucide-vue-next'
import type { RunEvent } from './api'

export const CLASS_LABEL: Record<string, string> = {
  read: 'Read', search: 'Search', edit: 'Edit', test: 'Test', shell: 'Shell', coordinate: 'Coordinate',
  ask: 'Ask', message: 'Message', prompt: 'Prompt', turn_end: 'Turn end', tool: 'Tool',
}

export const PHASE_LABEL: Record<string, string> = {
  explore: 'Explore', change: 'Change', verify: 'Verify', coordinate: 'Coordinate', blocked: 'Blocked', done: 'Done',
}

const ICON: Record<string, Component> = {
  read: FileText, search: Search, edit: FilePen, test: FlaskConical, shell: Terminal, coordinate: Users,
  ask: CircleHelp, message: MessageSquare, prompt: TextCursorInput, turn_end: CircleCheck, tool: Wrench,
}

export interface Step {
  seq: number
  cls: string
  icon: Component
  headline: string
  server?: string
  /** The one argument that says what the step touched. */
  subject?: string
  body?: string
  failed: boolean
}

/** `mcp__github__merge_pr` and `github.merge_pr` are the tool merge_pr on the server github. */
export function bareName(name: string): { server: string | null; tool: string } {
  const mcp = /^mcp__([^_].*?)__(.+)$/.exec(name)
  if (mcp) return { server: mcp[1] ?? null, tool: mcp[2] ?? name }
  const dot = name.indexOf('.')
  if (dot > 0) return { server: name.slice(0, dot), tool: name.slice(dot + 1) }
  return { server: null, tool: name }
}

export function clip(text: string | null | undefined, max: number): string {
  if (!text) return ''
  return text.length > max ? `${text.slice(0, max - 1).trimEnd()}…` : text
}

export function ago(iso: string | null | undefined): string {
  const then = iso ? Date.parse(iso) : NaN
  if (Number.isNaN(then)) return '—'
  const s = Math.max(0, (Date.now() - then) / 1000)
  if (s < 10) return 'just now'
  if (s < 60) return `${Math.floor(s)} s ago`
  if (s < 3600) return `${Math.floor(s / 60)} min ago`
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`
  return `${Math.floor(s / 86400)} d ago`
}

export function duration(seconds: number | null | undefined): string {
  if (seconds == null) return '—'
  if (seconds < 60) return `${seconds < 10 ? seconds.toFixed(1) : Math.round(seconds)} s`
  const min = Math.floor(seconds / 60)
  return min < 60 ? `${min} min ${Math.round(seconds % 60)} s` : `${Math.floor(min / 60)} h ${min % 60} min`
}

const OK = new Set(['running', 'online', 'active', 'succeeded', 'completed', 'ok'])
const DOWN = new Set(['failed', 'error', 'dead', 'unhealthy', 'restarting'])

/** The dot's class; '' is the neutral dot (stopped, idle, unknown). */
export function statusTone(status: string): 'ok' | 'down' | 'attention' | '' {
  if (OK.has(status)) return 'ok'
  if (DOWN.has(status)) return 'down'
  return status === 'blocked' || status === 'suspended' ? 'attention' : ''
}

// The arguments that say what a call touched, most telling first.
const SUBJECT_KEYS = ['command', 'cmd', 'script', 'file_path', 'path', 'url', 'query', 'q', 'pattern', 'title', 'question', 'number', 'id', 'name']

function subjectOf(args: unknown): string | undefined {
  let value = args
  if (typeof value === 'string') {
    const text = value
    try {
      value = JSON.parse(text)
    } catch {
      return clip(text, 200) || undefined // cut at the source, so no longer JSON: show it as it is
    }
  }
  if (typeof value !== 'object' || value === null) return undefined
  const record = value as Record<string, unknown>
  for (const key of SUBJECT_KEYS) {
    const found = record[key]
    if (typeof found === 'string' && found) return clip(found, 200)
    if (typeof found === 'number') return key === 'number' ? `#${found}` : String(found)
    if (Array.isArray(found) && found.length) return clip(found.join(' '), 200)
  }
  return undefined
}

const words = (tool: string) => {
  const text = tool.replace(/[_-]+/g, ' ').trim()
  return text ? text.charAt(0).toUpperCase() + text.slice(1) : 'Tool call'
}

const errorText = (error: RunEvent['error']) => (typeof error === 'string' ? error : error?.message)

/** An event as a step, or null when it is not one (the server gives steps their `class`). */
export function toStep(event: RunEvent): Step | null {
  const cls = event.class
  if (!cls) return null
  const step: Step = { seq: event.seq, cls, icon: ICON[cls] ?? Wrench, headline: CLASS_LABEL[cls] ?? cls, failed: false }
  const item = event.item
  if (event.type === 'turn.completed') return { ...step, headline: 'Turn finished' }
  if (event.type === 'turn.failed') {
    return { ...step, headline: 'Turn failed', body: clip(errorText(event.error), 1200) || undefined, failed: true }
  }
  if (item?.type === 'agent_message') return { ...step, headline: 'Said', body: clip(item.text, 4000) || undefined }
  if (item?.type === 'tool_call') {
    const { server, tool } = bareName(item.name ?? '')
    return {
      ...step,
      headline: words(tool),
      server: server ?? undefined,
      subject: subjectOf(item.args),
      failed: item.status === 'failed',
    }
  }
  if (cls === 'ask') return { ...step, headline: 'Waiting for an answer', body: clip(event.question, 1200) || undefined }
  return step
}

/** The answer an event gives to the question before it, if it is one. */
export function answerOf(event: RunEvent): string | null {
  if (event.type !== 'intervention.answered' && event.type !== 'approval.decided') return null
  if (event.answer == null) return null
  return clip(typeof event.answer === 'string' ? event.answer : JSON.stringify(event.answer), 400) || null
}

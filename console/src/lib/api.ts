/** The console process's API (miragen/console/server.py), typed as the screens use it. */

export interface Source {
  id: string
  label: string
  status: 'ok' | 'down' | 'off'
  detail: string
}

export interface Agent {
  id: string
  source: 'local' | 'remote'
  name: string
  status: string
  mode: string
  model: string
  harness?: string | null
  busy: boolean
  can_act: boolean
  started_at?: string | null
}

export interface Session {
  key: string
  harness: string
  state: string
  cwd?: string | null
  first_prompt?: string | null
  last_seen_at?: string | null
}

export interface Approval {
  agent: string
  request_id: string
  tool_name: string
  tool_args?: unknown
  created_at?: string | null
  expires_at?: string | null
  delivery?: string | null
}

export interface Overview {
  mode: 'live' | 'demo'
  sources: Source[]
  agents: Agent[]
  sessions: Session[]
  approvals: Approval[]
}

export interface RunSummary {
  run_id: string
  agent_name: string
  trigger: string
  status: string
  started_at: string
  finished_at?: string | null
  duration_s?: number | null
  instance?: string | null
  prompt_preview?: string | null
  error?: string | null
}

export interface RunDetail extends RunSummary {
  executor?: string | null
  model?: string | null
  tool_call_count?: number | null
  tool_call_failures?: number | null
}

export interface RunEvent {
  seq: number
  type: string
  ts?: string
  class?: string
  item?: { type?: string; name?: string; args?: unknown; status?: string; text?: string }
  error?: { message?: string } | string | null
  question?: string
  answer?: unknown
}

export interface PhaseSpan {
  phase: string
  first_seq: number
  last_seq: number
  steps: number
  counts: Record<string, number>
}

export interface EventPage {
  events: RunEvent[]
  phases: PhaseSpan[]
  last_seq: number
}

export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message)
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init)
  const body: unknown = await response.json().catch(() => null)
  if (!response.ok) {
    const detail = (body as { detail?: unknown } | null)?.detail
    throw new ApiError(typeof detail === 'string' ? detail : `answered ${response.status}`, response.status)
  }
  return body as T
}

// The per-process write token. A restarted console has a new one, so a refusal asks once more.
let token: Promise<string> | null = null
function writeToken(): Promise<string> {
  token ??= request<{ token: string }>('/api/token').then(
    (r) => r.token,
    (e: unknown) => {
      token = null
      throw e
    },
  )
  return token
}

async function post<T>(path: string, body: unknown): Promise<T> {
  const send = async () =>
    request<T>(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Console-Token': await writeToken() },
      body: JSON.stringify(body),
    })
  try {
    return await send()
  } catch (e) {
    if (!(e instanceof ApiError) || e.status !== 403) throw e
    token = null // refused before anything ran (_Guard), so sending it again is safe
    return send()
  }
}

const seg = encodeURIComponent
const agentPath = (source: string, agent: string) => `/api/agents/${seg(source)}/${seg(agent)}`

export const api = {
  overview: () => request<Overview>('/api/overview'),
  runs: (source: string, agent: string, limit: number) =>
    request<{ runs: RunSummary[] }>(`${agentPath(source, agent)}/runs?limit=${limit}`),
  /** A run's full record carries `prompt`; the screens show `prompt_preview`, as lists do. */
  run: async (source: string, agent: string, runId: string): Promise<RunDetail> => {
    const run = await request<RunDetail & { prompt?: string | null }>(`${agentPath(source, agent)}/runs/${seg(runId)}`)
    return { ...run, prompt_preview: run.prompt_preview ?? run.prompt }
  },
  events: (source: string, agent: string, runId: string, after: number) =>
    request<EventPage>(`${agentPath(source, agent)}/runs/${seg(runId)}/events?after=${after}`),
  decide: (agent: string, requestId: string, approved: boolean, note?: string) =>
    post<unknown>(`${agentPath('local', agent)}/approvals/${seg(requestId)}`, { approved, note }),
}

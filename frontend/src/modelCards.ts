// Client for GET /api/models: model cards with held-out metrics and baselines, straight from the
// committed metrics.json artifacts (nothing here is typed in by hand).

const API = import.meta.env.VITE_API_URL ?? ''

export type MetricFormat = 'num' | 'pct' | 's' | 't' | 'm'
export type RowRole = 'production' | 'baseline' | 'quantum' | 'classical' | 'exact' | 'reference'

export interface CardRow {
  name: string
  role: RowRole
  values: Record<string, number>
  std?: Record<string, number>
}

export interface ModelCard {
  id: string
  title: string
  prong: number
  kind: 'ml' | 'quantum'
  available: boolean
  task: string
  production: string
  evaluation: string
  data: Record<string, unknown>
  headline: { metric: string; value: number; baseline_name: string; baseline_value: number }
  table: { columns: { key: string; label: string; format: MetricFormat }[]; rows: CardRow[] }
  ci95?: Record<string, [number, number]>
  notes: string[]
  links: Record<string, string>
}

export interface ModelCardsResponse {
  repo: string
  principles: string[]
  cards: ModelCard[]
}

export async function fetchModelCards(): Promise<ModelCardsResponse> {
  const res = await fetch(`${API}/api/models`)
  if (!res.ok) throw new Error(`API error ${res.status}`)
  return res.json()
}

export function formatMetric(v: number | undefined, fmt: MetricFormat): string {
  if (v === undefined || v === null || Number.isNaN(v)) return '—'
  switch (fmt) {
    case 'pct': return `${(v * 100).toFixed(1)}%`
    case 's':   return v < 0.01 ? `${(v * 1e3).toFixed(3)} ms` : `${v.toFixed(2)} s`
    case 't':   return `${v.toFixed(1)} t`
    case 'm':   return `${v.toFixed(2)} m`
    default:    return v.toFixed(3)
  }
}

import { useState } from 'react'
import { formatMetric, type ModelCard, type ModelCardsResponse, type RowRole } from '../modelCards'

import { C, MONO, SANS, SERIF, SHADOW } from '../theme'

const ROLE_COLOR: Record<RowRole, string> = {
  production: C.pine, baseline: C.ochre, quantum: C.plum, classical: C.sage, exact: C.forest, reference: C.faint,
}

function headlineText(card: ModelCard, v: number): string {
  return /auc/i.test(card.headline.metric) ? v.toFixed(3) : `${(v * 100).toFixed(1)}%`
}

function Card({ card }: { card: ModelCard }) {
  const [open, setOpen] = useState(false)
  const kindColor = card.kind === 'quantum' ? C.plum : C.pine
  const d = card.data as Record<string, unknown>
  const excluded = d.excluded_features as Record<string, string> | undefined
  const features = d.features as string[] | undefined
  const h = card.headline

  return (
    <div style={{ background: C.card, border: `1px solid ${C.border}`, borderRadius: 14, padding: '18px 20px', display: 'flex', flexDirection: 'column', gap: 10, minWidth: 0, boxShadow: SHADOW.sm }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
        <span style={{ fontSize: 9, letterSpacing: 1.6, color: C.dim, fontFamily: MONO, fontWeight: 600 }}>PRONG {card.prong}</span>
        <span style={{ fontSize: 9, letterSpacing: 1.4, color: kindColor, background: `${kindColor}14`, border: `1px solid ${kindColor}40`, borderRadius: 999, padding: '2px 8px', fontFamily: MONO, fontWeight: 600 }}>
          {card.kind === 'quantum' ? 'QUANTUM' : 'ML'}
        </span>
        {!card.available && <span style={{ fontSize: 9, color: C.ochre, fontFamily: MONO }}>ARTIFACT MISSING</span>}
      </div>
      <div style={{ fontSize: 24, color: C.ink, fontFamily: SERIF, lineHeight: 1.15 }}>{card.title}</div>
      <div style={{ fontSize: 13, color: C.inkSoft, fontFamily: SANS, lineHeight: 1.5 }}>{card.task}</div>

      <div style={{ display: 'flex', alignItems: 'baseline', gap: 10, flexWrap: 'wrap', padding: '8px 0', borderTop: `1px solid ${C.border}`, borderBottom: `1px solid ${C.border}` }}>
        <span style={{ fontSize: 38, color: C.pine, fontFamily: SERIF, lineHeight: 1 }}>{headlineText(card, h.value)}</span>
        <span style={{ fontSize: 12, color: C.ink, fontFamily: SANS, fontWeight: 500 }}>{h.metric}</span>
        <span style={{ fontSize: 12, color: C.dim, fontFamily: SANS }}>
          vs <span style={{ color: C.ochre, fontFamily: MONO, fontWeight: 600 }}>{headlineText(card, h.baseline_value)}</span> {h.baseline_name}
        </span>
      </div>

      <div style={{ overflowX: 'auto' }}>
        <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 11, fontFamily: MONO }}>
          <thead>
            <tr>
              <th style={th('left')}>model</th>
              {card.table.columns.map(c => <th key={c.key} style={th('right')}>{c.label}</th>)}
            </tr>
          </thead>
          <tbody>
            {card.table.rows.map(r => (
              <tr key={r.name}>
                <td style={{ ...td('left'), color: C.text, fontFamily: SANS, minWidth: 150 }}>
                  <span style={{ display: 'inline-block', width: 7, height: 7, borderRadius: 2, background: ROLE_COLOR[r.role] ?? C.dim, marginRight: 6 }} title={r.role} />
                  {r.name}
                </td>
                {card.table.columns.map(c => (
                  <td key={c.key} style={{ ...td('right'), color: r.role === 'production' ? C.pine : C.text, fontWeight: r.role === 'production' ? 600 : 400 }}>
                    {formatMetric(r.values[c.key], c.format)}
                    {r.std?.[c.key] !== undefined && <span style={{ color: C.dim, fontSize: 9 }}> ±{c.format === 'pct' ? (r.std[c.key] * 100).toFixed(1) : r.std[c.key].toFixed(2)}</span>}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div style={{ fontSize: 11, color: C.inkSoft, fontFamily: SANS, lineHeight: 1.5 }}>
        <span style={{ color: C.dim }}>Evaluation: </span>{card.evaluation}
      </div>

      {excluded && (
        <div style={{ fontSize: 11, fontFamily: SANS, lineHeight: 1.5, border: `1px solid ${C.ochre}33`, background: C.ochreTint, borderRadius: 8, padding: '8px 10px' }}>
          <div style={{ color: C.ochre, fontSize: 9, letterSpacing: 1.4, fontFamily: MONO, fontWeight: 600, marginBottom: 4 }}>EXCLUDED TO AVOID LABEL LEAKAGE</div>
          {Object.entries(excluded).map(([k, why]) => (
            <div key={k} style={{ color: C.inkSoft }}><span style={{ color: C.text }}>{k}</span>: {why}</div>
          ))}
        </div>
      )}

      <ul style={{ margin: 0, paddingLeft: 18, fontSize: 11, color: C.inkSoft, fontFamily: SANS, lineHeight: 1.55 }}>
        {(open ? card.notes : card.notes.slice(0, 2)).map(n => <li key={n}>{n}</li>)}
      </ul>

      {open && (
        <div style={{ fontSize: 11, color: C.inkSoft, fontFamily: SANS, lineHeight: 1.5 }}>
          <div><span style={{ color: C.dim }}>In production: </span>{card.production}</div>
          {typeof d.source === 'string' && <div><span style={{ color: C.dim }}>Data: </span>{d.source}{typeof d.n === 'number' ? ` · n = ${d.n.toLocaleString()}` : ''}{typeof d.positives === 'number' ? ` · ${d.positives.toLocaleString()} positives` : ''}</div>}
          {typeof d.labels === 'string' && <div><span style={{ color: C.dim }}>Labels: </span>{d.labels}</div>}
          {features && <div><span style={{ color: C.dim }}>Features: </span><span style={{ fontFamily: MONO }}>{features.join(', ')}</span></div>}
          {typeof d.training === 'string' && <div><span style={{ color: C.dim }}>Training: </span>{d.training}</div>}
        </div>
      )}

      <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', marginTop: 'auto', fontSize: 11, fontFamily: MONO }}>
        {Object.entries(card.links).map(([k, url]) => (
          <a key={k} href={url} target="_blank" rel="noreferrer" style={{ color: C.pine, textDecoration: 'underline', textUnderlineOffset: 3, textDecorationColor: C.sage }}>{k} ↗</a>
        ))}
        <button onClick={() => setOpen(o => !o)} style={{ marginLeft: 'auto', background: 'none', border: 'none', color: C.dim, cursor: 'pointer', fontFamily: MONO, fontSize: 11 }}>
          {open ? 'less ▲' : 'details ▼'}
        </button>
      </div>
    </div>
  )
}

function th(align: 'left' | 'right'): React.CSSProperties {
  return { textAlign: align, color: C.dim, fontWeight: 500, fontSize: 9, letterSpacing: 1, padding: '4px 6px', borderBottom: `1px solid ${C.border}`, whiteSpace: 'nowrap' }
}
function td(align: 'left' | 'right'): React.CSSProperties {
  return { textAlign: align, padding: '5px 6px', borderBottom: `1px solid ${C.border}66`, whiteSpace: align === 'right' ? 'nowrap' : 'normal' }
}

/** Model cards from /api/models: every model next to its baseline, on held-out data. */
export default function ModelCards({ data }: { data: ModelCardsResponse }) {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
        {data.principles.map(p => (
          <span key={p} style={{ fontSize: 12, color: C.forest, fontFamily: SANS, border: `1px solid ${C.moss}`, borderRadius: 999, padding: '5px 12px', background: C.mint }}>
            ✓ {p}
          </span>
        ))}
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(420px, 1fr))', gap: 16 }}>
        {data.cards.map(c => <Card key={c.id} card={c} />)}
      </div>
      <div style={{ display: 'flex', gap: 14, flexWrap: 'wrap', fontSize: 10, color: C.dim, fontFamily: MONO }}>
        {(Object.entries(ROLE_COLOR) as [RowRole, string][]).map(([role, col]) => (
          <span key={role}><span style={{ display: 'inline-block', width: 7, height: 7, borderRadius: 2, background: col, marginRight: 5 }} />{role}</span>
        ))}
      </div>
    </div>
  )
}

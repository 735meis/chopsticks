import { useEffect, useRef } from 'react'
import { C, MONO } from '../theme'

export type LogType = 'INFO' | 'WARN' | 'QUANTUM' | 'ERROR'

export interface LogEntry {
  ts:   string
  type: LogType
  text: string
}

const TYPE_COLOR: Record<LogType, string> = {
  INFO:    C.pine,
  WARN:    C.ochre,
  QUANTUM: C.plum,
  ERROR:   C.red,
}

function LogLine({ entry }: { entry: LogEntry }) {
  return (
    <div style={{ fontSize: 11, display: 'flex', gap: 10, alignItems: 'baseline', flexShrink: 0, fontFamily: MONO }}>
      <span style={{ color: C.faint, flexShrink: 0, fontVariantNumeric: 'tabular-nums' }}>
        {entry.ts}
      </span>
      <span style={{ color: TYPE_COLOR[entry.type], flexShrink: 0, minWidth: 64, fontWeight: 600 }}>
        [{entry.type}]
      </span>
      <span style={{ color: C.inkSoft }}>{entry.text}</span>
    </div>
  )
}

interface StatusLogProps {
  entries: LogEntry[]
}

export default function StatusLog({ entries }: StatusLogProps) {
  const endRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [entries])

  return (
    <footer style={{
      height: 116,
      background: C.panel,
      borderTop: `1px solid ${C.border}`,
      display: 'flex',
      flexDirection: 'column',
      flexShrink: 0,
    }}>
      {/* Log header bar */}
      <div style={{
        padding: '6px 16px 4px',
        borderBottom: `1px solid ${C.border}`,
        display: 'flex', alignItems: 'center', gap: 8,
        flexShrink: 0,
      }}>
        <span style={{ fontSize: 9, letterSpacing: 1.6, color: C.textDim, fontFamily: MONO, fontWeight: 600 }}>SYSTEM LOG</span>
        <span style={{
          width: 6, height: 6, borderRadius: '50%',
          background: C.leaf,
          animation: 'pulse 2s infinite',
        }} />
        <span style={{ marginLeft: 'auto', fontSize: 9, color: C.textDim, fontFamily: MONO, letterSpacing: 1 }}>
          {entries.length} ENTRIES
        </span>
      </div>

      {/* Scrollable log entries */}
      <div
        className="terminal-scroll"
        style={{
          flex: 1, overflowY: 'auto',
          padding: '6px 16px',
          display: 'flex', flexDirection: 'column', gap: 2,
        }}
      >
        {entries.map((entry, i) => (
          <LogLine key={i} entry={entry} />
        ))}
        <div ref={endRef} />
      </div>
    </footer>
  )
}

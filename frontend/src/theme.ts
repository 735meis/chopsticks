// Design tokens: a warm "field notebook" palette — cream paper, pine/forest greens,
// ochre and terracotta for warnings, a dusty plum reserved for anything quantum.
// All colors are 6-digit hex so callers can append alpha (`${C.pine}22`).
// Text colors (ink, inkSoft, muted, and every accent) pass WCAG AA on every surface.

export const C = {
  // surfaces
  bg:      '#F4EEDF', // page
  panel:   '#FAF6EC', // header, side panels
  card:    '#FFFCF5', // cards, popovers
  sunken:  '#ECE5D2', // wells, tracks, inputs
  border:  '#DED5C1',
  borderStrong: '#C9BEA6',

  // text
  ink:     '#1F2B22',
  inkSoft: '#4A5547',
  muted:   '#5F685A',
  faint:   '#8C9384', // decoration only, not for text

  // brand greens
  pine:    '#2F5D3A', // primary
  forest:  '#1E3D27', // pressed / headings on tint
  leaf:    '#3B7A3A', // success
  sage:    '#8FA98A',
  moss:    '#C9D6B9',
  mint:    '#E4ECD8', // tinted wash

  // signal accents
  ochre:   '#8A5D12', // warning / in progress
  ochreTint: '#F3E4BF',
  terracotta: '#B0472B', // danger / hazard
  terracottaTint: '#F2D9CC',
  plum:    '#6B5690', // quantum
  plumTint: '#E7E0EE',

  // Legacy semantic aliases used across the app (old neon keys → new roles)
  bgPanel: '#FAF6EC',
  bgCard:  '#FFFCF5',
  cyan:    '#2F5D3A', // was the primary accent
  green:   '#3B7A3A', // success
  amber:   '#8A5D12', // warning
  red:     '#B0472B', // danger
  violet:  '#6B5690', // quantum
  text:    '#1F2B22',
  textDim: '#5F685A',
  dim:     '#5F685A',
} as const

export const SANS = "'DM Sans', system-ui, -apple-system, 'Segoe UI', sans-serif"
export const MONO = "'JetBrains Mono', ui-monospace, 'SF Mono', Menlo, monospace"
export const SERIF = "'Instrument Serif', 'Iowan Old Style', Georgia, serif"

export const SHADOW = {
  sm: '0 1px 0 rgba(31,43,34,0.04), 0 1px 3px rgba(31,43,34,0.06)',
  md: '0 1px 0 rgba(31,43,34,0.04), 0 6px 18px -6px rgba(31,43,34,0.14)',
  lg: '0 2px 0 rgba(31,43,34,0.03), 0 24px 48px -16px rgba(31,43,34,0.22)',
} as const

export const RADIUS = { sm: 6, md: 10, lg: 16 } as const

// 3-D scene palette (react-three-fiber). Daylight over cream, ink-line orbits.
export const SCENE = {
  skyTop:    '#E9EFE0',
  skyBottom: '#F6F1E4',
  fog:       '#F1ECDD',
  ground:    '#D9CFB6',
  groundLine:'#B9AD90',
  steel:     '#4A5547',
  steelDark: '#2E3A30',
  booster:   '#E8E2D2',
  boosterTrim: '#2F5D3A',
  orbit:     '#8C9384',
  star:      '#D9A441',
  // daylight rig
  hemiSky:   '#FFF8EA',
  hemiGround:'#CBBF9F',
  keyLight:  '#FFF1D6',
  // set dressing
  pad:       '#C7BA9A', // concrete pad / launch mount
  sheet:     '#FBF8F0', // chart paper under the grid
  dust:      '#7C8577', // sparse ink specks (a white star field vanishes on cream)
  // bodies
  planetHome:   '#7B97A3', // dusty slate-blue Earth
  planetTarget: '#5C8F5C', // habitable green world
  // hazard paint tones for lit meshes (labels/text keep C.terracotta / C.ochre)
  hazardHigh: '#B0472B',
  hazardMed:  '#C9952F',
  hazardLow:  '#9AA393',
  flare:      '#D27F3E',
  // engine exhaust and RCS
  flameOuter: '#C8643B',
  flameMid:   '#E59B3A',
  flameCore:  '#FCE6B0',
  rcs:        '#8C9384',
} as const

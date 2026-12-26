import catalog from './item-catalog.json'

export type QueueItem = { item: number; quantity: number }
export type Department = 'tech' | 'work' | 'medical' | 'armor'
export type Station = {
  department: Department
  name: string
  image: string
  options: string[]
  selected: number
  nextItem?: number
  remaining: number | null
  mode: 'loop' | 'queue'
  enabled: boolean
  status: 'idle' | 'making' | 'complete' | 'unknown'
  observedItem?: string | null
  estimatedCompletion?: boolean
  operationDelay: number | null
  queue: QueueItem[]
  quantityDone: number
  queueIndex: number
  activeQueueIndex?: number | null
  activeQueueUnit?: number | null
  queueFinished?: boolean
  produced: number[]
}

const stations = [
  { department: 'tech' as const, name: '技术中心', image: 'optics', options: catalog.tech, demoItems: ["3/7可调倍率狙击镜","战斗红点瞄准镜","M7实用消音器"] },
  { department: 'work' as const, name: '工作台', image: 'ammo', options: catalog.work, demoItems: ["7.62x51mm M61","5.56x45mm M995","9x39mm BP"] },
  { department: 'medical' as const, name: '制药台', image: 'medical', options: catalog.medical, demoItems: ["战地医疗箱","精密护甲维修包","精密头盔维修包"] },
  { department: 'armor' as const, name: '防具台', image: 'armor', options: catalog.armor, demoItems: ["DICH-1战术头盔","精英防弹背心","D6 战术头盔"] },
]

export const initialStations: Station[] = stations.map(({ demoItems, ...station }, index) => {
  const [first, second, third] = demoItems.map(item => station.options.indexOf(item))
  const counts = [[2, 1, 0], [4, 2, 1], [3, 1, 2], [1, 1, 0]][index]
  return {
    ...station,
    remaining: station.image === 'armor' ? null : randomManufacturingSeconds(),
    selected: first,
    status: station.image === 'armor' ? 'idle' : 'making',
    operationDelay: null,
    enabled: true,
    produced: station.options.map(item => counts[demoItems.indexOf(item)] ?? 0),
    mode: index === 1 ? 'queue' : 'loop',
    queue: index === 1 ? [{ item: first, quantity: 3 }, { item: second, quantity: 5 }, { item: third, quantity: 2 }] : [{ item: first, quantity: 1 }],
    queueIndex: 0,
    quantityDone: index === 1 ? 1 : 0,
  }
})

const operationDelaySeconds = 3

function randomManufacturingSeconds() {
  return 5 + Math.floor(Math.random() * 6)
}

export function advanceStation(station: Station, runAutomation = true): Station {
  if (station.status !== 'making') {
    const hasTarget = station.mode === 'loop'
      ? (station.nextItem ?? station.selected) >= 0
      : station.queue[station.queueIndex] !== undefined
    if (!runAutomation || !station.enabled || !hasTarget || station.operationDelay === null) return station
    if (station.operationDelay > 1) return { ...station, operationDelay: station.operationDelay - 1 }
    return station.status === 'idle'
      ? { ...station, status: 'making', remaining: randomManufacturingSeconds(), operationDelay: null }
      : startNextCycle(station)
  }
  if (station.remaining === null) return station
  if (station.remaining > 1) return { ...station, remaining: station.remaining - 1 }
  const made = currentItem(station)
  const produced = station.produced.map((count, item) => item === made ? count + 1 : count)
  const lastEntry = station.queue[station.queueIndex]
  const queueFinished = station.mode === 'queue' && station.queueIndex === station.queue.length - 1 &&
    lastEntry !== undefined && station.quantityDone + 1 >= lastEntry.quantity
  return { ...station, produced, remaining: null, status: 'complete',
    enabled: station.enabled && !queueFinished, operationDelay: queueFinished ? null : operationDelaySeconds,
    queueFinished, queueIndex: queueFinished ? station.queue.length : station.queueIndex,
    quantityDone: queueFinished ? 0 : station.quantityDone, selected: queueFinished ? made : station.selected }
}

function startNextCycle(station: Station): Station {
  const started = { ...station, status: 'making' as const, remaining: randomManufacturingSeconds(), operationDelay: null }
  if (station.mode === 'loop') return { ...started, selected: station.nextItem ?? station.selected, nextItem: undefined }
  const current = station.queue[station.queueIndex]
  const completed = station.quantityDone + 1
  const next = completed >= current.quantity ? station.queueIndex + 1 : station.queueIndex
  return { ...started, queueIndex: next, quantityDone: completed >= current.quantity ? 0 : completed }
}

export function setQueuedBatch(station: Station, queue: QueueItem[], queueIndex: number): Station {
  const planned = { ...station, queue, queueIndex, quantityDone: 0, enabled: true, mode: 'queue' as const, queueFinished: false }
  return scheduleQueuedOrLoopItem(planned)
}

export function scheduleQueuedOrLoopItem(station: Station): Station {
  const item = station.mode === 'loop' ? station.nextItem ?? station.selected : station.queue[station.queueIndex]?.item
  if (station.status === 'making' || item === undefined || item < 0) return station
  return { ...station, status: 'idle', remaining: null, operationDelay: operationDelaySeconds }
}

export function planFirstItem(station: Station, item: number): Station {
  return {
    ...station, selected: item, queue: [{ item, quantity: 1 }], queueIndex: 0, quantityDone: 0,
    status: 'idle', remaining: null, operationDelay: operationDelaySeconds,
  }
}

export function clock(seconds: number) {
  return [Math.floor(seconds / 3600), Math.floor(seconds / 60) % 60, seconds % 60]
    .map(value => String(value).padStart(2, '0')).join(':')
}

export function currentItem(station: Station) {
  return station.mode === 'queue' ? station.queue[station.queueIndex]?.item ?? station.selected : station.selected
}

export function orderedQueue(station: Station) {
  return station.queue.slice(station.queueIndex)
}

export function producedCount(station: Station) {
  return station.produced.reduce((total, count) => total + count, 0)
}

export function changeMode(station: Station, mode: Station['mode']): Station {
  if (mode === station.mode) return station
  if (mode === 'loop') return { ...station, mode, selected: currentItem(station) }
  const queue = orderedQueue(station)
  if (station.selected >= 0 && queue[0]?.item !== station.selected) queue.unshift({ item: station.selected, quantity: 1 })
  return { ...station, mode, queue, queueIndex: 0, quantityDone: 0 }
}
export function nextOperationIndex(stations: Station[]) {
  let next = -1
  let shortest = Infinity
  stations.forEach((station, index) => {
    if (!station.enabled) return
    const pending = station.status === 'complete' || (station.status === 'idle' && station.operationDelay !== null)
    const priority = pending ? 0 : station.status === 'making' ? station.remaining ?? Infinity : Infinity
    if (priority < shortest) {
      shortest = priority
      next = index
    }
  })
  return next
}

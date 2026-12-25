import catalog from './item-catalog.json'

export type QueueItem = { item: number; quantity: number }
export type Station = {
  name: string
  image: string
  options: string[]
  selected: number
  nextItem?: number
  remaining: number | null
  duration: number
  mode: 'loop' | 'queue'
  enabled: boolean
  status: 'idle' | 'making' | 'complete'
  operationDelay: number | null
  queue: QueueItem[]
  quantityDone: number
  queueIndex: number
  produced: number[]
}

const stations = [
  { name: '技术中心', image: 'optics', options: catalog.tech, demoItems: ["3/7可调倍率狙击镜","战斗红点瞄准镜","M7实用消音器"], remaining: 2872, duration: 7180 },
  { name: '工作台', image: 'ammo', options: catalog.work, demoItems: ["7.62x51mm M61","5.56x45mm M995","9x39mm BP"], remaining: 20, duration: 4950 },
  { name: '制药台', image: 'medical', options: catalog.medical, demoItems: ["战地医疗箱","精密护甲维修包","精密头盔维修包"], remaining: 5076, duration: 9229 },
  { name: '防具台', image: 'armor', options: catalog.armor, demoItems: ["DICH-1战术头盔","精英防弹背心","D6 战术头盔"], remaining: 8109, duration: 10531 },
]

export const initialStations: Station[] = stations.map(({ demoItems, ...station }, index) => {
  const [first, second, third] = demoItems.map(item => station.options.indexOf(item))
  const counts = [[2, 1, 0], [4, 2, 1], [3, 1, 2], [1, 1, 0]][index]
  return {
    ...station,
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

const operationDelaySeconds = 30

export function advanceStation(station: Station): Station {
  if (station.status !== 'making') {
    if (!station.enabled || station.operationDelay === null) return station
    if (station.operationDelay > 1) return { ...station, operationDelay: station.operationDelay - 1 }
    return station.status === 'idle'
      ? { ...station, status: 'making', remaining: station.duration, operationDelay: null }
      : startNextCycle(station)
  }
  if (station.remaining === null) return station
  if (station.remaining > 1) return { ...station, remaining: station.remaining - 1 }
  const made = currentItem(station)
  const produced = station.produced.map((count, item) => item === made ? count + 1 : count)
  return { ...station, produced, remaining: null, status: 'complete', operationDelay: operationDelaySeconds }
}

function startNextCycle(station: Station): Station {
  const started = { ...station, status: 'making' as const, remaining: station.duration, operationDelay: null }
  if (station.mode === 'loop') return { ...started, selected: station.nextItem ?? station.selected, nextItem: undefined }
  const current = station.queue[station.queueIndex]
  const completed = station.quantityDone + 1
  const next = completed >= current.quantity ? (station.queueIndex + 1) % station.queue.length : station.queueIndex
  return { ...started, queueIndex: next, quantityDone: completed >= current.quantity ? 0 : completed }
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
  return station.mode === 'queue' ? station.queue[station.queueIndex].item : station.selected
}

export function orderedQueue(station: Station) {
  return [...station.queue.slice(station.queueIndex), ...station.queue.slice(0, station.queueIndex)]
}

export function producedCount(station: Station) {
  return station.produced.reduce((total, count) => total + count, 0)
}

export function changeMode(station: Station, mode: Station['mode']): Station {
  if (mode === station.mode) return station
  if (mode === 'loop') return { ...station, mode, selected: currentItem(station) }
  const queue = orderedQueue(station)
  if (queue[0].item !== station.selected) queue.unshift({ item: station.selected, quantity: 1 })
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
